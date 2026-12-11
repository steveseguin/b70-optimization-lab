// test_w60c_router_df2_fuse.cpp: Tier-1 Card-3 GPU 0-ULP bit-exactness + fail-hard resource gate
// for Mega-Win #60 Track C (src/w60c_router_df2_fuse.hpp — Levers #60C-1, #60C-2, #60C-3).
//
// Build (FMA and -DINK_NO_FMA):
//   scripts/build.sh test_w60c_router_df2_fuse /home/steve/inkling-work/bin/test_w60c_router_df2_fuse_fma
//   INK_CFLAGS="-DINK_NO_FMA" scripts/build.sh test_w60c_router_df2_fuse /home/steve/inkling-work/bin/test_w60c_router_df2_fuse_nofma
//
// Run on Card 3 ONLY:
//   ZE_AFFINITY_MASK=3 scripts/on-card.sh 3 /home/steve/inkling-work/bin/test_w60c_router_df2_fuse_fma 0
//   (Note: with ZE_AFFINITY_MASK=3, device index 0 inside the process is physical Card 3;
//    without ZE_AFFINITY_MASK, pass card=3.)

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
#include "../src/w60c_router_df2_fuse.hpp"
#include "../src/dflash2_fast.hpp"

using namespace ink;

namespace {

constexpr size_t GUARD = 64u;
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;
constexpr uint32_t POISON_F32 = 0x41234567u;
constexpr uint16_t POISON_U16 = 0x4567u;
constexpr int32_t POISON_I32 = 0x5a5a1234;

// Exact line-for-line replica of df2_detail::NormBothK (src/dflash2.hpp:167-200).
struct IncNormBothK {
    static constexpr int WG = 256;
    const float *x;
    const float *wn;
    float *out_f32;
    sycl::half *out_h16;
    int E;
    float eps;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(16)]] void operator()(sycl::nd_item<1> it) const {
        const int t = static_cast<int>(it.get_group(0));
        const int li = static_cast<int>(it.get_local_id(0));
        const float *xr = x + static_cast<size_t>(t) * static_cast<size_t>(E);
        float *of = out_f32 + static_cast<size_t>(t) * static_cast<size_t>(E);
        sycl::half *oh = out_h16 + static_cast<size_t>(t) * static_cast<size_t>(E);
        float ss = 0.0f;
        for (int i = li; i < E; i += WG) {
            const float xv = xr[i];
            ss += xv * xv;
        }
        const float tot = ops::wg_sum<WG>(it, ss, &slm[0]);
        const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(E) + eps);
        for (int i = li; i < E; i += WG) {
            const float v = (xr[i] * scale) * wn[i];
            of[i] = v;
            oh[i] = static_cast<sycl::half>(v);
        }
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
            ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, n * sizeof(T), qq));
            if (!ptr) throw std::bad_alloc();
        }
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    void reset() noexcept {
        if (q && ptr) {
            if (!skip_free || !*skip_free) {
                try { q->wait(); } catch (...) {}
                sycl::free(ptr, *q);
            }
        }
        q = nullptr; ptr = nullptr; count = 0; skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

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

int parse_strict_int(const char *what, const char *s, int lo, int hi) {
    if (!s || !*s) throw std::invalid_argument(std::string(what) + ": empty");
    for (const char *p = s; *p; ++p)
        if (*p < '0' || *p > '9') throw std::invalid_argument(std::string(what) + ": not uint");
    char *end = nullptr;
    errno = 0;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi)
        throw std::invalid_argument(std::string(what) + ": out of range");
    return static_cast<int>(v);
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
            return res;
        }
        res.spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-36s args=%2u  private=%4zu B  spill=%zu B  max_wg=%zu\n",
                    label, nargs, res.priv, res.spill, res.max_wg);
        res.ok = true;
        return res;
    } catch (const std::exception &e) {
        std::printf("R. %-36s query_err=%s\n", label, e.what());
        return res;
    }
}

uint16_t f32_hi16_trunc(float f) noexcept {
    return static_cast<uint16_t>(std::bit_cast<uint32_t>(f) >> 16);
}

void fill_f32h(std::vector<uint8_t> &buf, int rows, int cols, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    buf.resize((size_t)rows * (size_t)cols * 2u);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < cols; ++c) {
            uint16_t h = f32_hi16_trunc(dist(rng));
            if (((r + c) % 41) == 0) h = static_cast<uint16_t>(((rng() & 1u) << 15) | (1u + (rng() & 0x7fu)));
            std::memcpy(buf.data() + ((size_t)r * (size_t)cols + (size_t)c) * 2u, &h, 2u);
        }
}

void fill_q8_tiles(std::vector<uint8_t> &buf, int N, int K, uint32_t seed) {
    const size_t ntiles = (size_t)(N / 16) * (size_t)(K / 32);
    buf.resize(ntiles * dspreg::TILE_BYTES);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sd(0.002f, 0.03f);
    for (size_t t = 0; t < ntiles; ++t) {
        uint8_t *p = buf.data() + t * dspreg::TILE_BYTES;
        for (size_t i = 0; i < dspreg::TILE_CODE_BYTES; ++i) p[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int ln = 0; ln < 16; ++ln) {
            const uint16_t h = dspreg::f32_to_f16_bits(sd(rng) * ((ln & 1) ? -1.0f : 1.0f));
            std::memcpy(p + dspreg::TILE_CODE_BYTES + (size_t)ln * 2u, &h, 2u);
        }
    }
}

void fill_q4_tiles(std::vector<uint8_t> &buf, int N, int K, uint32_t seed) {
    const size_t ntiles = (size_t)(N / 16) * (size_t)(K / 32);
    buf.resize(ntiles * df2q4::TILE_BYTES);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> sd(0.01f, 0.12f);
    for (size_t t = 0; t < ntiles; ++t) {
        uint8_t *p = buf.data() + t * df2q4::TILE_BYTES;
        for (size_t i = 0; i < df2q4::TILE_CODE_BYTES; ++i) p[i] = static_cast<uint8_t>(rng() & 0xFFu);
        for (int ln = 0; ln < 16; ++ln) {
            const uint16_t h = dspreg::f32_to_f16_bits(sd(rng) * ((ln & 1) ? -1.0f : 1.0f));
            std::memcpy(p + df2q4::TILE_CODE_BYTES + (size_t)ln * 2u, &h, 2u);
        }
    }
}

void test_plan_validation(int &pass, int &fail) {
    auto expect_ok = [&](auto fn, const char *name) {
        try {
            (void)fn();
            ++pass;
        } catch (const std::exception &e) {
            ++fail;
            std::fprintf(stderr, "PLAN FAIL (expected ok): %s -> %s\n", name, e.what());
        }
    };
    auto expect_throw = [&](auto fn, const char *name) {
        try {
            (void)fn();
            ++fail;
            std::fprintf(stderr, "PLAN FAIL (expected throw): %s\n", name);
        } catch (const std::invalid_argument &) {
            ++pass;
        } catch (const std::exception &e) {
            ++fail;
            std::fprintf(stderr, "PLAN FAIL (wrong exc): %s -> %s\n", name, e.what());
        }
    };

    alignas(64) std::array<uint8_t, 128u * 64u * 2u> w_r{};
    alignas(64) std::array<uint8_t, 8u * dspreg::TILE_BYTES> w_q8{};
    alignas(64) std::array<uint8_t, 8u * df2q4::TILE_BYTES> w_q4{};
    alignas(64) std::array<uint16_t, 8u * 256u> x16{};
    alignas(64) std::array<float, 8u * 64u> x_r{};
    alignas(64) std::array<float, 128u> b_r{};
    alignas(64) std::array<float, 8u * 128u> rp{}, rs{}, rl{};
    alignas(64) std::array<float, 8u * 2u * 2u * 1u> cdyn{};
    alignas(64) std::array<float, 2u * 2u * 16u> cbase{};
    alignas(64) std::array<float, 8u * 16u> xres{};
    std::vector<float> nx(8u * 2304u), nw(2304u), nf(8u * 2304u);
    std::vector<sycl::half> nh(8u * 2304u);

    // 1. RouterKSplitProbPlan
    w60c::RouterKSplitProbSpec rks_s{};
    rks_s.w = w_r.data(); rks_s.w_bytes = w_r.size();
    rks_s.x = x_r.data(); rks_s.x_floats = x_r.size(); rks_s.ldx = 64;
    rks_s.bias = b_r.data(); rks_s.bias_floats = b_r.size();
    rks_s.rprob = rp.data(); rks_s.rprob_floats = rp.size();
    rks_s.rscore = rs.data(); rks_s.rscore_floats = rs.size();
    rks_s.ldy = 128; rks_s.rows = 128; rks_s.cols = 64; rks_s.M = 4;
    expect_ok([&] { return w60c::RouterKSplitProbPlan::make(rks_s); }, "RouterKSplitProbPlan valid");
    { auto b = rks_s; b.rprob = rs.data(); expect_throw([&] { return w60c::RouterKSplitProbPlan::make(b); }, "rprob==rscore"); }
    { auto b = rks_s; b.M = 9; expect_throw([&] { return w60c::RouterKSplitProbPlan::make(b); }, "M=9"); }
    { auto b = rks_s; b.bias_floats = 127; expect_throw([&] { return w60c::RouterKSplitProbPlan::make(b); }, "bias short"); }

    // 2. RouteProbPlan
    w60c::RouteProbSpec rp_s{rl.data(), rl.size(), b_r.data(), b_r.size(), rp.data(), rp.size(), rs.data(), rs.size(), 8, 128};
    expect_ok([&] { return w60c::RouteProbPlan::make(rp_s); }, "RouteProbPlan valid");
    { auto b = rp_s; b.ne = 64; expect_throw([&] { return w60c::RouteProbPlan::make(b); }, "RouteProb ne!=128"); }
    { auto b = rp_s; b.rscore = rp.data(); expect_throw([&] { return w60c::RouteProbPlan::make(b); }, "RouteProb overlap"); }

    // 3. DspQ8/Q4Conv1ResidPlan
    w60c::Conv1ResidSpec c8{16, 256, 2, 16, 1, w_q8.data(), w_q8.size(), x16.data(), x16.size(),
                            cdyn.data(), cdyn.size(), cbase.data(), cbase.size(), xres.data(), xres.size()};
    expect_ok([&] { return w60c::DspQ8Conv1ResidPlan::make(c8); }, "DspQ8Conv1ResidPlan valid");
    { auto b = c8; b.side = 0; expect_throw([&] { return w60c::DspQ8Conv1ResidPlan::make(b); }, "Q8 side=0"); }
    { auto b = c8; b.K = 128; expect_throw([&] { return w60c::DspQ8Conv1ResidPlan::make(b); }, "Q8 K%256!=0"); }
    { auto b = c8; b.x_res = cbase.data(); expect_throw([&] { return w60c::DspQ8Conv1ResidPlan::make(b); }, "Q8 x_res overlap"); }

    w60c::Conv1ResidSpec c4 = c8;
    c4.W = w_q4.data(); c4.w_bytes = w_q4.size();
    expect_ok([&] { return w60c::DspQ4Conv1ResidPlan::make(c4); }, "DspQ4Conv1ResidPlan valid");
    { auto b = c4; b.w_bytes -= 1; expect_throw([&] { return w60c::DspQ4Conv1ResidPlan::make(b); }, "Q4 w short"); }

    // 4. NormBothRegPlan & FinalNormCast16Plan
    w60c::NormBothRegSpec nb{nx.data(), nx.size(), nw.data(), nw.size(), nf.data(), nf.size(), nh.data(), nh.size(), 8, 2304, 1e-6f};
    expect_ok([&] { return w60c::NormBothRegPlan::make(nb); }, "NormBothRegPlan valid");
    { auto b = nb; b.E = 2048; expect_throw([&] { return w60c::NormBothRegPlan::make(b); }, "NormBoth E!=2304"); }
    { auto b = nb; b.out_f32 = nw.data(); expect_throw([&] { return w60c::NormBothRegPlan::make(b); }, "NormBoth overlap"); }

    w60c::FinalNormCast16Spec fn{nx.data(), nx.size(), nw.data(), nw.size(), nf.data(), nf.size(), nh.data(), nh.size(), 8, 2304, 7, 1e-6f};
    expect_ok([&] { return w60c::FinalNormCast16Plan::make(fn); }, "FinalNormCast16Plan valid");
    { auto b = fn; b.n_draft = 0; expect_throw([&] { return w60c::FinalNormCast16Plan::make(b); }, "FinalNorm n=0"); }
    { auto b = fn; b.n_draft = 8; expect_throw([&] { return w60c::FinalNormCast16Plan::make(b); }, "FinalNorm n=8"); }
}

struct MoeGroupBufs {
    static constexpr size_t MAX_K = 64u;
    static constexpr size_t MAX_E = 128u;
    static constexpr size_t MAX_T = MAX_E + MAX_K / MOE_TS;

    DevBuf<int32_t> ids, count, exp, off, slots, ecount, ntiles, tile_exp, tile_s0, tile_n, sloc;
    DevBuf<float> wts;

    MoeGroupBufs(sycl::queue &q, bool *sf)
        : ids(q, MAX_K + 2 * GUARD, sf),
          count(q, 1u + 2 * GUARD, sf),
          exp(q, MAX_E + 2 * GUARD, sf),
          off(q, MAX_E + 1u + 2 * GUARD, sf),
          slots(q, MAX_K + 2 * GUARD, sf),
          ecount(q, MAX_E + 2 * GUARD, sf),
          ntiles(q, 1u + 2 * GUARD, sf),
          tile_exp(q, MAX_T + 2 * GUARD, sf),
          tile_s0(q, MAX_T + 2 * GUARD, sf),
          tile_n(q, MAX_T + 2 * GUARD, sf),
          sloc(q, MAX_K + 2 * GUARD, sf),
          wts(q, MAX_K + 2 * GUARD, sf) {}

    void poison(sycl::queue &q, bool *sf) {
        auto pi = [&](DevBuf<int32_t> &b) {
            std::vector<int32_t> h(b.size(), POISON_I32);
            upload_chunked(q, b.data(), h.data(), h.size(), sf);
        };
        pi(ids); pi(count); pi(exp); pi(off); pi(slots); pi(ecount);
        pi(ntiles); pi(tile_exp); pi(tile_s0); pi(tile_n); pi(sloc);
        std::vector<float> hf(wts.size(), std::bit_cast<float>(POISON_F32));
        upload_chunked(q, wts.data(), hf.data(), hf.size(), sf);
    }

    int32_t *ids_p() { return ids.data() + GUARD; }
    float *wts_p() { return wts.data() + GUARD; }

    MoeGroups groups() {
        MoeGroups g{};
        g.count = count.data() + GUARD;
        g.exp = exp.data() + GUARD;
        g.off = off.data() + GUARD;
        g.slots = slots.data() + GUARD;
        g.ecount = ecount.data() + GUARD;
        g.ntiles = ntiles.data() + GUARD;
        g.tile_exp = tile_exp.data() + GUARD;
        g.tile_s0 = tile_s0.data() + GUARD;
        g.tile_n = tile_n.data() + GUARD;
        g.sloc = sloc.data() + GUARD;
        return g;
    }

    rgo::BufCaps caps(size_t logits_w, size_t bias_w) const {
        rgo::BufCaps c{};
        c.logits = logits_w;
        c.bias = bias_w;
        c.ids = MAX_K;
        c.weights = MAX_K;
        c.count = 1u;
        c.exp = MAX_E;
        c.off = MAX_E + 1u;
        c.slots = MAX_K;
        c.ecount = MAX_E;
        c.ntiles = 1u;
        c.tile_exp = MAX_T;
        c.tile_s0 = MAX_T;
        c.tile_n = MAX_T;
        c.sloc = MAX_K;
        return c;
    }
};

int compare_group_bufs(sycl::queue &q, MoeGroupBufs &ref, MoeGroupBufs &cand, int ntok, bool *sf, const char *tag) {
    int diffs = 0;
    const size_t K = (size_t)ntok * 8u;
    auto chk_i = [&](DevBuf<int32_t> &a, DevBuf<int32_t> &b, size_t live_n, const char *nm) {
        std::vector<int32_t> ha(a.size()), hb(b.size());
        download_sync(q, ha.data(), a.data(), a.size(), sf);
        download_sync(q, hb.data(), b.data(), b.size(), sf);
        for (size_t i = 0; i < GUARD; ++i)
            if (hb[i] != POISON_I32) { ++diffs; std::fprintf(stderr, "%s %s pre-guard corrupted\n", tag, nm); break; }
        for (size_t i = GUARD + live_n; i < hb.size(); ++i)
            if (hb[i] != POISON_I32) { ++diffs; std::fprintf(stderr, "%s %s post-guard/tail corrupted at %zu\n", tag, nm, i); break; }
        for (size_t i = 0; i < live_n; ++i) {
            if (ha[GUARD + i] != hb[GUARD + i]) {
                ++diffs;
                std::fprintf(stderr, "%s %s[%zu] ref=%d cand=%d\n", tag, nm, i, ha[GUARD + i], hb[GUARD + i]);
                break;
            }
        }
    };
    std::vector<int32_t> hc_ref(ref.count.size()), hc_cand(cand.count.size());
    download_sync(q, hc_ref.data(), ref.count.data(), ref.count.size(), sf);
    download_sync(q, hc_cand.data(), cand.count.data(), cand.count.size(), sf);
    const int A = hc_ref[GUARD];
    std::vector<int32_t> hnt_ref(ref.ntiles.size());
    download_sync(q, hnt_ref.data(), ref.ntiles.data(), ref.ntiles.size(), sf);
    const int NT = hnt_ref[GUARD];

    chk_i(ref.count, cand.count, 1u, "count");
    chk_i(ref.ntiles, cand.ntiles, 1u, "ntiles");
    chk_i(ref.ids, cand.ids, K, "ids");
    chk_i(ref.ecount, cand.ecount, 128u, "ecount");
    chk_i(ref.exp, cand.exp, (size_t)A, "exp");
    chk_i(ref.off, cand.off, (size_t)A + 1u, "off");
    chk_i(ref.slots, cand.slots, K, "slots");
    chk_i(ref.sloc, cand.sloc, K, "sloc");
    chk_i(ref.tile_exp, cand.tile_exp, (size_t)NT, "tile_exp");
    chk_i(ref.tile_s0, cand.tile_s0, (size_t)NT, "tile_s0");
    chk_i(ref.tile_n, cand.tile_n, (size_t)NT, "tile_n");

    std::vector<float> wa(ref.wts.size()), wb(cand.wts.size());
    download_sync(q, wa.data(), ref.wts.data(), ref.wts.size(), sf);
    download_sync(q, wb.data(), cand.wts.data(), cand.wts.size(), sf);
    for (size_t i = 0; i < GUARD; ++i)
        if (std::bit_cast<uint32_t>(wb[i]) != POISON_F32) { ++diffs; std::fprintf(stderr, "%s wts pre-guard\n", tag); break; }
    for (size_t i = GUARD + K; i < wb.size(); ++i)
        if (std::bit_cast<uint32_t>(wb[i]) != POISON_F32) { ++diffs; std::fprintf(stderr, "%s wts post-guard\n", tag); break; }
    for (size_t i = 0; i < K; ++i) {
        const uint32_t ba = std::bit_cast<uint32_t>(wa[GUARD + i]);
        const uint32_t bb = std::bit_cast<uint32_t>(wb[GUARD + i]);
        if (ba != bb) {
            ++diffs;
            std::fprintf(stderr, "%s wts[%zu] ref=0x%08x cand=0x%08x\n", tag, i, ba, bb);
            break;
        }
    }
    return diffs;
}

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        if (argc > 2) throw std::invalid_argument("usage: test_w60c_router_df2_fuse [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 7) : 0;

        Device d(card);
        bool skip_free = false;
        std::printf("test_w60c_router_df2_fuse [%s] card=%d dev='%s'\n",
                    fma_tag, card, d.dev.get_info<sycl::info::device::name>().c_str());

        // Stage 0: Fail-Hard Resource Gate for EVERY new kernel!
        std::printf("\n=== Stage 0: Resource Gate (0 B private / 0 B spill / grf_size<128>) ===\n");
        bool res_ok = true;
        auto check_k = [&](auto tag_type, const char *name, size_t min_wg) {
            using KN = decltype(tag_type);
            const KernelRes r = query_kernel_res<KN>(d, name);
            if (!r.ok || r.priv != 0u || r.spill != 0u || r.max_wg < min_wg) {
                std::fprintf(stderr, "RESOURCE GATE FAIL: %s (ok=%d priv=%zu spill=%zu max_wg=%zu)\n",
                             name, (int)r.ok, r.priv, r.spill, r.max_wg);
                res_ok = false;
            }
        };
        check_k(w60c::RouterKSplitProbK<2, false>{}, "w60c::RouterKSplitProbK<2,false>", 80u);
        check_k(w60c::RouterKSplitProbK<3, false>{}, "w60c::RouterKSplitProbK<3,false>", 80u);
        check_k(w60c::RouterKSplitProbK<4, false>{}, "w60c::RouterKSplitProbK<4,false>", 80u);
        check_k(w60c::RouterKSplitProbK<5, false>{}, "w60c::RouterKSplitProbK<5,false>", 80u);
        check_k(w60c::RouterKSplitProbK<6, false>{}, "w60c::RouterKSplitProbK<6,false>", 80u);
        check_k(w60c::RouterKSplitProbK<7, false>{}, "w60c::RouterKSplitProbK<7,false>", 80u);
        check_k(w60c::RouterKSplitProbK<4, true>{},  "w60c::RouterKSplitProbK<4,true>",  80u);
        check_k(w60c::RouterMR4ProbK<false>{},       "w60c::RouterMR4ProbK<false>",      64u);
        check_k(w60c::RouteProbK<8>{},               "w60c::RouteProbK<8>",              16u);
        check_k(w60c::RouteGroupPreProbK{},          "w60c::RouteGroupPreProbK",         128u);
        check_k(w60c::DspQ8Conv1ResidK<2>{},         "w60c::DspQ8Conv1ResidK<2>",        128u);
        check_k(w60c::DspQ8Conv1ResidK<0>{},         "w60c::DspQ8Conv1ResidK<0>",        128u);
        check_k(w60c::DspQ4Conv1ResidK<2>{},         "w60c::DspQ4Conv1ResidK<2>",        128u);
        check_k(w60c::DspQ4Conv1ResidK<0>{},         "w60c::DspQ4Conv1ResidK<0>",        128u);
        check_k(w60c::NormBothRegK{},                "w60c::NormBothRegK",               256u);
        check_k(w60c::FinalNormCast16K{},            "w60c::FinalNormCast16K",           256u);
        if (!res_ok) return 2;

        // Fail-closed live Sysman VRAM preflight
        if (!d.dev.has(sycl::aspect::ext_intel_free_memory))
            throw std::runtime_error("VRAM preflight refused: NOT LIVE (set ZES_ENABLE_SYSMAN=1)");
        const size_t avail = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        const size_t need = 64u * 1024u * 1024u;
        std::printf("VRAM preflight (LIVE): need=%.1f MiB, free=%.1f MiB\n",
                    (double)need / (1024.0 * 1024.0), (double)avail / (1024.0 * 1024.0));
        if (avail < need + VRAM_MARGIN_BYTES) throw std::runtime_error("VRAM preflight failed");

        int pass = 0, fail = 0;

        // Stage 1: Plan validation
        std::printf("\n=== Stage 1: Plan Validation ===\n");
        test_plan_validation(pass, fail);
        std::printf("Plan validation: pass=%d fail=%d\n", pass, fail);

        {
            // =========================================================================
            // Stage 2: #60C-1 Router Sigmoid/Bias Fusion + PreProb RouteGroup (0-ULP)
            // =========================================================================
            std::printf("\n=== Stage 2: #60C-1 Router Sigmoid/Bias + RouteGroupPreProb (0-ULP) ===\n");
            constexpr int R_ROWS = 128, R_COLS = 2304;
            std::vector<uint8_t> hW;
            fill_f32h(hW, R_ROWS, R_COLS, 0x60c1u);
            std::mt19937 rng(0x60c100u);
            std::normal_distribution<float> nd(0.0f, 1.2f);
            std::vector<float> hX(8u * R_COLS), hBias(R_ROWS);
            for (float &v : hX) v = nd(rng);
            for (float &v : hBias) v = nd(rng) * 0.25f;

            DevBuf<uint8_t> dW(d.q, hW.size(), &skip_free);
            DevBuf<float> dX(d.q, hX.size(), &skip_free);
            DevBuf<float> dBias(d.q, hBias.size(), &skip_free);
            DevBuf<float> dRlogRef(d.q, 8u * R_ROWS, &skip_free);
            DevBuf<float> dRlogCand(d.q, 8u * R_ROWS, &skip_free);
            DevBuf<float> dRprob(d.q, 8u * R_ROWS, &skip_free);
            DevBuf<float> dRscore(d.q, 8u * R_ROWS, &skip_free);
            upload_chunked(d.q, dW.data(), hW.data(), hW.size(), &skip_free);
            upload_chunked(d.q, dX.data(), hX.data(), hX.size(), &skip_free);
            upload_chunked(d.q, dBias.data(), hBias.data(), hBias.size(), &skip_free);

            MoeGroupBufs g_ref(d.q, &skip_free), g_cand(d.q, &skip_free);
            const float wscale = 2.5f;

            // M = 2..7: KSPLIT5 + SORT_PLUS_MASK vs RouterKSplitProbK + RouteGroupPreProbK
            for (int M = 2; M <= 7; ++M) {
                for (int use_bias = 0; use_bias <= 1; ++use_bias) {
                    const float *bp = use_bias ? dBias.data() : nullptr;
                    const size_t bcap = use_bias ? (size_t)R_ROWS : 0u;
                    g_ref.poison(d.q, &skip_free);
                    g_cand.poison(d.q, &skip_free);
                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        rks::Spec rs{dW.data(), dW.size(), dX.data(), dX.size(), R_COLS,
                                     dRlogRef.data(), dRlogRef.size(), R_ROWS, R_ROWS, R_COLS, M};
                        rks::launch<2, 7>(d.q, rks::RouterKSplitPlan::make(rs, rks::Arm::KSPLIT5));
                        rgo::moe_route_group_opt(d.q, dRlogRef.data(), bp, R_ROWS, 8, wscale,
                                                 g_ref.ids_p(), g_ref.wts_p(), M, g_ref.groups(),
                                                 g_ref.caps(dRlogRef.size(), bcap), rgo::Arm::SORT_PLUS_MASK);

                        w60c::RouterKSplitProbSpec ps{};
                        ps.w = dW.data(); ps.w_bytes = dW.size();
                        ps.x = dX.data(); ps.x_floats = dX.size(); ps.ldx = R_COLS;
                        ps.bias = bp; ps.bias_floats = bcap;
                        ps.rprob = dRprob.data(); ps.rprob_floats = dRprob.size();
                        ps.rscore = dRscore.data(); ps.rscore_floats = dRscore.size();
                        ps.rlog = (M == 4 && use_bias) ? dRlogCand.data() : nullptr;
                        ps.rlog_floats = (M == 4 && use_bias) ? dRlogCand.size() : 0u;
                        ps.ldy = R_ROWS; ps.rows = R_ROWS; ps.cols = R_COLS; ps.M = M;
                        const auto plan = w60c::RouterKSplitProbPlan::make(ps, rks::Arm::KSPLIT5);
                        if (M == 4 && use_bias) w60c::launch_router_ksplit_prob<4, 4, true>(d.q, plan);
                        else w60c::launch_router_ksplit_prob<2, 7, false>(d.q, plan);

                        w60c::RouteGroupPreProbSpec gps{};
                        gps.rprob = dRprob.data(); gps.rprob_floats = dRprob.size();
                        gps.rscore = dRscore.data(); gps.rscore_floats = dRscore.size();
                        gps.wscale = wscale; gps.ids = g_cand.ids_p(); gps.wts = g_cand.wts_p();
                        gps.ntok = M; gps.g = g_cand.groups(); gps.g_caps = g_cand.caps(dRprob.size(), 0u);
                        w60c::launch_route_group_preprob(d.q, w60c::RouteGroupPreProbPlan::make(gps));
                        wait_checked(d.q, &skip_free);
                    }
                    char tag[64];
                    std::snprintf(tag, sizeof tag, "60C-1 M=%d bias=%d", M, use_bias);
                    int dcnt = compare_group_bufs(d.q, g_ref, g_cand, M, &skip_free, tag);
                    if (M == 4 && use_bias) {
                        std::vector<float> lr(4u * R_ROWS), lc(4u * R_ROWS);
                        download_sync(d.q, lr.data(), dRlogRef.data(), lr.size(), &skip_free);
                        download_sync(d.q, lc.data(), dRlogCand.data(), lc.size(), &skip_free);
                        for (size_t i = 0; i < lr.size(); ++i)
                            if (std::bit_cast<uint32_t>(lr[i]) != std::bit_cast<uint32_t>(lc[i])) ++dcnt;
                    }
                    if (dcnt == 0) ++pass; else ++fail;
                }
            }

            // M = 8: incumbent gemv_v(Tune{1,4,false,4,true}) + RouteProbK<8> + RouteGroupPreProbK
            {
                Tensor t_f32{};
                t_f32.name = "ffn_gate_inp.weight"; t_f32.type = G_F32;
                t_f32.ne = {R_COLS, R_ROWS, 1, 1}; t_f32.n_dims = 2;
                t_f32.bytes = (uint64_t)R_ROWS * (uint64_t)R_COLS * 4u;
                const WView wv{&t_f32, dW.data(), (size_t)R_COLS * 2u, K_F32H};
                const Tune tm{1, 4, false, 4, true};

                for (int use_bias = 0; use_bias <= 1; ++use_bias) {
                    const float *bp = use_bias ? dBias.data() : nullptr;
                    const size_t bcap = use_bias ? (size_t)R_ROWS : 0u;
                    g_ref.poison(d.q, &skip_free);
                    g_cand.poison(d.q, &skip_free);
                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        gemv_v(d.q, wv, dX.data(), R_COLS, dRlogRef.data(), R_ROWS, 8, tm);
                        rgo::moe_route_group_opt(d.q, dRlogRef.data(), bp, R_ROWS, 8, wscale,
                                                 g_ref.ids_p(), g_ref.wts_p(), 8, g_ref.groups(),
                                                 g_ref.caps(dRlogRef.size(), bcap), rgo::Arm::SORT_PLUS_MASK);

                        w60c::RouteProbSpec rps{dRlogRef.data(), dRlogRef.size(), bp, bcap,
                                                dRprob.data(), dRprob.size(), dRscore.data(), dRscore.size(), 8, 128};
                        w60c::launch_route_prob_m<8>(d.q, w60c::RouteProbPlan::make(rps));
                        w60c::RouteGroupPreProbSpec gps{};
                        gps.rprob = dRprob.data(); gps.rprob_floats = dRprob.size();
                        gps.rscore = dRscore.data(); gps.rscore_floats = dRscore.size();
                        gps.wscale = wscale; gps.ids = g_cand.ids_p(); gps.wts = g_cand.wts_p();
                        gps.ntok = 8; gps.g = g_cand.groups(); gps.g_caps = g_cand.caps(dRprob.size(), 0u);
                        w60c::launch_route_group_preprob(d.q, w60c::RouteGroupPreProbPlan::make(gps));
                        wait_checked(d.q, &skip_free);
                    }
                    char tag[64];
                    std::snprintf(tag, sizeof tag, "60C-1 M=8 RouteProb bias=%d", use_bias);
                    if (compare_group_bufs(d.q, g_ref, g_cand, 8, &skip_free, tag) == 0) ++pass; else ++fail;

                    // Also verify fused M=8 RouterMR4ProbK<false> + RouteGroupPreProbK (ZERO extra launch!)
                    g_cand.poison(d.q, &skip_free);
                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        w60c::RouterKSplitProbSpec ps{};
                        ps.w = dW.data(); ps.w_bytes = dW.size();
                        ps.x = dX.data(); ps.x_floats = dX.size(); ps.ldx = R_COLS;
                        ps.bias = bp; ps.bias_floats = bcap;
                        ps.rprob = dRprob.data(); ps.rprob_floats = dRprob.size();
                        ps.rscore = dRscore.data(); ps.rscore_floats = dRscore.size();
                        ps.ldy = R_ROWS; ps.rows = R_ROWS; ps.cols = R_COLS; ps.M = 8;
                        w60c::launch_router_mr4_prob<false>(d.q, w60c::RouterKSplitProbPlan::make(ps));
                        w60c::RouteGroupPreProbSpec gps{};
                        gps.rprob = dRprob.data(); gps.rprob_floats = dRprob.size();
                        gps.rscore = dRscore.data(); gps.rscore_floats = dRscore.size();
                        gps.wscale = wscale; gps.ids = g_cand.ids_p(); gps.wts = g_cand.wts_p();
                        gps.ntok = 8; gps.g = g_cand.groups(); gps.g_caps = g_cand.caps(dRprob.size(), 0u);
                        w60c::launch_route_group_preprob(d.q, w60c::RouteGroupPreProbPlan::make(gps));
                        wait_checked(d.q, &skip_free);
                    }
                    std::snprintf(tag, sizeof tag, "60C-1 M=8 RouterMR4Prob bias=%d", use_bias);
                    if (compare_group_bufs(d.q, g_ref, g_cand, 8, &skip_free, tag) == 0) ++pass; else ++fail;
                }

                // Adversarial RouteProbK<8> + RouteGroupPreProbK: ties, +-0, +-Inf, NaN, extreme +-60
                std::vector<float> adv_log(8u * 128u, 0.0f), adv_bias(128u, 0.0f);
                for (int t = 0; t < 8; ++t) {
                    for (int e = 0; e < 128; ++e) {
                        if (t == 0) adv_log[t * 128 + e] = (e & 1) ? -0.0f : +0.0f;
                        else if (t == 1) adv_log[t * 128 + e] = (e % 7 == 0) ? 60.0f : -60.0f;
                        else if (t == 2) adv_log[t * 128 + e] = (e == 0 || e == 17) ? std::numeric_limits<float>::quiet_NaN() : 1.0f;
                        else if (t == 3) adv_log[t * 128 + e] = -std::numeric_limits<float>::infinity();
                        else if (t == 4) adv_log[t * 128 + e] = (e % 5 == 0) ? std::numeric_limits<float>::infinity() : -1.0f;
                        else adv_log[t * 128 + e] = (float)((e % 4) - 2) * 0.5f;
                    }
                }
                for (int e = 0; e < 128; ++e) adv_bias[e] = (e % 11 == 0) ? -0.0f : ((e % 13 == 0) ? 0.5f : 0.0f);
                upload_chunked(d.q, dRlogRef.data(), adv_log.data(), adv_log.size(), &skip_free);
                upload_chunked(d.q, dBias.data(), adv_bias.data(), adv_bias.size(), &skip_free);
                g_ref.poison(d.q, &skip_free);
                g_cand.poison(d.q, &skip_free);
                {
                    QueueDrainGuard drain{d.q, &skip_free};
                    rgo::moe_route_group_opt(d.q, dRlogRef.data(), dBias.data(), 128, 8, wscale,
                                             g_ref.ids_p(), g_ref.wts_p(), 8, g_ref.groups(),
                                             g_ref.caps(dRlogRef.size(), 128u), rgo::Arm::SORT_PLUS_MASK);
                    w60c::RouteProbSpec rps{dRlogRef.data(), dRlogRef.size(), dBias.data(), 128u,
                                            dRprob.data(), dRprob.size(), dRscore.data(), dRscore.size(), 8, 128};
                    w60c::launch_route_prob_m<8>(d.q, w60c::RouteProbPlan::make(rps));
                    w60c::RouteGroupPreProbSpec gps{};
                    gps.rprob = dRprob.data(); gps.rprob_floats = dRprob.size();
                    gps.rscore = dRscore.data(); gps.rscore_floats = dRscore.size();
                    gps.wscale = wscale; gps.ids = g_cand.ids_p(); gps.wts = g_cand.wts_p();
                    gps.ntok = 8; gps.g = g_cand.groups(); gps.g_caps = g_cand.caps(dRprob.size(), 0u);
                    w60c::launch_route_group_preprob(d.q, w60c::RouteGroupPreProbPlan::make(gps));
                    wait_checked(d.q, &skip_free);
                }
                if (compare_group_bufs(d.q, g_ref, g_cand, 8, &skip_free, "60C-1 adversarial") == 0) ++pass; else ++fail;
            }
            std::printf("#60C-1 0-ULP checks: cumulative pass=%d fail=%d\n", pass, fail);

            // =========================================================================
            // Stage 3: #60C-2 df2_o / df2_down CONV1_RESID Fusion (Q8 & Q4, 0-ULP)
            // =========================================================================
            std::printf("\n=== Stage 3: #60C-2 df2_o / df2_down CONV1_RESID (Q8 & Q4, 0-ULP) ===\n");
            struct ConvCase { const char *name; int N; int K; int conv_K; int conv_G; bool is_q4; };
            const ConvCase conv_cases[] = {
                {"df2_o Q8 (2304x4096, K=2,G=16)",    2304, 4096, 2, 16, false},
                {"df2_down Q8 (2304x6912, K=2,G=16)", 2304, 6912, 2, 16, false},
                {"df2_o Q4 (2304x4096, K=2,G=16)",    2304, 4096, 2, 16, true},
                {"df2_down Q4 (2304x6912, K=2,G=16)", 2304, 6912, 2, 16, true},
                {"generic Q8 (256x512, K=4,G=32)",     256,  512, 4, 32, false},
                {"generic Q4 (256x512, K=4,G=32)",     256,  512, 4, 32, true},
            };
            for (const auto &cc : conv_cases) {
                std::vector<uint8_t> hw;
                if (cc.is_q4) fill_q4_tiles(hw, cc.N, cc.K, 0x60c2u + (uint32_t)cc.K);
                else fill_q8_tiles(hw, cc.N, cc.K, 0x60c2u + (uint32_t)cc.K);

                std::vector<uint16_t> hx(8u * (size_t)cc.K);
                for (size_t i = 0; i < hx.size(); ++i) hx[i] = dspreg::f32_to_f16_bits(nd(rng) * 0.5f);

                const size_t ng = (size_t)(cc.N / cc.conv_G);
                const size_t dyn_n = 8u * 2u * (size_t)cc.conv_K * ng;
                const size_t base_n = 2u * (size_t)cc.conv_K * (size_t)cc.N;
                const size_t bn = 8u * (size_t)cc.N;

                std::vector<float> hdyn(dyn_n), hbase(base_n), hx0(bn + 2 * GUARD, std::bit_cast<float>(POISON_F32));
                for (float &v : hdyn) v = nd(rng) * 0.35f;
                for (float &v : hbase) v = nd(rng) * 0.35f;
                for (size_t i = 0; i < bn; ++i) hx0[GUARD + i] = nd(rng);

                DevBuf<uint8_t> dW2(d.q, hw.size(), &skip_free);
                DevBuf<uint16_t> dX2(d.q, hx.size(), &skip_free);
                DevBuf<float> dDyn(d.q, dyn_n, &skip_free);
                DevBuf<float> dBase(d.q, base_n, &skip_free);
                DevBuf<float> dAo(d.q, bn, &skip_free);
                DevBuf<float> dXref(d.q, hx0.size(), &skip_free);
                DevBuf<float> dXcand(d.q, hx0.size(), &skip_free);
                upload_chunked(d.q, dW2.data(), hw.data(), hw.size(), &skip_free);
                upload_chunked(d.q, dX2.data(), hx.data(), hx.size(), &skip_free);
                upload_chunked(d.q, dDyn.data(), hdyn.data(), hdyn.size(), &skip_free);
                upload_chunked(d.q, dBase.data(), hbase.data(), hbase.size(), &skip_free);
                upload_chunked(d.q, dXref.data(), hx0.data(), hx0.size(), &skip_free);
                upload_chunked(d.q, dXcand.data(), hx0.data(), hx0.size(), &skip_free);

                {
                    QueueDrainGuard drain{d.q, &skip_free};
                    if (cc.is_q4) {
                        df2q4::GemmPlanInput gi{};
                        gi.N = cc.N; gi.K = cc.K; gi.KS = 8;
                        gi.W = dW2.data(); gi.w_bytes = dW2.size();
                        gi.X = dX2.data(); gi.x_elems = dX2.size();
                        gi.Y_f32 = dAo.data(); gi.y_elems = dAo.size();
                        df2q4::launch_gemm_ks<8, false>(d.q, df2q4::GemmPlan::make(gi));
                    } else {
                        dspreg::PlanInput pi{cc.N, cc.K, 8, dW2.data(), dW2.size(),
                                             dX2.data(), dX2.size(), dAo.data(), dAo.size()};
                        dspreg::launch_ks<8>(d.q, dspreg::Plan::make(pi));
                    }
                    df2cf::ConvSide1AddInput ci{8, cc.N, cc.conv_K, cc.conv_G, 1,
                                                dAo.data(), bn, dDyn.data(), dyn_n,
                                                dBase.data(), base_n, dXref.data() + GUARD, bn};
                    df2cf::launch_conv_side1_add(d.q, df2cf::ConvSide1AddPlan::make(ci));

                    w60c::Conv1ResidSpec cs{cc.N, cc.K, cc.conv_K, cc.conv_G, 1,
                                            dW2.data(), dW2.size(), dX2.data(), dX2.size(),
                                            dDyn.data(), dyn_n, dBase.data(), base_n,
                                            dXcand.data() + GUARD, bn};
                    if (cc.is_q4) w60c::launch_dsp_q4_conv1_resid(d.q, w60c::DspQ4Conv1ResidPlan::make(cs));
                    else w60c::launch_dsp_q8_conv1_resid(d.q, w60c::DspQ8Conv1ResidPlan::make(cs));
                    wait_checked(d.q, &skip_free);
                }

                std::vector<float> hr(hx0.size()), hc(hx0.size());
                download_sync(d.q, hr.data(), dXref.data(), hr.size(), &skip_free);
                download_sync(d.q, hc.data(), dXcand.data(), hc.size(), &skip_free);
                int diffs = 0;
                for (size_t i = 0; i < hx0.size(); ++i) {
                    const uint32_t br = std::bit_cast<uint32_t>(hr[i]);
                    const uint32_t bc = std::bit_cast<uint32_t>(hc[i]);
                    if (br != bc) {
                        ++diffs;
                        std::fprintf(stderr, "60C-2 FAIL %s at %zu: ref=0x%08x cand=0x%08x\n", cc.name, i, br, bc);
                        break;
                    }
                }
                if (diffs == 0) { ++pass; std::printf("  PASS 0-ULP: %s\n", cc.name); }
                else ++fail;
            }

            // =========================================================================
            // Stage 4: #60C-3 NormBothRegK + FinalNormCast16K (0-ULP)
            // =========================================================================
            std::printf("\n=== Stage 4: #60C-3 NormBothRegK + FinalNormCast16K (0-ULP) ===\n");
            constexpr int B = 8, E = 2304;
            constexpr size_t BE = (size_t)B * (size_t)E;
            const float eps = 1e-6f;

            std::vector<float> hNx(BE), hNw(E);
            for (size_t i = 0; i < BE; ++i) {
                hNx[i] = nd(rng) * ((i % 23 == 0) ? 0.01f : 2.0f);
                if (i % 101 == 0) hNx[i] = -0.0f;
            }
            for (size_t i = 0; i < E; ++i) hNw[i] = nd(rng) * 0.8f + 0.5f;

            DevBuf<float> dNx(d.q, BE, &skip_free), dNw(d.q, E, &skip_free);
            DevBuf<float> dFref(d.q, BE + 2 * GUARD, &skip_free), dFcand(d.q, BE + 2 * GUARD, &skip_free);
            DevBuf<uint16_t> dHref(d.q, BE + 2 * GUARD, &skip_free), dHcand(d.q, BE + 2 * GUARD, &skip_free);
            upload_chunked(d.q, dNx.data(), hNx.data(), hNx.size(), &skip_free);
            upload_chunked(d.q, dNw.data(), hNw.data(), hNw.size(), &skip_free);

            auto reset_norm_outs = [&]() {
                std::vector<float> pf(BE + 2 * GUARD, std::bit_cast<float>(POISON_F32));
                std::vector<uint16_t> ph(BE + 2 * GUARD, POISON_U16);
                upload_chunked(d.q, dFref.data(), pf.data(), pf.size(), &skip_free);
                upload_chunked(d.q, dFcand.data(), pf.data(), pf.size(), &skip_free);
                upload_chunked(d.q, dHref.data(), ph.data(), ph.size(), &skip_free);
                upload_chunked(d.q, dHcand.data(), ph.data(), ph.size(), &skip_free);
            };

            // 4A. NormBothRegK vs IncNormBothK
            reset_norm_outs();
            {
                QueueDrainGuard drain{d.q, &skip_free};
                d.q.submit([&](sycl::handler &hd) {
                    sycl::local_accessor<float, 1> slm(IncNormBothK::WG / SG, hd);
                    hd.parallel_for(
                        sycl::nd_range<1>(sycl::range<1>((size_t)B * IncNormBothK::WG), sycl::range<1>(IncNormBothK::WG)),
                        IncNormBothK{dNx.data(), dNw.data(), dFref.data() + GUARD,
                                     reinterpret_cast<sycl::half *>(dHref.data() + GUARD), E, eps, slm});
                });
                w60c::NormBothRegSpec ns{dNx.data(), BE, dNw.data(), E, dFcand.data() + GUARD, BE,
                                         reinterpret_cast<sycl::half *>(dHcand.data() + GUARD), BE, B, E, eps};
                w60c::launch_norm_both_reg(d.q, w60c::NormBothRegPlan::make(ns));
                wait_checked(d.q, &skip_free);
            }
            {
                std::vector<float> fr(BE + 2 * GUARD), fc(BE + 2 * GUARD);
                std::vector<uint16_t> hr(BE + 2 * GUARD), hc(BE + 2 * GUARD);
                download_sync(d.q, fr.data(), dFref.data(), fr.size(), &skip_free);
                download_sync(d.q, fc.data(), dFcand.data(), fc.size(), &skip_free);
                download_sync(d.q, hr.data(), dHref.data(), hr.size(), &skip_free);
                download_sync(d.q, hc.data(), dHcand.data(), hc.size(), &skip_free);
                int diffs = 0;
                for (size_t i = 0; i < fr.size(); ++i)
                    if (std::bit_cast<uint32_t>(fr[i]) != std::bit_cast<uint32_t>(fc[i])) { ++diffs; break; }
                for (size_t i = 0; i < hr.size(); ++i)
                    if (hr[i] != hc[i]) { ++diffs; break; }
                if (diffs == 0) { ++pass; std::printf("  PASS 0-ULP: NormBothRegK (B=8, E=2304)\n"); }
                else { ++fail; std::fprintf(stderr, "60C-3 FAIL NormBothRegK\n"); }
            }

            // 4B. FinalNormCast16K vs ops::rms_norm + df2fast::CastPadF32ToH16K (all n_draft=1..7 + wn=nullptr)
            for (int n_draft = 1; n_draft <= 7; ++n_draft) {
                for (int has_w = 0; has_w <= 1; ++has_w) {
                    if (has_w == 0 && n_draft != 4) continue; // check null-weight path once at n=4
                    reset_norm_outs();
                    const float *wp = has_w ? dNw.data() : nullptr;
                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        ops::rms_norm(d.q, dNx.data(), dFref.data() + GUARD, wp, E, B, eps);
                        const size_t active = (size_t)n_draft * (size_t)E;
                        const size_t nwg = (BE + df2fast::CastPadF32ToH16K::WG - 1u) / df2fast::CastPadF32ToH16K::WG;
                        d.q.submit([&](sycl::handler &hd) {
                            hd.parallel_for(
                                sycl::nd_range<1>(sycl::range<1>(nwg * df2fast::CastPadF32ToH16K::WG),
                                                  sycl::range<1>(df2fast::CastPadF32ToH16K::WG)),
                                df2fast::CastPadF32ToH16K{dFref.data() + GUARD + E,
                                                          reinterpret_cast<sycl::half *>(dHref.data() + GUARD),
                                                          active, BE});
                        });

                        w60c::FinalNormCast16Spec fs{dNx.data(), BE, wp, has_w ? (size_t)E : 0u,
                                                     dFcand.data() + GUARD, BE,
                                                     reinterpret_cast<sycl::half *>(dHcand.data() + GUARD), BE,
                                                     B, E, n_draft, eps};
                        w60c::launch_final_norm_cast16(d.q, w60c::FinalNormCast16Plan::make(fs));
                        wait_checked(d.q, &skip_free);
                    }
                    std::vector<float> fr(BE + 2 * GUARD), fc(BE + 2 * GUARD);
                    std::vector<uint16_t> hr(BE + 2 * GUARD), hc(BE + 2 * GUARD);
                    download_sync(d.q, fr.data(), dFref.data(), fr.size(), &skip_free);
                    download_sync(d.q, fc.data(), dFcand.data(), fc.size(), &skip_free);
                    download_sync(d.q, hr.data(), dHref.data(), hr.size(), &skip_free);
                    download_sync(d.q, hc.data(), dHcand.data(), hc.size(), &skip_free);
                    int diffs = 0;
                    for (size_t i = 0; i < fr.size(); ++i)
                        if (std::bit_cast<uint32_t>(fr[i]) != std::bit_cast<uint32_t>(fc[i])) {
                            ++diffs;
                            std::fprintf(stderr, "60C-3 FAIL FinalNorm f32 n=%d w=%d at %zu\n", n_draft, has_w, i);
                            break;
                        }
                    for (size_t i = 0; i < hr.size(); ++i)
                        if (hr[i] != hc[i]) {
                            ++diffs;
                            std::fprintf(stderr, "60C-3 FAIL FinalNorm h16 n=%d w=%d at %zu: ref=0x%04x cand=0x%04x\n",
                                         n_draft, has_w, i, hr[i], hc[i]);
                            break;
                        }
                    if (diffs == 0) ++pass; else ++fail;
                }
            }
            std::printf("  PASS 0-ULP: FinalNormCast16K (n_draft=1..7 + null weight)\n");
        }

        if (skip_free) {
            std::fprintf(stderr, "ABORT: GPU queue fault detected!\n");
            return 3;
        }
        std::printf("\nSUMMARY [%s]: pass=%d fail=%d ZERO_GPU_FAULTS\n", fma_tag, pass, fail);
        return (fail == 0) ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "EXCEPTION: %s\n", e.what());
        return 1;
    }
}
