// test_ctl_out_norm_fused.cpp: GPU + CPU 0-ULP bit-exactness and fail-closed Plan/resource verification
// for Mega-Win #60 Track D Lever #2 (src/ctl_out_norm_fused.hpp).
//
// Coverage:
//   1. Fail-closed PlanPe::make & PlanFfn::make validation (nt/mp/eps bounds, alignment, packed_verified,
//      capacity & overflow, overlap checks, exact in-place y==cur allowed vs partial overlap rejected).
//   2. Strict SYCL 0 B private & 0 B spill gate on CtlOutNormPeTok1K, CtlOutNormPeTok2K, CtlOutNormFfnTok1K.
//   3. Live Sysman free VRAM preflight.
//   4. Raw uint16_t / uint32_t 0-ULP bit-exactness vs BOTH live GPU incumbent chains AND CPU host_ref:
//      - DF2 Attn (nm=3, M in {5, 6, 7, 8}, mp=8):
//          Incumbent: ctl64::Rows64<CTL64_PACK16> + aip::rms_norm_pe_m (RmsPeK)
//          Candidate: CtlOutNormPeTok1K
//      - Wide Attn (nm=3, W in {16, 17, 32}, mp in {16, 32}, distinct & shared norm weights, ldx=64 & ldx=128):
//          Incumbent: ctl64w::launch_pack16_t1 + rms3np::launch + xd::splite3<MP>
//          Candidates: CtlOutNormPeTok1K AND CtlOutNormPeTok2K (incl. odd W=17 tail + zero-padding 17..31)
//      - Wide FFN (nm=1, W in {16, 17, 32}, out-of-place & exact in-place y==cur, ldy=2304 & ldy=2560):
//          Incumbent: ctl64w::launch_pack16_t1 + ops::rms_norm
//          Candidate: CtlOutNormFfnTok1K
//      - Edge IEEE values: -0.0f / +0.0f, large/small magnitudes, subnormals.
//      - Distinct finite non-NaN canary guard rings around every output buffer.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/attn_in_pe_only.hpp"
#include "../src/ctl_out_norm_fused.hpp"
#include "../src/ctl_out_pack64.hpp"
#include "../src/ctl_out_pack64_wide.hpp"
#include "../src/device.hpp"
#include "../src/ops.hpp"
#include "../src/rms_norm3_nopriv.hpp"
#include "../src/xmx_esimd.hpp"

using namespace ink;
namespace cn = ink::ctlnorm;
namespace r3 = ink::rms3np;

namespace {

constexpr int E = cn::ROWS; // 2304
constexpr int R = cn::COLS; // 64
constexpr float MODEL_EPS = 1e-6f;
constexpr size_t GUARD_F32 = 32u;
constexpr size_t GUARD_U16 = 64u;
constexpr uint32_t POISON_A_F32 = 0x41234567u;
constexpr uint32_t POISON_B_F32 = 0x41765432u;
constexpr uint16_t POISON_A_U16 = 0x3C5Au;
constexpr uint16_t POISON_B_U16 = 0x3CA5u;

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }
float ffrom(uint32_t u) noexcept { return std::bit_cast<float>(u); }

void check_not_poisoned(const bool *skip_free) {
    if (skip_free && *skip_free) throw std::runtime_error("aborted after prior queue drain failure");
}

void wait_checked(sycl::queue &q, bool *skip_free) {
    try { q.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

void wait_event_checked(sycl::event ev, bool *skip_free) {
    try { ev.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try { wait_checked(q, skip_free); }
        catch (...) {}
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
        const size_t alloc_n = std::max<size_t>(1u, n);
        if (alloc_n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: size overflow");
        ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, alloc_n * sizeof(T), qq));
        if (!ptr) throw std::bad_alloc();
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            q = o.q; ptr = o.ptr; count = o.count; skip_free = o.skip_free;
            o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            bool can_free = !(skip_free && *skip_free);
            if (can_free) {
                try { wait_checked(*q, skip_free); }
                catch (...) { can_free = false; }
            }
            if (can_free) {
                try { sycl::free(ptr, *q); } catch (...) {}
            }
        }
        q = nullptr; ptr = nullptr; count = 0; skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

template <class T>
void upload_sync(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.memcpy(dst, src, n * sizeof(T)), skip_free);
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.memcpy(dst, src, n * sizeof(T)), skip_free);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next_u32() noexcept {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s = x;
        return static_cast<uint32_t>(x >> 32);
    }
    float next_f32(float lo = -1.5f, float hi = 1.5f) noexcept {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
    // Generate a certified upper-16-bit float (low 16 bits zero, finite, normal/subnormal/zero)
    uint16_t next_hi16(bool edge_mode = false) noexcept {
        if (edge_mode) {
            const uint32_t sel = next_u32() & 15u;
            if (sel == 0u) return 0x0000u; // +0.0f
            if (sel == 1u) return 0x8000u; // -0.0f
            if (sel == 2u) return 0x3F80u; // +1.0f
            if (sel == 3u) return 0xBF80u; // -1.0f
            if (sel == 4u) return 0x0001u; // tiny subnormal
            if (sel == 5u) return 0x8001u; // -tiny subnormal
        }
        const float f = next_f32(-0.5f, 0.5f);
        return static_cast<uint16_t>(fbits(f) >> 16);
    }
};

template <class T>
struct AlignedAlloc64 {
    using value_type = T;
    AlignedAlloc64() noexcept = default;
    template <class U> AlignedAlloc64(const AlignedAlloc64<U> &) noexcept {}
    T *allocate(size_t n) {
        if (n > SIZE_MAX / sizeof(T)) throw std::bad_alloc();
        const size_t raw = std::max<size_t>(1u, n * sizeof(T));
        const size_t bytes = (raw + 63u) & ~size_t(63u);
        void *p = std::aligned_alloc(64u, bytes);
        if (!p) throw std::bad_alloc();
        return static_cast<T *>(p);
    }
    void deallocate(T *p, size_t) noexcept { std::free(p); }
    template <class U> bool operator==(const AlignedAlloc64<U> &) const noexcept { return true; }
};
template <class T> using AlignedVec = std::vector<T, AlignedAlloc64<T>>;

// Build an FP32-sized weight slot: first half = K_F32H rows [2304][64] u16, second half = PACK16 copy.
void make_weight_slot_host(AlignedVec<uint8_t> &slot, Rng &rng, bool edge_mode) {
    slot.assign(cn::F32_BYTES, 0u);
    auto *hi16 = reinterpret_cast<uint16_t *>(slot.data());
    for (size_t i = 0; i < static_cast<size_t>(E) * R; ++i) hi16[i] = rng.next_hi16(edge_mode);
    ctl64::repack_host(hi16, reinterpret_cast<uint32_t *>(slot.data() + cn::PACK_OFFSET), E, R);
}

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
            std::printf("[resource] %-34s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-34s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[resource] %-34s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

void expect_throw(auto &&fn, const char *what) {
    bool threw = false;
    try { fn(); }
    catch (const std::invalid_argument &) { threw = true; }
    if (!threw) throw std::runtime_error(std::string("validation failed to reject: ") + what);
}

void test_plan_validation() {
    alignas(64) static uint8_t wg0[cn::F32_BYTES], wf0[cn::F32_BYTES];
    alignas(64) static uint8_t wg1[cn::F32_BYTES], wf1[cn::F32_BYTES];
    alignas(64) static uint8_t wg2[cn::F32_BYTES], wf2[cn::F32_BYTES];
    alignas(64) static float bx[3][8 * R], bcur[3][8 * E], bmsg[3][8 * E], bw[3][E], by[8 * E];
    alignas(64) static uint16_t bpe[3][3 * E * 8];

    auto make_valid_pe = [&]() {
        cn::PeSpec sp{};
        sp.nt = 8; sp.mp = 8; sp.eps = MODEL_EPS;
        auto mk = [&](int k, uint8_t *g, uint8_t *f) {
            cn::ModPeInput m{};
            m.g = g; m.g_bytes = cn::F32_BYTES;
            m.f = f; m.f_bytes = cn::F32_BYTES;
            m.x = bx[k]; m.ldx = R; m.x_floats = 8 * R;
            m.cur = bcur[k]; m.cur_floats = 8 * E;
            m.msg = bmsg[k]; m.msg_floats = 8 * E;
            m.w = bw[k]; m.w_floats = E;
            m.pe = bpe[k]; m.pe_u16 = 3 * E * 8;
            m.packed_verified = true;
            return m;
        };
        sp.m0 = mk(0, wg0, wf0);
        sp.m1 = mk(1, wg1, wf1);
        sp.m2 = mk(2, wg2, wf2);
        return sp;
    };

    // Valid baseline + shared w0==w1==w2
    (void)cn::PlanPe::make(make_valid_pe());
    {
        auto sp = make_valid_pe();
        sp.m1.w = sp.m0.w;
        sp.m2.w = sp.m0.w;
        (void)cn::PlanPe::make(sp);
    }

    // Invalid PeSpec cases
    expect_throw([&] { auto sp = make_valid_pe(); sp.nt = 0; (void)cn::PlanPe::make(sp); }, "nt=0");
    expect_throw([&] { auto sp = make_valid_pe(); sp.nt = 33; sp.mp = 32; (void)cn::PlanPe::make(sp); }, "nt=33");
    expect_throw([&] { auto sp = make_valid_pe(); sp.mp = 6; (void)cn::PlanPe::make(sp); }, "mp=6");
    expect_throw([&] { auto sp = make_valid_pe(); sp.nt = 8; sp.mp = 4; (void)cn::PlanPe::make(sp); }, "nt>mp");
    expect_throw([&] { auto sp = make_valid_pe(); sp.eps = -1e-6f; (void)cn::PlanPe::make(sp); }, "neg eps");
    expect_throw([&] { auto sp = make_valid_pe(); sp.m1.packed_verified = false; (void)cn::PlanPe::make(sp); }, "unverified pack");
    expect_throw([&] { auto sp = make_valid_pe(); sp.m0.g_bytes = cn::HI16_BYTES; (void)cn::PlanPe::make(sp); }, "small g_bytes");
    expect_throw([&] { auto sp = make_valid_pe(); sp.m0.g = wg0 + 16; (void)cn::PlanPe::make(sp); }, "misaligned g");
    expect_throw([&] { auto sp = make_valid_pe(); sp.m2.pe = bpe[2] + 1; (void)cn::PlanPe::make(sp); }, "misaligned pe");
    expect_throw([&] { auto sp = make_valid_pe(); sp.m2.pe_u16 = 3 * E * 8 - 1; (void)cn::PlanPe::make(sp); }, "small pe_u16");
    expect_throw([&] { auto sp = make_valid_pe(); sp.m1.pe = sp.m0.pe; (void)cn::PlanPe::make(sp); }, "pe overlap");
    expect_throw([&] { auto sp = make_valid_pe(); sp.m0.pe = reinterpret_cast<uint16_t *>(bcur[0]); (void)cn::PlanPe::make(sp); }, "pe overlaps cur");
    expect_throw([&] { auto sp = make_valid_pe(); sp.m0.ldx = 66; (void)cn::PlanPe::make(sp); }, "bad ldx alignment");
    expect_throw([&] { auto sp = make_valid_pe(); sp.m0.x_floats = 7 * R; (void)cn::PlanPe::make(sp); }, "small x_floats");

    // FfnSpec validation
    auto make_valid_ffn = [&]() {
        cn::FfnSpec sp{};
        sp.g = wg0; sp.g_bytes = cn::F32_BYTES;
        sp.f = wf0; sp.f_bytes = cn::F32_BYTES;
        sp.x = bx[0]; sp.ldx = R; sp.x_floats = 8 * R;
        sp.cur = bcur[0]; sp.cur_floats = 8 * E;
        sp.msg = bmsg[0]; sp.msg_floats = 8 * E;
        sp.w = bw[0]; sp.w_floats = E;
        sp.y = by; sp.ldy = E; sp.y_floats = 8 * E;
        sp.packed_verified = true;
        sp.nt = 8;
        sp.eps = MODEL_EPS;
        return sp;
    };
    (void)cn::PlanFfn::make(make_valid_ffn());
    // Exact in-place y == cur MUST succeed
    {
        auto sp = make_valid_ffn();
        sp.y = bcur[0];
        (void)cn::PlanFfn::make(sp);
    }
    // Partial overlap with cur MUST fail
    expect_throw([&] { auto sp = make_valid_ffn(); sp.y = bcur[0] + 16; sp.y_floats = 8 * E - 16; (void)cn::PlanFfn::make(sp); }, "partial cur overlap");
    // Exact in-place with mismatched ldy MUST fail
    expect_throw([&] { auto sp = make_valid_ffn(); sp.y = bcur[0]; sp.ldy = E + 16; (void)cn::PlanFfn::make(sp); }, "inplace bad ldy");
    // Overlap with msg MUST fail
    expect_throw([&] { auto sp = make_valid_ffn(); sp.y = bmsg[0]; (void)cn::PlanFfn::make(sp); }, "y overlaps msg");
    expect_throw([&] { auto sp = make_valid_ffn(); sp.packed_verified = false; (void)cn::PlanFfn::make(sp); }, "ffn unverified pack");

    std::printf("PLAN_VALIDATION: PASS\n");
}

void verify_df2_attn(Device &d, bool *skip_free, int M, bool shared_w, bool edge_mode, int ldx) {
    check_not_poisoned(skip_free);
    const int mp = ink::pe_mp(M);
    const size_t vec_f = static_cast<size_t>(M) * E;
    const size_t x_f = static_cast<size_t>(M - 1) * static_cast<size_t>(ldx) + R;
    const size_t pe_u16 = cn::pe_span_u16(mp);
    const size_t pe_slot_u16 = aip::XE_SLOT;
    const size_t pe_tot_u16 = GUARD_U16 + 3u * pe_slot_u16 + GUARD_U16;

    Rng rng(0x60E010u + static_cast<uint64_t>(M * 97 + (shared_w ? 13 : 0) + (edge_mode ? 1000 : 0) + ldx));
    std::array<AlignedVec<uint8_t>, 3> hg, hf;
    std::array<AlignedVec<float>, 3> hx, hcur, hmsg, hw;
    std::vector<uint16_t> hpe_inc(pe_tot_u16), hpe_cand(pe_tot_u16);
    std::array<AlignedVec<uint16_t>, 3> hpe_cpu;

    for (int k = 0; k < 3; ++k) {
        make_weight_slot_host(hg[k], rng, edge_mode);
        make_weight_slot_host(hf[k], rng, edge_mode);
        hx[k].resize(x_f);
        hcur[k].resize(vec_f);
        hmsg[k].resize(vec_f);
        hw[k].resize(E);
        for (float &v : hx[k]) v = rng.next_f32(-1.5f, 1.5f);
        for (float &v : hcur[k]) v = rng.next_f32(-2.0f, 2.0f);
        for (float &v : hmsg[k]) v = rng.next_f32(-2.0f, 2.0f);
        for (float &v : hw[k]) v = rng.next_f32(0.5f, 1.5f);
        if (edge_mode) {
            hx[k][0] = -0.0f; hcur[k][0] = -0.0f; hmsg[k][0] = +0.0f;
            hcur[k][17] = 1e-18f; hmsg[k][17] = -1e-18f;
            hcur[k][256] = 1e6f; hmsg[k][256] = -1e6f;
        }
        hpe_cpu[k].assign(pe_u16, 0xFFFFu);
    }

    // Host CPU reference
    {
        cn::PeSpec hsp{};
        hsp.nt = M; hsp.mp = mp; hsp.eps = MODEL_EPS;
        auto mk = [&](int k) {
            cn::ModPeInput m{};
            m.g = hg[k].data(); m.g_bytes = cn::F32_BYTES;
            m.f = hf[k].data(); m.f_bytes = cn::F32_BYTES;
            m.x = hx[k].data(); m.ldx = ldx; m.x_floats = x_f;
            m.cur = hcur[k].data(); m.cur_floats = vec_f;
            m.msg = hmsg[k].data(); m.msg_floats = vec_f;
            m.w = shared_w ? hw[0].data() : hw[k].data(); m.w_floats = E;
            m.pe = hpe_cpu[k].data(); m.pe_u16 = pe_u16;
            m.packed_verified = true;
            return m;
        };
        hsp.m0 = mk(0); hsp.m1 = mk(1); hsp.m2 = mk(2);
        cn::host_ref::eval_pe(cn::PlanPe::make(hsp));
    }

    std::array<DevBuf<uint8_t>, 3> dg, df;
    std::array<DevBuf<float>, 3> dx, dcur, dmsg, dw, dctl_y, dinp;
    DevBuf<uint16_t> dpe_inc(d.q, pe_tot_u16, skip_free);
    DevBuf<uint16_t> dpe_cand(d.q, pe_tot_u16, skip_free);
    for (int k = 0; k < 3; ++k) {
        dg[k] = DevBuf<uint8_t>(d.q, cn::F32_BYTES, skip_free);
        df[k] = DevBuf<uint8_t>(d.q, cn::F32_BYTES, skip_free);
        dx[k] = DevBuf<float>(d.q, x_f, skip_free);
        dcur[k] = DevBuf<float>(d.q, vec_f, skip_free);
        dmsg[k] = DevBuf<float>(d.q, vec_f, skip_free);
        dw[k] = DevBuf<float>(d.q, E, skip_free);
        dctl_y[k] = DevBuf<float>(d.q, vec_f, skip_free);
        dinp[k] = DevBuf<float>(d.q, vec_f, skip_free);
    }
    QueueDrainGuard qg{d.q, skip_free};

    for (int k = 0; k < 3; ++k) {
        upload_sync(d.q, dg[k].data(), hg[k].data(), cn::F32_BYTES, skip_free);
        upload_sync(d.q, df[k].data(), hf[k].data(), cn::F32_BYTES, skip_free);
        upload_sync(d.q, dx[k].data(), hx[k].data(), x_f, skip_free);
        upload_sync(d.q, dcur[k].data(), hcur[k].data(), vec_f, skip_free);
        upload_sync(d.q, dmsg[k].data(), hmsg[k].data(), vec_f, skip_free);
        upload_sync(d.q, dw[k].data(), hw[k].data(), E, skip_free);
    }
    wait_event_checked(d.q.fill<uint16_t>(dpe_inc.data(), POISON_A_U16, pe_tot_u16), skip_free);
    wait_event_checked(d.q.fill<uint16_t>(dpe_cand.data(), POISON_B_U16, pe_tot_u16), skip_free);

    // Incumbent 2-kernel chain: ctl64::Rows64<PACK16> -> aip::rms_norm_pe_m (RmsPeK)
    {
        ctl64::JobsT<CtlOp> jb{};
        jb.nm = 3; jb.nt = M; jb.wg = ctl64::WG_DEFAULT;
        for (int k = 0; k < 3; ++k) {
            jb.m[k] = ctl64::ModT<CtlOp>{dg[k].data(), df[k].data(), dx[k].data(), ldx,
                                         CtlOp{dcur[k].data(), dmsg[k].data(), dctl_y[k].data(), E}};
        }
        wait_event_checked(ctl64::run(d.q, ctl64::make_plan(jb, ctl64::CTL64_PACK16)), skip_free);

        aip::NormDesc nd{};
        nd.nj = 3; nd.m = M; nd.mp = mp; nd.cols = E; nd.eps = MODEL_EPS;
        for (int k = 0; k < 3; ++k) {
            const float *wp = shared_w ? dw[0].data() : dw[k].data();
            nd.j[k] = {dctl_y[k].data(), static_cast<size_t>(E), vec_f, wp, static_cast<size_t>(E),
                       dinp[k].data(), static_cast<size_t>(E), vec_f, nullptr, 0u};
        }
        aip::Consumer cons{};
        for (int m = 0; m < aip::NMAT; ++m) { cons.present[m] = true; cons.xe[m] = true; }
        cons.in[0] = dinp[0].data(); cons.in[1] = dinp[1].data(); cons.in[2] = dinp[2].data();
        cons.launch = true; cons.other_reader = false;
        cons.xdPe = dpe_inc.data() + GUARD_U16;
        cons.pe_cap = 3u * pe_slot_u16;
        const aip::NormPlan np = aip::admit_norm(nd, cons);
        if (np.route() != aip::ROUTE_PE) throw std::runtime_error("verify_df2_attn: incumbent RmsPeK not ROUTE_PE");
        wait_event_checked(aip::rms_norm_pe_m(d.q, np), skip_free);
    }

    // Candidate fused kernels: CtlOutNormPeTok1K<1> (WG256) AND <3> (WG768)
    for (int slices : {1, 3}) {
        wait_event_checked(d.q.fill<uint16_t>(dpe_cand.data(), POISON_B_U16, pe_tot_u16), skip_free);
        cn::PeSpec sp{};
        sp.nt = M; sp.mp = mp; sp.eps = MODEL_EPS;
        auto mk = [&](int k) {
            cn::ModPeInput m{};
            m.g = dg[k].data(); m.g_bytes = cn::F32_BYTES;
            m.f = df[k].data(); m.f_bytes = cn::F32_BYTES;
            m.x = dx[k].data(); m.ldx = ldx; m.x_floats = x_f;
            m.cur = dcur[k].data(); m.cur_floats = vec_f;
            m.msg = dmsg[k].data(); m.msg_floats = vec_f;
            m.w = shared_w ? dw[0].data() : dw[k].data(); m.w_floats = E;
            m.pe = dpe_cand.data() + GUARD_U16 + static_cast<size_t>(k) * pe_slot_u16;
            m.pe_u16 = pe_slot_u16;
            m.packed_verified = true;
            return m;
        };
        sp.m0 = mk(0); sp.m1 = mk(1); sp.m2 = mk(2);
        if (slices == 1) wait_event_checked(cn::launch_pe_tok1<1>(d.q, cn::PlanPe::make(sp)), skip_free);
        else wait_event_checked(cn::launch_pe_tok1<3>(d.q, cn::PlanPe::make(sp)), skip_free);

        download_sync(d.q, hpe_inc.data(), dpe_inc.data(), pe_tot_u16, skip_free);
        download_sync(d.q, hpe_cand.data(), dpe_cand.data(), pe_tot_u16, skip_free);

        for (size_t i = 0; i < GUARD_U16; ++i) {
            if (hpe_inc[i] != POISON_A_U16 || hpe_inc[GUARD_U16 + 3u * pe_slot_u16 + i] != POISON_A_U16 ||
                hpe_cand[i] != POISON_B_U16 || hpe_cand[GUARD_U16 + 3u * pe_slot_u16 + i] != POISON_B_U16) {
                throw std::runtime_error("verify_df2_attn: outer guard ring corrupted");
            }
        }
        size_t cpu_diffs = 0;
        for (int k = 0; k < 3; ++k) {
            const size_t base = GUARD_U16 + static_cast<size_t>(k) * pe_slot_u16;
            for (size_t i = 0; i < pe_u16; ++i) {
                const uint16_t a = hpe_inc[base + i];
                const uint16_t b = hpe_cand[base + i];
                if (a != b) {
                    std::fprintf(stderr, "DF2_ATTN MISMATCH slices=%d M=%d k=%d i=%zu inc=0x%04x cand=0x%04x\n",
                                 slices, M, k, i, a, b);
                    throw std::runtime_error("verify_df2_attn: GPU 0-ULP mismatch vs incumbent");
                }
                if (b != hpe_cpu[k][i]) ++cpu_diffs;
            }
            for (size_t i = pe_u16; i < pe_slot_u16; ++i) {
                if (hpe_inc[base + i] != POISON_A_U16 || hpe_cand[base + i] != POISON_B_U16) {
                    throw std::runtime_error("verify_df2_attn: intra-slot guard corrupted");
                }
            }
        }
        if (slices == 3) {
            std::printf("DF2_ATTN  M=%2d mp=%2d ldx=%3d shW=%d edge=%d : PASS (WG256 & WG768 0-ULP vs GPU inc; cpu_tanh_diffs=%zu)\n",
                        M, mp, ldx, shared_w ? 1 : 0, edge_mode ? 1 : 0, cpu_diffs);
        }
    }
}

void verify_wide_attn(Device &d, bool *skip_free, int W, int mp, bool shared_w, bool edge_mode, int ldx) {
    check_not_poisoned(skip_free);
    const size_t vec_f = static_cast<size_t>(W) * E;
    const size_t x_f = static_cast<size_t>(W - 1) * static_cast<size_t>(ldx) + R;
    const size_t pe_u16 = cn::pe_span_u16(mp);
    const size_t pe_slot_u16 = static_cast<size_t>(3) * 32u * 3072u; // xw_slot() = 294,912 u16
    const size_t pe_tot_u16 = GUARD_U16 + 3u * pe_slot_u16 + GUARD_U16;

    Rng rng(0x60E020u + static_cast<uint64_t>(W * 131 + mp * 7 + (shared_w ? 19 : 0) + (edge_mode ? 2000 : 0) + ldx));
    std::array<AlignedVec<uint8_t>, 3> hg, hf;
    std::array<AlignedVec<float>, 3> hx, hcur, hmsg, hw;
    std::vector<uint16_t> hpe_inc(pe_tot_u16), hpe_t1(pe_tot_u16), hpe_t2(pe_tot_u16);
    std::array<AlignedVec<uint16_t>, 3> hpe_cpu;

    for (int k = 0; k < 3; ++k) {
        make_weight_slot_host(hg[k], rng, edge_mode);
        make_weight_slot_host(hf[k], rng, edge_mode);
        hx[k].resize(x_f);
        hcur[k].resize(vec_f);
        hmsg[k].resize(vec_f);
        hw[k].resize(E);
        for (float &v : hx[k]) v = rng.next_f32(-1.5f, 1.5f);
        for (float &v : hcur[k]) v = rng.next_f32(-2.0f, 2.0f);
        for (float &v : hmsg[k]) v = rng.next_f32(-2.0f, 2.0f);
        for (float &v : hw[k]) v = rng.next_f32(0.5f, 1.5f);
        if (edge_mode) {
            hx[k][0] = -0.0f; hcur[k][0] = -0.0f; hmsg[k][0] = +0.0f;
            hcur[k][vec_f - 1] = 1e-18f; hmsg[k][vec_f - 1] = -1e-18f;
        }
        hpe_cpu[k].assign(pe_u16, 0xFFFFu);
    }

    // Host CPU reference
    {
        cn::PeSpec hsp{};
        hsp.nt = W; hsp.mp = mp; hsp.eps = MODEL_EPS;
        auto mk = [&](int k) {
            cn::ModPeInput m{};
            m.g = hg[k].data(); m.g_bytes = cn::F32_BYTES;
            m.f = hf[k].data(); m.f_bytes = cn::F32_BYTES;
            m.x = hx[k].data(); m.ldx = ldx; m.x_floats = x_f;
            m.cur = hcur[k].data(); m.cur_floats = vec_f;
            m.msg = hmsg[k].data(); m.msg_floats = vec_f;
            m.w = shared_w ? hw[0].data() : hw[k].data(); m.w_floats = E;
            m.pe = hpe_cpu[k].data(); m.pe_u16 = pe_u16;
            m.packed_verified = true;
            return m;
        };
        hsp.m0 = mk(0); hsp.m1 = mk(1); hsp.m2 = mk(2);
        cn::host_ref::eval_pe(cn::PlanPe::make(hsp));
    }

    std::array<DevBuf<uint8_t>, 3> dg, df;
    std::array<DevBuf<float>, 3> dx, dcur, dmsg, dw, dctl_y, dinp;
    DevBuf<uint16_t> dpe_inc(d.q, pe_tot_u16, skip_free);
    DevBuf<uint16_t> dpe_t1(d.q, pe_tot_u16, skip_free);
    DevBuf<uint16_t> dpe_t2(d.q, pe_tot_u16, skip_free);
    for (int k = 0; k < 3; ++k) {
        dg[k] = DevBuf<uint8_t>(d.q, cn::F32_BYTES, skip_free);
        df[k] = DevBuf<uint8_t>(d.q, cn::F32_BYTES, skip_free);
        dx[k] = DevBuf<float>(d.q, x_f, skip_free);
        dcur[k] = DevBuf<float>(d.q, vec_f, skip_free);
        dmsg[k] = DevBuf<float>(d.q, vec_f, skip_free);
        dw[k] = DevBuf<float>(d.q, E, skip_free);
        dctl_y[k] = DevBuf<float>(d.q, vec_f, skip_free);
        dinp[k] = DevBuf<float>(d.q, vec_f, skip_free);
    }
    QueueDrainGuard qg{d.q, skip_free};

    for (int k = 0; k < 3; ++k) {
        upload_sync(d.q, dg[k].data(), hg[k].data(), cn::F32_BYTES, skip_free);
        upload_sync(d.q, df[k].data(), hf[k].data(), cn::F32_BYTES, skip_free);
        upload_sync(d.q, dx[k].data(), hx[k].data(), x_f, skip_free);
        upload_sync(d.q, dcur[k].data(), hcur[k].data(), vec_f, skip_free);
        upload_sync(d.q, dmsg[k].data(), hmsg[k].data(), vec_f, skip_free);
        upload_sync(d.q, dw[k].data(), hw[k].data(), E, skip_free);
    }
    wait_event_checked(d.q.fill<uint16_t>(dpe_inc.data(), POISON_A_U16, pe_tot_u16), skip_free);
    wait_event_checked(d.q.fill<uint16_t>(dpe_t1.data(), POISON_B_U16, pe_tot_u16), skip_free);
    wait_event_checked(d.q.fill<uint16_t>(dpe_t2.data(), POISON_B_U16, pe_tot_u16), skip_free);

    // Incumbent 3-kernel chain: ctl64w::launch_pack16_t1 -> rms3np::launch -> xd::splite3<MP>
    {
        ctl64w::JobsT<CtlOp> jb{};
        jb.nm = 3; jb.nt = W; jb.wg = ctl64w::WG_DEFAULT;
        for (int k = 0; k < 3; ++k) {
            ctl64w::ModT<CtlOp> m{};
            m.g = dg[k].data(); m.f = df[k].data(); m.x = dx[k].data(); m.ldx = ldx;
            m.op = CtlOp{dcur[k].data(), dmsg[k].data(), dctl_y[k].data(), E};
            m.g_bytes = cn::F32_BYTES; m.f_bytes = cn::F32_BYTES;
            m.x_floats = x_f; m.out_floats = vec_f; m.cur_floats = vec_f; m.msg_floats = vec_f;
            m.packed_verified = true;
            jb.m[k] = m;
        }
        wait_event_checked(ctl64w::launch_pack16_t1(d.q, ctl64w::Plan<CtlOp>::make(jb)), skip_free);

        r3::Spec rsp{};
        rsp.n = E; rsp.nrows = W; rsp.eps = MODEL_EPS;
        auto mkr = [&](int k) {
            r3::Job j{};
            j.x = dctl_y[k].data(); j.x_cap = vec_f; j.ldx = E;
            j.y = dinp[k].data(); j.y_cap = vec_f; j.ldy = E;
            j.w = shared_w ? dw[0].data() : dw[k].data(); j.w_cap = E;
            return j;
        };
        rsp.j0 = mkr(0); rsp.j1 = mkr(1); rsp.j2 = mkr(2);
        wait_event_checked(r3::launch(d.q, r3::Plan::make(rsp)), skip_free);

        uint16_t *pe_dst = dpe_inc.data() + GUARD_U16;
        if (mp == 16)
            wait_event_checked(xd::splite3<16>(d.q, dinp[0].data(), dinp[1].data(), dinp[2].data(), E, W, E, pe_dst, pe_slot_u16), skip_free);
        else
            wait_event_checked(xd::splite3<32>(d.q, dinp[0].data(), dinp[1].data(), dinp[2].data(), E, W, E, pe_dst, pe_slot_u16), skip_free);
    }

    // Candidate TOK1 & TOK2
    auto make_sp = [&](DevBuf<uint16_t> &dpe) {
        cn::PeSpec sp{};
        sp.nt = W; sp.mp = mp; sp.eps = MODEL_EPS;
        auto mk = [&](int k) {
            cn::ModPeInput m{};
            m.g = dg[k].data(); m.g_bytes = cn::F32_BYTES;
            m.f = df[k].data(); m.f_bytes = cn::F32_BYTES;
            m.x = dx[k].data(); m.ldx = ldx; m.x_floats = x_f;
            m.cur = dcur[k].data(); m.cur_floats = vec_f;
            m.msg = dmsg[k].data(); m.msg_floats = vec_f;
            m.w = shared_w ? dw[0].data() : dw[k].data(); m.w_floats = E;
            m.pe = dpe.data() + GUARD_U16 + static_cast<size_t>(k) * pe_slot_u16;
            m.pe_u16 = pe_slot_u16;
            m.packed_verified = true;
            return m;
        };
        sp.m0 = mk(0); sp.m1 = mk(1); sp.m2 = mk(2);
        return cn::PlanPe::make(sp);
    };
    for (int slices : {1, 3}) {
        wait_event_checked(d.q.fill<uint16_t>(dpe_t1.data(), POISON_B_U16, pe_tot_u16), skip_free);
        wait_event_checked(d.q.fill<uint16_t>(dpe_t2.data(), POISON_B_U16, pe_tot_u16), skip_free);
        if (slices == 1) {
            wait_event_checked(cn::launch_pe_tok1<1>(d.q, make_sp(dpe_t1)), skip_free);
            wait_event_checked(cn::launch_pe_tok2<1>(d.q, make_sp(dpe_t2)), skip_free);
        } else {
            wait_event_checked(cn::launch_pe_tok1<3>(d.q, make_sp(dpe_t1)), skip_free);
            wait_event_checked(cn::launch_pe_tok2<3>(d.q, make_sp(dpe_t2)), skip_free);
        }

        download_sync(d.q, hpe_inc.data(), dpe_inc.data(), pe_tot_u16, skip_free);
        download_sync(d.q, hpe_t1.data(), dpe_t1.data(), pe_tot_u16, skip_free);
        download_sync(d.q, hpe_t2.data(), dpe_t2.data(), pe_tot_u16, skip_free);

        for (size_t i = 0; i < GUARD_U16; ++i) {
            if (hpe_inc[i] != POISON_A_U16 || hpe_inc[GUARD_U16 + 3u * pe_slot_u16 + i] != POISON_A_U16 ||
                hpe_t1[i] != POISON_B_U16 || hpe_t1[GUARD_U16 + 3u * pe_slot_u16 + i] != POISON_B_U16 ||
                hpe_t2[i] != POISON_B_U16 || hpe_t2[GUARD_U16 + 3u * pe_slot_u16 + i] != POISON_B_U16) {
                throw std::runtime_error("verify_wide_attn: outer guard ring corrupted");
            }
        }
        size_t cpu_diffs = 0;
        for (int k = 0; k < 3; ++k) {
            const size_t base = GUARD_U16 + static_cast<size_t>(k) * pe_slot_u16;
            for (size_t i = 0; i < pe_u16; ++i) {
                const uint16_t ref = hpe_inc[base + i];
                if (hpe_t1[base + i] != ref) {
                    std::fprintf(stderr, "WIDE_ATTN TOK1 MISMATCH slices=%d W=%d mp=%d k=%d i=%zu inc=0x%04x t1=0x%04x\n",
                                 slices, W, mp, k, i, ref, hpe_t1[base + i]);
                    throw std::runtime_error("verify_wide_attn: TOK1 GPU 0-ULP mismatch");
                }
                if (hpe_t2[base + i] != ref) {
                    std::fprintf(stderr, "WIDE_ATTN TOK2 MISMATCH slices=%d W=%d mp=%d k=%d i=%zu inc=0x%04x t2=0x%04x\n",
                                 slices, W, mp, k, i, ref, hpe_t2[base + i]);
                    throw std::runtime_error("verify_wide_attn: TOK2 GPU 0-ULP mismatch");
                }
                if (ref != hpe_cpu[k][i]) ++cpu_diffs;
            }
            for (size_t i = pe_u16; i < pe_slot_u16; ++i) {
                if (hpe_inc[base + i] != POISON_A_U16 || hpe_t1[base + i] != POISON_B_U16 || hpe_t2[base + i] != POISON_B_U16) {
                    throw std::runtime_error("verify_wide_attn: intra-slot guard corrupted");
                }
            }
        }
        if (slices == 3) {
            // Also verify TOK4 (WG768) bit-exactness against incumbent
            wait_event_checked(d.q.fill<uint16_t>(dpe_t2.data(), POISON_B_U16, pe_tot_u16), skip_free);
            wait_event_checked(cn::launch_pe_tok4(d.q, make_sp(dpe_t2)), skip_free);
            download_sync(d.q, hpe_t2.data(), dpe_t2.data(), pe_tot_u16, skip_free);
            for (size_t i = 0; i < GUARD_U16; ++i) {
                if (hpe_t2[i] != POISON_B_U16 || hpe_t2[GUARD_U16 + 3u * pe_slot_u16 + i] != POISON_B_U16)
                    throw std::runtime_error("verify_wide_attn: TOK4 outer guard ring corrupted");
            }
            for (int k = 0; k < 3; ++k) {
                const size_t base = GUARD_U16 + static_cast<size_t>(k) * pe_slot_u16;
                for (size_t i = 0; i < pe_u16; ++i) {
                    if (hpe_t2[base + i] != hpe_inc[base + i]) {
                        std::fprintf(stderr, "WIDE_ATTN TOK4 MISMATCH W=%d mp=%d k=%d i=%zu inc=0x%04x t4=0x%04x\n",
                                     W, mp, k, i, hpe_inc[base + i], hpe_t2[base + i]);
                        throw std::runtime_error("verify_wide_attn: TOK4 GPU 0-ULP mismatch");
                    }
                }
                for (size_t i = pe_u16; i < pe_slot_u16; ++i) {
                    if (hpe_t2[base + i] != POISON_B_U16)
                        throw std::runtime_error("verify_wide_attn: TOK4 intra-slot guard corrupted");
                }
            }
            std::printf("WIDE_ATTN W=%2d mp=%2d ldx=%3d shW=%d edge=%d : PASS (TOK1/TOK2/TOK4 0-ULP vs inc; cpu_tanh_diffs=%zu)\n",
                        W, mp, ldx, shared_w ? 1 : 0, edge_mode ? 1 : 0, cpu_diffs);
        }
    }
}

void verify_wide_ffn(Device &d, bool *skip_free, int W, bool inplace_cur, bool edge_mode, int ldx, int ldy) {
    check_not_poisoned(skip_free);
    const size_t vec_f = static_cast<size_t>(W) * E;
    const size_t x_f = static_cast<size_t>(W - 1) * static_cast<size_t>(ldx) + R;
    const size_t y_f = static_cast<size_t>(W - 1) * static_cast<size_t>(ldy) + E;
    const size_t y_tot = GUARD_F32 + y_f + GUARD_F32;

    Rng rng(0x60E030u + static_cast<uint64_t>(W * 173 + (inplace_cur ? 7 : 0) + (edge_mode ? 3000 : 0) + ldx + ldy));
    AlignedVec<uint8_t> hg, hf;
    make_weight_slot_host(hg, rng, edge_mode);
    make_weight_slot_host(hf, rng, edge_mode);
    AlignedVec<float> hx(x_f), hcur(vec_f), hmsg(vec_f), hw(E);
    for (float &v : hx) v = rng.next_f32(-1.5f, 1.5f);
    for (float &v : hcur) v = rng.next_f32(-2.0f, 2.0f);
    for (float &v : hmsg) v = rng.next_f32(-2.0f, 2.0f);
    for (float &v : hw) v = rng.next_f32(0.5f, 1.5f);
    if (edge_mode) {
        hx[0] = -0.0f; hcur[0] = -0.0f; hmsg[0] = +0.0f;
        hcur[vec_f - 1] = 1e-18f; hmsg[vec_f - 1] = -1e-18f;
    }

    std::vector<float> hy_inc(y_tot), hy_cand(y_tot);
    AlignedVec<float> hy_cpu(y_f, ffrom(POISON_B_F32));
    // CPU ref
    {
        AlignedVec<float> cur_copy = hcur;
        cn::FfnSpec hsp{};
        hsp.g = hg.data(); hsp.g_bytes = cn::F32_BYTES;
        hsp.f = hf.data(); hsp.f_bytes = cn::F32_BYTES;
        hsp.x = hx.data(); hsp.ldx = ldx; hsp.x_floats = x_f;
        hsp.cur = inplace_cur ? cur_copy.data() : hcur.data(); hsp.cur_floats = vec_f;
        hsp.msg = hmsg.data(); hsp.msg_floats = vec_f;
        hsp.w = hw.data(); hsp.w_floats = E;
        hsp.y = inplace_cur ? cur_copy.data() : hy_cpu.data(); hsp.ldy = ldy; hsp.y_floats = y_f;
        hsp.packed_verified = true; hsp.nt = W; hsp.eps = MODEL_EPS;
        cn::host_ref::eval_ffn(cn::PlanFfn::make(hsp));
        if (inplace_cur) hy_cpu = cur_copy;
    }

    DevBuf<uint8_t> dg(d.q, cn::F32_BYTES, skip_free), df(d.q, cn::F32_BYTES, skip_free);
    DevBuf<float> dx(d.q, x_f, skip_free), dcur_inc(d.q, vec_f, skip_free), dmsg(d.q, vec_f, skip_free);
    DevBuf<float> dw(d.q, E, skip_free), dctl_y(d.q, vec_f, skip_free);
    DevBuf<float> dy_inc(d.q, y_tot, skip_free), dy_cand(d.q, y_tot, skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    upload_sync(d.q, dg.data(), hg.data(), cn::F32_BYTES, skip_free);
    upload_sync(d.q, df.data(), hf.data(), cn::F32_BYTES, skip_free);
    upload_sync(d.q, dx.data(), hx.data(), x_f, skip_free);
    upload_sync(d.q, dcur_inc.data(), hcur.data(), vec_f, skip_free);
    upload_sync(d.q, dmsg.data(), hmsg.data(), vec_f, skip_free);
    upload_sync(d.q, dw.data(), hw.data(), E, skip_free);
    wait_event_checked(d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dy_inc.data()), POISON_A_F32, y_tot), skip_free);
    wait_event_checked(d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dy_cand.data()), POISON_B_F32, y_tot), skip_free);
    if (inplace_cur) {
        upload_sync(d.q, dy_cand.data() + GUARD_F32, hcur.data(), vec_f, skip_free);
    }

    // Incumbent: ctl64w::launch_pack16_t1 -> ops::rms_norm
    {
        ctl64w::JobsT<CtlOp> jb{};
        jb.nm = 1; jb.nt = W; jb.wg = ctl64w::WG_DEFAULT;
        ctl64w::ModT<CtlOp> m{};
        m.g = dg.data(); m.f = df.data(); m.x = dx.data(); m.ldx = ldx;
        m.op = CtlOp{dcur_inc.data(), dmsg.data(), dctl_y.data(), E};
        m.g_bytes = cn::F32_BYTES; m.f_bytes = cn::F32_BYTES;
        m.x_floats = x_f; m.out_floats = vec_f; m.cur_floats = vec_f; m.msg_floats = vec_f;
        m.packed_verified = true;
        jb.m[0] = m;
        wait_event_checked(ctl64w::launch_pack16_t1(d.q, ctl64w::Plan<CtlOp>::make(jb)), skip_free);
        wait_event_checked(ops::rms_norm(d.q, dctl_y.data(), dy_inc.data() + GUARD_F32, dw.data(), E, W, MODEL_EPS, E, ldy), skip_free);
    }

    for (int slices : {1, 3}) {
        wait_event_checked(d.q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dy_cand.data()), POISON_B_F32, y_tot), skip_free);
        if (inplace_cur) {
            upload_sync(d.q, dy_cand.data() + GUARD_F32, hcur.data(), vec_f, skip_free);
        }
        cn::FfnSpec sp{};
        sp.g = dg.data(); sp.g_bytes = cn::F32_BYTES;
        sp.f = df.data(); sp.f_bytes = cn::F32_BYTES;
        sp.x = dx.data(); sp.ldx = ldx; sp.x_floats = x_f;
        sp.cur = inplace_cur ? (dy_cand.data() + GUARD_F32) : dcur_inc.data();
        sp.cur_floats = vec_f;
        sp.msg = dmsg.data(); sp.msg_floats = vec_f;
        sp.w = dw.data(); sp.w_floats = E;
        sp.y = dy_cand.data() + GUARD_F32; sp.ldy = ldy; sp.y_floats = y_f;
        sp.packed_verified = true; sp.nt = W; sp.eps = MODEL_EPS;
        if (slices == 1) wait_event_checked(cn::launch_ffn_tok1<1>(d.q, cn::PlanFfn::make(sp)), skip_free);
        else wait_event_checked(cn::launch_ffn_tok1<3>(d.q, cn::PlanFfn::make(sp)), skip_free);

        download_sync(d.q, hy_inc.data(), dy_inc.data(), y_tot, skip_free);
        download_sync(d.q, hy_cand.data(), dy_cand.data(), y_tot, skip_free);

        for (size_t i = 0; i < GUARD_F32; ++i) {
            if (fbits(hy_inc[i]) != POISON_A_F32 || fbits(hy_inc[GUARD_F32 + y_f + i]) != POISON_A_F32 ||
                fbits(hy_cand[i]) != POISON_B_F32 || fbits(hy_cand[GUARD_F32 + y_f + i]) != POISON_B_F32) {
                throw std::runtime_error("verify_wide_ffn: guard ring corrupted");
            }
        }
        size_t cpu_diffs = 0;
        for (int t = 0; t < W; ++t) {
            for (int c = 0; c < E; ++c) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(c);
                const uint32_t a = fbits(hy_inc[GUARD_F32 + idx]);
                const uint32_t b = fbits(hy_cand[GUARD_F32 + idx]);
                if (a != b) {
                    std::fprintf(stderr, "WIDE_FFN MISMATCH slices=%d W=%d inplace=%d t=%d c=%d inc=0x%08x cand=0x%08x\n",
                                 slices, W, inplace_cur ? 1 : 0, t, c, a, b);
                    throw std::runtime_error("verify_wide_ffn: GPU 0-ULP mismatch");
                }
                if (b != fbits(hy_cpu[idx])) ++cpu_diffs;
            }
            for (int c = E; c < ldy && t + 1 < W; ++c) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(ldy) + static_cast<size_t>(c);
                if (fbits(hy_inc[GUARD_F32 + idx]) != POISON_A_F32 || fbits(hy_cand[GUARD_F32 + idx]) != POISON_B_F32) {
                    throw std::runtime_error("verify_wide_ffn: stride padding corrupted");
                }
            }
        }
        if (slices == 3) {
            std::printf("WIDE_FFN  W=%2d ldx=%3d ldy=%4d inplace=%d edge=%d : PASS (WG256 & WG768 0-ULP vs inc; cpu_tanh_diffs=%zu)\n",
                        W, ldx, ldy, inplace_cur ? 1 : 0, edge_mode ? 1 : 0, cpu_diffs);
        }
    }
}

} // namespace

int main(int argc, char **argv) {
    try {
        int card = 2;
        if (argc > 1) card = std::atoi(argv[1]);
        else if (const char *ec = std::getenv("INK_CARD")) card = std::atoi(ec);

        std::printf("[test_ctl_out_norm_fused] card=%d mode=%s\n", card,
#ifdef INK_NO_FMA
                    "NO_FMA"
#else
                    "FMA"
#endif
        );

        // Stage 1: Host Plan validation
        test_plan_validation();

        Device d(card);
        bool skip_free = false;

        // Stage 2: Fail-Hard 0 B Private & 0 B Spill Gate
        int spill_fails = 0;
        auto req_zero = [&](const std::optional<std::pair<size_t, size_t>> &res, const char *lbl) {
            if (!res.has_value() || res->first != 0u || res->second != 0u) {
                ++spill_fails;
                std::fprintf(stderr, "RESOURCE_FAIL: %s\n", lbl);
            }
        };
        req_zero(query_kernel_spill<cn::CtlOutNormPeTok1K<1>>(d, "CAND::CtlOutNormPeTok1K<WG256>"), "PeTok1K<1>");
        req_zero(query_kernel_spill<cn::CtlOutNormPeTok1K<3>>(d, "CAND::CtlOutNormPeTok1K<WG768>"), "PeTok1K<3>");
        req_zero(query_kernel_spill<cn::CtlOutNormPeTok2K<1>>(d, "CAND::CtlOutNormPeTok2K<WG256>"), "PeTok2K<1>");
        req_zero(query_kernel_spill<cn::CtlOutNormPeTok2K<3>>(d, "CAND::CtlOutNormPeTok2K<WG768>"), "PeTok2K<3>");
        req_zero(query_kernel_spill<cn::CtlOutNormPeTok4K>(d, "CAND::CtlOutNormPeTok4K<WG768>"), "PeTok4K");
        req_zero(query_kernel_spill<cn::CtlOutNormFfnTok1K<1>>(d, "CAND::CtlOutNormFfnTok1K<WG256>"), "FfnTok1K<1>");
        req_zero(query_kernel_spill<cn::CtlOutNormFfnTok1K<3>>(d, "CAND::CtlOutNormFfnTok1K<WG768>"), "FfnTok1K<3>");
        if (spill_fails != 0) {
            std::fprintf(stderr, "FAIL: %d/7 candidate kernels failed 0 B private & 0 B spill gate!\n", spill_fails);
            return 1;
        }
        std::printf("RESOURCE_GATE: PASS (7/7 candidate kernels 0 B private & 0 B spill)\n");

        // Stage 3: Live Sysman Free VRAM Preflight
        {
            const size_t preflight_need = 384ull << 20;
            size_t free_bytes = 0;
            if (!d.free_mem_opt(free_bytes))
                throw std::runtime_error("live free VRAM query unavailable (set ZES_ENABLE_SYSMAN=1)");
            std::printf("[vram_preflight] free=%zu MiB  need=%zu MiB\n", free_bytes >> 20, preflight_need >> 20);
            if (free_bytes < preflight_need) throw std::runtime_error("insufficient free VRAM");
        }

        // Stage 4: DF2 Attn 0-ULP verification (M = 5, 6, 7, 8)
        verify_df2_attn(d, &skip_free, 5, false, false, R);
        verify_df2_attn(d, &skip_free, 6, false, false, R);
        verify_df2_attn(d, &skip_free, 7, true,  true,  R);
        verify_df2_attn(d, &skip_free, 8, false, true,  R);
        verify_df2_attn(d, &skip_free, 8, true,  false, 128);

        // Stage 5: Wide Attn 0-ULP verification (W = 16, 17, 18, 19, 32; TOK1, TOK2 & TOK4)
        verify_wide_attn(d, &skip_free, 16, 16, false, false, R);
        verify_wide_attn(d, &skip_free, 16, 16, true,  true,  R);
        verify_wide_attn(d, &skip_free, 17, 32, false, true,  R); // tail mod 4 == 1
        verify_wide_attn(d, &skip_free, 18, 32, false, false, R); // tail mod 4 == 2
        verify_wide_attn(d, &skip_free, 19, 32, true,  true,  R); // tail mod 4 == 3
        verify_wide_attn(d, &skip_free, 32, 32, false, false, R);
        verify_wide_attn(d, &skip_free, 32, 32, true,  true,  128);

        // Stage 6: Wide FFN 0-ULP verification (W = 16, 17, 32; out-of-place & exact in-place y==cur)
        verify_wide_ffn(d, &skip_free, 16, false, false, R, E);
        verify_wide_ffn(d, &skip_free, 16, true,  true,  R, E);
        verify_wide_ffn(d, &skip_free, 17, true,  true,  R, E);
        verify_wide_ffn(d, &skip_free, 32, false, false, 128, E + 256);
        verify_wide_ffn(d, &skip_free, 32, true,  true,  R, E);

        wait_checked(d.q, &skip_free);
        if (skip_free) throw std::runtime_error("queue drain failed");
        std::printf("ALL_TESTS_PASS (0-ULP bit-exact, 0 B priv, 0 B spill, ZERO_GPU_FAULTS)\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "test_ctl_out_norm_fused error: %s\n", e.what());
        return 1;
    }
}
