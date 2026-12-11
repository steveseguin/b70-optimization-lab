// test_attn_prep_nopriv.cpp: GPU + CPU 0-ULP bit-exactness and fail-closed resource/Plan verification for
// Mega-Win #58D (src/attn_prep_nopriv.hpp — Zero-Private-Stack ApoDcNoPrivK & ApoRtNoPrivK<8, DO_BIAS>).
//
// Coverage:
//   - Strict oneAPI 2026.1 0 B private & 0 B spill gate on ALL 3 candidate kernels:
//       ApoDcNoPrivK, ApoRtNoPrivK<8, true>, ApoRtNoPrivK<8, false> (+ incumbent readout).
//   - Fail-closed Plan::make validation (bounds, alignment, km ring collision, vld, r_head_off/stride,
//     byte overflow, 64-bit address wrap, overlaps, ntok==1 vs ntok>1 st_out/st_in aliasing).
//   - Fail-closed live Sysman free VRAM preflight.
//   - Raw-bit 0-ULP GPU-vs-GPU comparison vs live incumbent apo::attn_prep_dc & apo::attn_prep_tiles<8, false>
//     AND independent CPU aponp::host_ref::eval across:
//       * M in {1, 2, 3, 4, 5, 6, 7, 8}
//       * HKV in {2, 4, 8} (NH = 3 * HKV -> TP=4, TP=2, 1xB70)
//       * SWA (full=false, ring km=1023 with pos0 wrap-around) & Full (full=true, dynK/dynV, tau, vld>0 & vld==0)
//       * Short (tab_live=128, 384), Long (tab_live=640, 1024, 0), and tab==nullptr (DO_BIAS=false)
//       * Speculative keep_states (st_tok != nullptr with padded sst), optional Kx/Vx on & off
//       * Non-zero r_head_off / r_head_stride (TP=2 & TP=4 full-attn slices), Rt bias_first=false
//       * Signed zeros (-0.0f / +0.0f) and subnormals
//       * Every output word + untouched tail tab segments [nch*128, ext) + leading/trailing physical canary guards.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/device.hpp"
#include "../src/fused.hpp"
#include "../src/attn_prep_opt.hpp"
#include "../src/attn_prep_nopriv.hpp"

using namespace ink;
namespace ap = ink::aponp;

namespace {

constexpr size_t GUARD_F32 = 32u;
constexpr size_t GUARD_F16 = 64u;
constexpr uint32_t POISON_A_32 = 0x41234567u;
constexpr uint32_t POISON_B_32 = 0x41765432u;
constexpr uint16_t POISON_A_16 = 0x4234u; // finite positive FP16
constexpr uint16_t POISON_B_16 = 0x4567u; // distinct finite positive FP16

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }
float ffrom(uint32_t u) noexcept { return std::bit_cast<float>(u); }

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) noexcept {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

void check_not_poisoned(const bool *skip_free) {
    if (skip_free && *skip_free) {
        throw std::runtime_error("aborted after prior queue drain failure");
    }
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

void fill_dev_f32(sycl::queue &q, float *dst, size_t n, uint32_t bits, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dst), bits, n), skip_free);
}

void fill_dev_u16(sycl::queue &q, uint16_t *dst, size_t n, uint16_t bits, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.fill<uint16_t>(dst, bits, n), skip_free);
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
            std::printf("[resource] %-42s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-42s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[resource] %-42s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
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
};

void test_plan_validation(int &checks, int &failures) {
    auto ok = [&](bool cond, const char *what) {
        ++checks;
        if (!cond) { ++failures; std::fprintf(stderr, "PLAN_FAIL: %s\n", what); }
    };
    auto must_throw = [&](auto &&fn, const char *what, const char *expect_sub) {
        ++checks;
        if (!expect_sub || !*expect_sub) {
            ++failures;
            std::fprintf(stderr, "PLAN_FAIL (empty expect_sub): %s\n", what);
            return;
        }
        try {
            fn();
            ++failures;
            std::fprintf(stderr, "PLAN_FAIL (expected invalid_argument): %s\n", what);
        } catch (const std::invalid_argument &e) {
            if (std::strstr(e.what(), expect_sub) == nullptr) {
                ++failures;
                std::fprintf(stderr, "PLAN_FAIL (msg '%s' missing '%s'): %s\n", e.what(), expect_sub, what);
            }
        } catch (const std::exception &e) {
            ++failures;
            std::fprintf(stderr, "PLAN_FAIL (wrong exc '%s'): %s\n", e.what(), what);
        }
    };

    constexpr int M = 4, NH = 6, NKVH = 2, EXT = 256, VLD = 16;
    const size_t kd = static_cast<size_t>(NKVH) * ap::WG;
    std::vector<float> tau(M, 1.0f), Q(M * NH * ap::WG), q_clip(NH * ap::WG);
    std::vector<float> Kr(M * kd), Vr(M * kd), dynK(M * NKVH * 4), dynV(M * NKVH * 4);
    std::vector<float> k_conv(kd * 4), v_conv(kd * 4);
    std::vector<float> st_in(2 * kd * 3), st_out(2 * kd * 3), st_tok((M - 1) * (2 * kd * 3 + 16));
    std::vector<float> Kx(M * kd), Vx(M * kd);
    std::vector<uint16_t> Kc(VLD * kd), Vc(kd * VLD);
    std::vector<float> R(M * NH * ap::LN), Rc(M * NH * ap::LN);
    std::vector<float> rel_clip(NH * ap::LN), rel_bias(M * NH * EXT), tab(M * NH * EXT);
    std::vector<ap::SeqRowT> mr_dummy(M);

    auto base = [&]() {
        ap::Spec s{};
        s.mode = ap::Mode::Dc; s.D = 8; s.TR = 8; s.S = 2; s.bias_first = true;
        s.ntok = M; s.pos0 = 2; s.nh = NH; s.nkvh = NKVH; s.hd = 128; s.nr = 16; s.ext = EXT;
        s.q0 = 0; s.tab_live = 128; s.vld = VLD; s.km = 0x7fffffff; s.full = true;
        s.qk_clip = 5.0f; s.eps = 1e-6f; s.kv_scale = 1.0f / 3.0f; s.rel_clip_thr = 3.0f;
        s.tau = tau.data(); s.tau_cap = tau.size();
        s.Q = Q.data(); s.q_cap = Q.size();
        s.q_clip = q_clip.data(); s.q_clip_cap = q_clip.size();
        s.Kr = Kr.data(); s.kr_cap = Kr.size();
        s.Vr = Vr.data(); s.vr_cap = Vr.size();
        s.dynK = dynK.data(); s.dynk_cap = dynK.size();
        s.dynV = dynV.data(); s.dynv_cap = dynV.size();
        s.k_conv = k_conv.data(); s.k_conv_cap = k_conv.size();
        s.v_conv = v_conv.data(); s.v_conv_cap = v_conv.size();
        s.st_in = st_in.data(); s.st_in_cap = st_in.size();
        s.st_out = st_out.data(); s.st_out_cap = st_out.size();
        s.st_tok = st_tok.data(); s.st_tok_cap = st_tok.size(); s.sst = 2 * kd * 3 + 16;
        s.Kx = Kx.data(); s.kx_cap = Kx.size();
        s.Vx = Vx.data(); s.vx_cap = Vx.size();
        s.Kc = Kc.data(); s.kc_cap = Kc.size();
        s.Vc = Vc.data(); s.vc_cap = Vc.size();
        s.R = R.data(); s.r_cap = R.size();
        s.Rc = Rc.data(); s.rc_cap = Rc.size();
        s.rel_clip = rel_clip.data(); s.rel_clip_cap = rel_clip.size();
        s.rel_bias = rel_bias.data(); s.rel_bias_cap = rel_bias.size();
        s.tab = tab.data(); s.tab_cap = tab.size();
        return s;
    };

    ok(ap::Plan::make(base()).ngroups() > 0, "valid Dc plan");
    { auto s = base(); s.mode = ap::Mode::Rt; ok(ap::Plan::make(s).ngroups() > 0, "valid Rt plan"); }
    { auto s = base(); s.mode = ap::Mode::Rt; s.tab = nullptr; s.tab_cap = 0; s.rel_bias = nullptr; s.rel_bias_cap = 0;
      ok(ap::Plan::make(s).nch() == 1, "valid Rt Rc-only plan"); }
    { auto s = base(); s.ntok = 1; s.st_out = st_in.data(); s.st_out_cap = st_in.size(); s.st_tok = nullptr; s.st_tok_cap = 0;
      ok(ap::Plan::make(s).spec().st_out == st_in.data(), "valid ntok==1 exact st_out==st_in"); }

    // Negative cases (every call asserts exact expected error substring!)
    { auto s = base(); s.q0 = 1; must_throw([&] { (void)ap::Plan::make(s); }, "q0 != 0", "q0 != 0"); }
    { auto s = base(); s.mr = mr_dummy.data(); s.mr_cap = mr_dummy.size();
      must_throw([&] { (void)ap::Plan::make(s); }, "mr != nullptr", "mr != nullptr"); }
    { auto s = base(); s.nkvh = 65; must_throw([&] { (void)ap::Plan::make(s); }, "nkvh > 64", "MAX_NKVH"); }
    { auto s = base(); s.hd = 64; must_throw([&] { (void)ap::Plan::make(s); }, "hd != 128", "head dim must be 128"); }
    { auto s = base(); s.nr = 8; must_throw([&] { (void)ap::Plan::make(s); }, "nr != 16", "relative dim must be 16"); }
    { auto s = base(); s.ext = 192; must_throw([&] { (void)ap::Plan::make(s); }, "ext % 128 != 0", "multiple of 128"); }
    { auto s = base(); s.ntok = 0; must_throw([&] { (void)ap::Plan::make(s); }, "ntok == 0", "empty step"); }
    { auto s = base(); s.D = 0; must_throw([&] { (void)ap::Plan::make(s); }, "Dc D == 0", "D >= 1"); }
    { auto s = base(); s.mode = ap::Mode::Rt; s.TR = 4; must_throw([&] { (void)ap::Plan::make(s); }, "Rt TR != 8", "TR == 8"); }
    { auto s = base(); s.mode = ap::Mode::Rt; s.S = 0; must_throw([&] { (void)ap::Plan::make(s); }, "Rt S == 0", "S >= 1"); }
    { auto s = base(); s.r_head_off = 2; s.r_head_stride = 0; must_throw([&] { (void)ap::Plan::make(s); }, "r_head_off without stride", "invalid r_head_off"); }
    { auto s = base(); s.r_head_off = 2; s.r_head_stride = 6; must_throw([&] { (void)ap::Plan::make(s); }, "r_head_off + nh > stride", "exceeds r_head_stride"); }
    { auto s = base(); s.eps = -1e-6f; must_throw([&] { (void)ap::Plan::make(s); }, "neg eps", "eps must be finite"); }
    { auto s = base(); s.qk_clip = std::numeric_limits<float>::quiet_NaN(); must_throw([&] { (void)ap::Plan::make(s); }, "NaN qk_clip", "qk_clip must be finite"); }
    { auto s = base(); s.km = 1; must_throw([&] { (void)ap::Plan::make(s); }, "km ring too small for ntok=4", "slot collision"); }
    { auto s = base(); s.km = 5; must_throw([&] { (void)ap::Plan::make(s); }, "non-pow2 km mask for ntok>1", "slot collision"); }
    { auto s = base(); s.vld = 4; must_throw([&] { (void)ap::Plan::make(s); }, "vld <= max_slot", "vld <= max cache slot"); }
    { auto s = base(); s.pos0 = -1; must_throw([&] { (void)ap::Plan::make(s); }, "neg pos0", "pos0 + ntok - 1"); }
    { auto s = base(); s.Q = nullptr; must_throw([&] { (void)ap::Plan::make(s); }, "Q null", "pointer is null"); }
    { auto s = base(); s.dynK = nullptr; must_throw([&] { (void)ap::Plan::make(s); }, "full dynK null", "requires dynK and dynV"); }
    { auto s = base(); s.tau = nullptr; must_throw([&] { (void)ap::Plan::make(s); }, "full tau null", "requires tau"); }
    { auto s = base(); s.rel_bias = nullptr; must_throw([&] { (void)ap::Plan::make(s); }, "tab without rel_bias", "requires rel_bias"); }
    { auto s = base(); s.sst = 2 * kd * 3 - 1; must_throw([&] { (void)ap::Plan::make(s); }, "sst too small", "sst smaller"); }
    { auto s = base(); s.q_cap -= 1; must_throw([&] { (void)ap::Plan::make(s); }, "q_cap short", "smaller than required"); }
    { auto s = base(); s.tab_cap -= 1; must_throw([&] { (void)ap::Plan::make(s); }, "tab_cap short", "smaller than required"); }
    { auto s = base(); s.Q = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(Q.data()) + 2u);
      must_throw([&] { (void)ap::Plan::make(s); }, "Q misaligned", "misaligned"); }
    { auto s = base(); s.q_cap = std::numeric_limits<size_t>::max() / sizeof(float) + 1u;
      must_throw([&] { (void)ap::Plan::make(s); }, "q_cap byte overflow", "byte overflow"); }
    { auto s = base(); s.Q = reinterpret_cast<float *>(static_cast<uintptr_t>(0) - 4096u); s.q_cap = 4096u; // >= 3072 elems, 16384 B > 4096 B
      must_throw([&] { (void)ap::Plan::make(s); }, "Q address wrap", "wraps 64-bit"); }
    // Aliasing / overlap checks (all with sufficient capacity so they reach overlap check!)
    { auto s = base(); s.st_out = st_in.data(); s.st_out_cap = st_in.size();
      must_throw([&] { (void)ap::Plan::make(s); }, "ntok>1 st_out == st_in", "overlaps input"); }
    { auto s = base(); s.Rc = R.data(); s.rc_cap = R.size();
      must_throw([&] { (void)ap::Plan::make(s); }, "Rc overlaps R", "overlaps input"); }
    { auto s = base(); s.Kx = const_cast<float *>(Kr.data()); s.kx_cap = Kr.size();
      must_throw([&] { (void)ap::Plan::make(s); }, "Kx overlaps Kr", "overlaps input"); }
    { auto s = base(); s.tab = const_cast<float *>(rel_bias.data()); s.tab_cap = rel_bias.size(); // 6144 >= 6144
      must_throw([&] { (void)ap::Plan::make(s); }, "tab overlaps rel_bias", "overlaps input"); }
}

enum class DataKind { Normal, SignedZero, Subnormal, F16Boundary };

struct CaseCfg {
    const char *name;
    ap::Mode mode;
    int D;
    int S;
    bool bias_first;
    int M;
    int nh;
    int nkvh;
    int ext;
    int tab_live;
    int pos0;
    int km;
    int vld;
    int r_head_off;
    int r_head_stride;
    bool full;
    bool has_tab;
    bool has_st_tok;
    bool has_kvx;
    DataKind kind;
    uint64_t seed;
};

bool check_f32_buf(const char *cname, const char *tag,
                   const std::vector<float> &hr, const std::vector<float> &hc, const std::vector<float> &hcpu,
                   size_t elems) {
    for (size_t g = 0; g < GUARD_F32; ++g) {
        const size_t tail = GUARD_F32 + elems + g;
        if (fbits(hr[g]) != POISON_A_32 || fbits(hr[tail]) != POISON_A_32 ||
            fbits(hc[g]) != POISON_B_32 || fbits(hc[tail]) != POISON_B_32) {
            std::fprintf(stderr, "GUARD_FAIL %s %s g=%zu\n", cname, tag, g);
            return false;
        }
    }
    for (size_t i = 0; i < elems; ++i) {
        const uint32_t br = fbits(hr[GUARD_F32 + i]);
        const uint32_t bc = fbits(hc[GUARD_F32 + i]);
        const uint32_t bp = fbits(hcpu[i]);
        if (br != bc || bc != bp) {
            std::fprintf(stderr, "DIFF_F32 %s %s idx=%zu ref=0x%08x cand=0x%08x cpu=0x%08x (%.7g / %.7g / %.7g)\n",
                         cname, tag, i, br, bc, bp, hr[GUARD_F32 + i], hc[GUARD_F32 + i], hcpu[i]);
            return false;
        }
    }
    return true;
}

bool check_u16_buf(const char *cname, const char *tag,
                   const std::vector<uint16_t> &hr, const std::vector<uint16_t> &hc, const std::vector<uint16_t> &hcpu,
                   size_t elems, const std::vector<uint8_t> &active_mask) {
    for (size_t g = 0; g < GUARD_F16; ++g) {
        const size_t tail = GUARD_F16 + elems + g;
        if (hr[g] != POISON_A_16 || hr[tail] != POISON_A_16 ||
            hc[g] != POISON_B_16 || hc[tail] != POISON_B_16) {
            std::fprintf(stderr, "GUARD_F16_FAIL %s %s g=%zu\n", cname, tag, g);
            return false;
        }
    }
    for (size_t i = 0; i < elems; ++i) {
        const uint16_t vr = hr[GUARD_F16 + i];
        const uint16_t vc = hc[GUARD_F16 + i];
        if (active_mask[i]) {
            if (vr != vc || vc != hcpu[i]) {
                std::fprintf(stderr, "DIFF_F16 %s %s idx=%zu ref=0x%04x cand=0x%04x cpu=0x%04x\n",
                             cname, tag, i, vr, vc, hcpu[i]);
                return false;
            }
        } else {
            if (vr != POISON_A_16 || vc != POISON_B_16) {
                std::fprintf(stderr, "UNWRITTEN_F16_CLOBBER %s %s idx=%zu ref=0x%04x cand=0x%04x\n",
                             cname, tag, i, vr, vc);
                return false;
            }
        }
    }
    return true;
}

bool run_case(Device &d, bool *skip_free, const CaseCfg &c) {
    check_not_poisoned(skip_free);
    const int nq = c.M * c.nh;
    const int kd = c.nkvh * ap::WG;
    const int r_stride = (c.r_head_stride > 0) ? c.r_head_stride : c.nh;
    const size_t q_el = static_cast<size_t>(nq) * ap::WG;
    const size_t kv_el = static_cast<size_t>(c.M) * kd;
    const size_t st_el = 2u * static_cast<size_t>(kd) * 3u;
    const size_t sst = st_el + 24u; // deliberate non-tight stride for st_tok!
    const size_t st_tok_el = (c.has_st_tok && c.M > 1) ? (static_cast<size_t>(c.M - 1) * sst) : 0u;
    const size_t r_el = static_cast<size_t>(c.M) * static_cast<size_t>(r_stride) * ap::LN;
    const size_t rc_el = static_cast<size_t>(nq) * ap::LN;
    const size_t tab_el = c.has_tab ? (static_cast<size_t>(nq) * c.ext) : 0u;
    const size_t rbias_el = static_cast<size_t>(c.ext) * ap::LN;

    int max_slot = 0;
    for (int t = 0; t < c.M; ++t) max_slot = std::max(max_slot, (c.pos0 + t) & c.km);
    const size_t kc_slots = static_cast<size_t>(max_slot) + 4u;
    const size_t kc_el = kc_slots * kd;
    const size_t vc_el = (c.vld > 0) ? (static_cast<size_t>(kd) * static_cast<size_t>(c.vld)) : kc_el;

    apo::Geo geo{c.M, c.nh, c.nkvh, ap::WG, ap::LN, c.ext, c.tab_live, c.has_tab};
    const int nch = apo::nseg(geo);
    const int live_cols = c.has_tab ? (nch * ap::WG) : 0;

    // Host buffers declared BEFORE DevBufs & QueueDrainGuard!
    std::vector<float> htau(c.M), hQ_init(q_el), hq_clip(static_cast<size_t>(c.nh) * ap::WG);
    std::vector<float> hKr(kv_el), hVr(kv_el), hdynK(static_cast<size_t>(c.M) * c.nkvh * 4), hdynV(static_cast<size_t>(c.M) * c.nkvh * 4);
    std::vector<float> hk_conv(static_cast<size_t>(kd) * 4), hv_conv(static_cast<size_t>(kd) * 4);
    std::vector<float> hst_in(st_el), hR(r_el), hrel_clip(static_cast<size_t>(c.nh) * ap::LN), hrel_bias(rbias_el);

    Rng rng(c.seed);
    auto fill_vec = [&](std::vector<float> &v, float lo, float hi) {
        for (float &x : v) {
            if (c.kind == DataKind::SignedZero) {
                x = (rng.next_u32() & 1u) ? -0.0f : +0.0f;
            } else if (c.kind == DataKind::Subnormal) {
                const uint32_t sign = (rng.next_u32() & 1u) ? 0x80000000u : 0u;
                x = ffrom(sign | (1u + (rng.next_u32() % 255u)));
            } else {
                x = rng.next_f32(lo, hi);
            }
        }
    };
    fill_vec(hQ_init, -2.0f, 2.0f);
    fill_vec(hq_clip, 0.5f, 1.5f);
    fill_vec(hKr, -2.0f, 2.0f);
    fill_vec(hVr, -2.0f, 2.0f);
    fill_vec(hdynK, -0.5f, 0.5f);
    fill_vec(hdynV, -0.5f, 0.5f);
    fill_vec(hk_conv, -0.5f, 0.5f);
    fill_vec(hv_conv, -0.5f, 0.5f);
    fill_vec(hst_in, -1.5f, 1.5f);
    fill_vec(hR, -2.0f, 2.0f);
    fill_vec(hrel_clip, 0.5f, 1.5f);
    fill_vec(hrel_bias, -0.8f, 0.8f);
    for (int t = 0; t < c.M; ++t) htau[t] = (c.kind == DataKind::SignedZero || c.kind == DataKind::F16Boundary) ? 1.0f : (0.7f + 0.1f * static_cast<float>(t));

    float qk_clip = 4.5f;
    const float rel_clip_thr = 2.5f;
    const float eps = 1e-6f;
    float kv_scale = fz::conv_scale(c.full);

    if (c.kind == DataKind::F16Boundary) {
        // Directed FP16 rounding-boundary stimulus: zero conv weights, kv_scale=1.0f, qk_clip=1e6f =>
        // K passes through Kr[t, c] verbatim into sycl::half(x) / f32_to_f16_rne(x)!
        std::fill(hq_clip.begin(), hq_clip.end(), 1.0f);
        std::fill(hk_conv.begin(), hk_conv.end(), 0.0f);
        std::fill(hv_conv.begin(), hv_conv.end(), 0.0f);
        std::fill(hdynK.begin(), hdynK.end(), 0.0f);
        std::fill(hdynV.begin(), hdynV.end(), 0.0f);
        std::fill(hst_in.begin(), hst_in.end(), 0.0f);
        std::fill(hrel_clip.begin(), hrel_clip.end(), 1.0f);
        qk_clip = 1e6f;
        kv_scale = 1.0f;
        const float u24 = std::ldexp(1.0f, -24); // smallest FP16 subnormal (0x0001)
        const float u25 = std::ldexp(1.0f, -25); // exact underflow tie -> 0x0000
        const float u11 = std::ldexp(1.0f, -11); // half-ULP at 1.0h
        const float u10 = std::ldexp(1.0f, -10); // half-ULP at 2.0h
        const std::array<float, 32> probes = {
            +0.0f, -0.0f,
            u25, -u25,                                      // underflow RN-even tie -> +-0.0h
            std::nextafter(u25, 1.0f), -std::nextafter(u25, 1.0f), // just above tie -> 0x0001 / 0x8001
            1.0f * u24, -1.0f * u24,                        // nonzero subnormal 0x0001 / 0x8001
            1.5f * u24, -1.5f * u24,                        // subnormal RN-even tie odd->up (0x0002)
            2.5f * u24, -2.5f * u24,                        // subnormal RN-even tie even->down (0x0002)
            3.5f * u24, -3.5f * u24,                        // subnormal RN-even tie odd->up (0x0004)
            1023.0f * u24, -1023.0f * u24,                  // max FP16 subnormal (0x03FF)
            1023.5f * u24, -1023.5f * u24,                  // subnormal->normal RN-even tie odd->up (0x0400)
            1024.0f * u24, -1024.0f * u24,                  // smallest FP16 normal 2^-14 (0x0400)
            1.0f + u11, -(1.0f + u11),                      // normal RN-even tie even->down (0x3C00)
            1.0f + 3.0f * u11, -(1.0f + 3.0f * u11),        // normal RN-even tie odd->up (0x3C02)
            std::nextafter(1.0f + u11, 2.0f), -std::nextafter(1.0f + u11, 2.0f), // just above tie (0x3C01)
            2.0f + u10, 2.0f + 3.0f * u10,                  // normal ties at 2.0h (even->0x4000, odd->0x4002)
            65504.0f, -65504.0f,                            // max finite FP16 (0x7BFF / 0xFBFF)
            65520.0f, -65520.0f,                            // overflow RN-even tie -> +-Inf (0x7C00 / 0xFC00)
        };
        for (size_t i = 0; i < hKr.size(); ++i) hKr[i] = probes[i % probes.size()];
        for (size_t i = 0; i < hVr.size(); ++i) hVr[i] = probes[(i + 5u) % probes.size()];
    }

    // Independent CPU host_ref::eval
    std::vector<float> hQ_cpu = hQ_init;
    std::vector<float> hst_out_cpu(st_el, ffrom(POISON_B_32));
    std::vector<float> hst_tok_cpu(st_tok_el, ffrom(POISON_B_32));
    std::vector<float> hKx_cpu(c.has_kvx ? kv_el : 0u, ffrom(POISON_B_32));
    std::vector<float> hVx_cpu(c.has_kvx ? kv_el : 0u, ffrom(POISON_B_32));
    std::vector<uint16_t> hKc_cpu(kc_el, POISON_B_16);
    std::vector<uint16_t> hVc_cpu(vc_el, POISON_B_16);
    std::vector<float> hRc_cpu(rc_el, ffrom(POISON_B_32));
    std::vector<float> htab_cpu(tab_el, ffrom(POISON_B_32));
    {
        ap::Spec hs{};
        hs.mode = c.mode; hs.D = c.D; hs.TR = 8; hs.S = c.S; hs.bias_first = c.bias_first;
        hs.ntok = c.M; hs.pos0 = c.pos0; hs.nh = c.nh; hs.nkvh = c.nkvh; hs.hd = ap::WG; hs.nr = ap::LN;
        hs.ext = c.ext; hs.q0 = 0; hs.tab_live = c.tab_live; hs.vld = c.vld; hs.km = c.km;
        hs.r_head_off = c.r_head_off; hs.r_head_stride = c.r_head_stride; hs.full = c.full;
        hs.qk_clip = qk_clip; hs.eps = eps; hs.kv_scale = kv_scale; hs.rel_clip_thr = rel_clip_thr;
        hs.tau = c.full ? htau.data() : nullptr; hs.tau_cap = c.full ? htau.size() : 0u;
        hs.Q = hQ_cpu.data(); hs.q_cap = hQ_cpu.size();
        hs.q_clip = hq_clip.data(); hs.q_clip_cap = hq_clip.size();
        hs.Kr = hKr.data(); hs.kr_cap = hKr.size();
        hs.Vr = hVr.data(); hs.vr_cap = hVr.size();
        hs.dynK = c.full ? hdynK.data() : nullptr; hs.dynk_cap = c.full ? hdynK.size() : 0u;
        hs.dynV = c.full ? hdynV.data() : nullptr; hs.dynv_cap = c.full ? hdynV.size() : 0u;
        hs.k_conv = hk_conv.data(); hs.k_conv_cap = hk_conv.size();
        hs.v_conv = hv_conv.data(); hs.v_conv_cap = hv_conv.size();
        hs.st_in = hst_in.data(); hs.st_in_cap = hst_in.size();
        hs.st_out = hst_out_cpu.data(); hs.st_out_cap = hst_out_cpu.size();
        hs.st_tok = st_tok_el ? hst_tok_cpu.data() : nullptr; hs.st_tok_cap = st_tok_el; hs.sst = st_tok_el ? sst : 0u;
        hs.Kx = c.has_kvx ? hKx_cpu.data() : nullptr; hs.kx_cap = c.has_kvx ? kv_el : 0u;
        hs.Vx = c.has_kvx ? hVx_cpu.data() : nullptr; hs.vx_cap = c.has_kvx ? kv_el : 0u;
        hs.Kc = hKc_cpu.data(); hs.kc_cap = hKc_cpu.size();
        hs.Vc = hVc_cpu.data(); hs.vc_cap = hVc_cpu.size();
        hs.R = hR.data(); hs.r_cap = hR.size();
        hs.Rc = hRc_cpu.data(); hs.rc_cap = hRc_cpu.size();
        hs.rel_clip = hrel_clip.data(); hs.rel_clip_cap = hrel_clip.size();
        hs.rel_bias = c.has_tab ? hrel_bias.data() : nullptr; hs.rel_bias_cap = c.has_tab ? hrel_bias.size() : 0u;
        hs.tab = c.has_tab ? htab_cpu.data() : nullptr; hs.tab_cap = tab_el;
        const ap::Plan hp = ap::Plan::make(hs);
        ap::host_ref::eval(hp);
    }

    // Host download buffers (declared BEFORE DevBufs & QueueDrainGuard!)
    std::vector<float> hQ_r(GUARD_F32 * 2 + q_el), hQ_c(GUARD_F32 * 2 + q_el);
    std::vector<float> hst_r(GUARD_F32 * 2 + st_el), hst_c(GUARD_F32 * 2 + st_el);
    std::vector<float> hsttok_r(st_tok_el ? GUARD_F32 * 2 + st_tok_el : 0u), hsttok_c(st_tok_el ? GUARD_F32 * 2 + st_tok_el : 0u);
    std::vector<float> hKx_r(c.has_kvx ? GUARD_F32 * 2 + kv_el : 0u), hKx_c(c.has_kvx ? GUARD_F32 * 2 + kv_el : 0u);
    std::vector<float> hVx_r(c.has_kvx ? GUARD_F32 * 2 + kv_el : 0u), hVx_c(c.has_kvx ? GUARD_F32 * 2 + kv_el : 0u);
    std::vector<uint16_t> hKc_r(GUARD_F16 * 2 + kc_el), hKc_c(GUARD_F16 * 2 + kc_el);
    std::vector<uint16_t> hVc_r(GUARD_F16 * 2 + vc_el), hVc_c(GUARD_F16 * 2 + vc_el);
    std::vector<float> hRc_r(GUARD_F32 * 2 + rc_el), hRc_c(GUARD_F32 * 2 + rc_el);
    std::vector<float> htab_r(c.has_tab ? GUARD_F32 * 2 + tab_el : 0u), htab_c(c.has_tab ? GUARD_F32 * 2 + tab_el : 0u);

    // Device buffers
    DevBuf<float> dtau(d.q, htau.size(), skip_free);
    DevBuf<float> dq_clip(d.q, hq_clip.size(), skip_free);
    DevBuf<float> dKr(d.q, hKr.size(), skip_free), dVr(d.q, hVr.size(), skip_free);
    DevBuf<float> ddynK(d.q, hdynK.size(), skip_free), ddynV(d.q, hdynV.size(), skip_free);
    DevBuf<float> dk_conv(d.q, hk_conv.size(), skip_free), dv_conv(d.q, hv_conv.size(), skip_free);
    DevBuf<float> dst_in(d.q, hst_in.size(), skip_free);
    DevBuf<float> dR(d.q, hR.size(), skip_free), drel_clip(d.q, hrel_clip.size(), skip_free);
    DevBuf<float> drel_bias(d.q, hrel_bias.size(), skip_free);

    DevBuf<float> dQ_r(d.q, hQ_r.size(), skip_free), dQ_c(d.q, hQ_c.size(), skip_free);
    DevBuf<float> dst_r(d.q, hst_r.size(), skip_free), dst_c(d.q, hst_c.size(), skip_free);
    DevBuf<float> dsttok_r(d.q, std::max<size_t>(1u, hsttok_r.size()), skip_free);
    DevBuf<float> dsttok_c(d.q, std::max<size_t>(1u, hsttok_c.size()), skip_free);
    DevBuf<float> dKx_r(d.q, std::max<size_t>(1u, hKx_r.size()), skip_free);
    DevBuf<float> dKx_c(d.q, std::max<size_t>(1u, hKx_c.size()), skip_free);
    DevBuf<float> dVx_r(d.q, std::max<size_t>(1u, hVx_r.size()), skip_free);
    DevBuf<float> dVx_c(d.q, std::max<size_t>(1u, hVx_c.size()), skip_free);
    DevBuf<uint16_t> dKc_r(d.q, hKc_r.size(), skip_free), dKc_c(d.q, hKc_c.size(), skip_free);
    DevBuf<uint16_t> dVc_r(d.q, hVc_r.size(), skip_free), dVc_c(d.q, hVc_c.size(), skip_free);
    DevBuf<float> dRc_r(d.q, hRc_r.size(), skip_free), dRc_c(d.q, hRc_c.size(), skip_free);
    DevBuf<float> dtab_r(d.q, std::max<size_t>(1u, htab_r.size()), skip_free);
    DevBuf<float> dtab_c(d.q, std::max<size_t>(1u, htab_c.size()), skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    // Upload inputs & poison outputs
    upload_sync(d.q, dtau.data(), htau.data(), htau.size(), skip_free);
    upload_sync(d.q, dq_clip.data(), hq_clip.data(), hq_clip.size(), skip_free);
    upload_sync(d.q, dKr.data(), hKr.data(), hKr.size(), skip_free);
    upload_sync(d.q, dVr.data(), hVr.data(), hVr.size(), skip_free);
    upload_sync(d.q, ddynK.data(), hdynK.data(), hdynK.size(), skip_free);
    upload_sync(d.q, ddynV.data(), hdynV.data(), hdynV.size(), skip_free);
    upload_sync(d.q, dk_conv.data(), hk_conv.data(), hk_conv.size(), skip_free);
    upload_sync(d.q, dv_conv.data(), hv_conv.data(), hv_conv.size(), skip_free);
    upload_sync(d.q, dst_in.data(), hst_in.data(), hst_in.size(), skip_free);
    upload_sync(d.q, dR.data(), hR.data(), hR.size(), skip_free);
    upload_sync(d.q, drel_clip.data(), hrel_clip.data(), hrel_clip.size(), skip_free);
    upload_sync(d.q, drel_bias.data(), hrel_bias.data(), hrel_bias.size(), skip_free);

    fill_dev_f32(d.q, dQ_r.data(), hQ_r.size(), POISON_A_32, skip_free);
    fill_dev_f32(d.q, dQ_c.data(), hQ_c.size(), POISON_B_32, skip_free);
    upload_sync(d.q, dQ_r.data() + GUARD_F32, hQ_init.data(), q_el, skip_free);
    upload_sync(d.q, dQ_c.data() + GUARD_F32, hQ_init.data(), q_el, skip_free);

    fill_dev_f32(d.q, dst_r.data(), hst_r.size(), POISON_A_32, skip_free);
    fill_dev_f32(d.q, dst_c.data(), hst_c.size(), POISON_B_32, skip_free);
    if (st_tok_el) {
        fill_dev_f32(d.q, dsttok_r.data(), hsttok_r.size(), POISON_A_32, skip_free);
        fill_dev_f32(d.q, dsttok_c.data(), hsttok_c.size(), POISON_B_32, skip_free);
    }
    if (c.has_kvx) {
        fill_dev_f32(d.q, dKx_r.data(), hKx_r.size(), POISON_A_32, skip_free);
        fill_dev_f32(d.q, dKx_c.data(), hKx_c.size(), POISON_B_32, skip_free);
        fill_dev_f32(d.q, dVx_r.data(), hVx_r.size(), POISON_A_32, skip_free);
        fill_dev_f32(d.q, dVx_c.data(), hVx_c.size(), POISON_B_32, skip_free);
    }
    fill_dev_u16(d.q, dKc_r.data(), hKc_r.size(), POISON_A_16, skip_free);
    fill_dev_u16(d.q, dKc_c.data(), hKc_c.size(), POISON_B_16, skip_free);
    fill_dev_u16(d.q, dVc_r.data(), hVc_r.size(), POISON_A_16, skip_free);
    fill_dev_u16(d.q, dVc_c.data(), hVc_c.size(), POISON_B_16, skip_free);
    fill_dev_f32(d.q, dRc_r.data(), hRc_r.size(), POISON_A_32, skip_free);
    fill_dev_f32(d.q, dRc_c.data(), hRc_c.size(), POISON_B_32, skip_free);
    if (c.has_tab) {
        fill_dev_f32(d.q, dtab_r.data(), htab_r.size(), POISON_A_32, skip_free);
        fill_dev_f32(d.q, dtab_c.data(), htab_c.size(), POISON_B_32, skip_free);
    }

    // Incumbent launch (apo::attn_prep_dc / apo::attn_prep_tiles<8, false>)
    fz::PrepArgs pa{};
    pa.ntok = c.M; pa.pos0 = c.pos0; pa.nh = c.nh; pa.nkvh = c.nkvh; pa.hd = ap::WG; pa.nr = ap::LN;
    pa.ext = c.ext; pa.q0 = 0; pa.full = c.full; pa.tau = c.full ? dtau.data() : nullptr;
    pa.Q = dQ_r.data() + GUARD_F32; pa.q_clip = dq_clip.data(); pa.qk_clip = qk_clip;
    pa.Kr = dKr.data(); pa.Vr = dVr.data();
    pa.dynK = c.full ? ddynK.data() : nullptr; pa.dynV = c.full ? ddynV.data() : nullptr;
    pa.k_conv = dk_conv.data(); pa.v_conv = dv_conv.data();
    pa.st_in = dst_in.data(); pa.st_out = dst_r.data() + GUARD_F32;
    pa.st_tok = st_tok_el ? (dsttok_r.data() + GUARD_F32) : nullptr; pa.sst = st_tok_el ? sst : 0u;
    pa.Kx = c.has_kvx ? (dKx_r.data() + GUARD_F32) : nullptr;
    pa.Vx = c.has_kvx ? (dVx_r.data() + GUARD_F32) : nullptr;
    pa.Kc = reinterpret_cast<sycl::half *>(dKc_r.data() + GUARD_F16);
    pa.Vc = reinterpret_cast<sycl::half *>(dVc_r.data() + GUARD_F16);
    pa.vld = c.vld; pa.km = c.km; pa.eps = eps; pa.kv_scale = kv_scale;
    pa.R = dR.data(); pa.Rc = dRc_r.data() + GUARD_F32;
    pa.rel_clip = drel_clip.data(); pa.rel_clip_thr = rel_clip_thr;
    pa.rel_bias = c.has_tab ? drel_bias.data() : nullptr;
    pa.tab = c.has_tab ? (dtab_r.data() + GUARD_F32) : nullptr;
    pa.tab_live = c.tab_live;
    pa.r_head_off = c.r_head_off; pa.r_head_stride = c.r_head_stride;

    if (c.mode == ap::Mode::Dc) {
        wait_event_checked(apo::attn_prep_dc(d.q, pa, c.D), skip_free);
    } else {
        wait_event_checked(apo::attn_prep_tiles<8, false>(d.q, pa, c.S, c.bias_first), skip_free);
    }

    // Candidate launch (aponp::launch)
    ap::Spec ds{};
    ds.mode = c.mode; ds.D = c.D; ds.TR = 8; ds.S = c.S; ds.bias_first = c.bias_first;
    ds.ntok = c.M; ds.pos0 = c.pos0; ds.nh = c.nh; ds.nkvh = c.nkvh; ds.hd = ap::WG; ds.nr = ap::LN;
    ds.ext = c.ext; ds.q0 = 0; ds.tab_live = c.tab_live; ds.vld = c.vld; ds.km = c.km;
    ds.r_head_off = c.r_head_off; ds.r_head_stride = c.r_head_stride; ds.full = c.full;
    ds.qk_clip = qk_clip; ds.eps = eps; ds.kv_scale = kv_scale; ds.rel_clip_thr = rel_clip_thr;
    ds.tau = c.full ? dtau.data() : nullptr; ds.tau_cap = c.full ? htau.size() : 0u;
    ds.Q = dQ_c.data() + GUARD_F32; ds.q_cap = q_el;
    ds.q_clip = dq_clip.data(); ds.q_clip_cap = hq_clip.size();
    ds.Kr = dKr.data(); ds.kr_cap = hKr.size();
    ds.Vr = dVr.data(); ds.vr_cap = hVr.size();
    ds.dynK = c.full ? ddynK.data() : nullptr; ds.dynk_cap = c.full ? hdynK.size() : 0u;
    ds.dynV = c.full ? ddynV.data() : nullptr; ds.dynv_cap = c.full ? hdynV.size() : 0u;
    ds.k_conv = dk_conv.data(); ds.k_conv_cap = hk_conv.size();
    ds.v_conv = dv_conv.data(); ds.v_conv_cap = hv_conv.size();
    ds.st_in = dst_in.data(); ds.st_in_cap = hst_in.size();
    ds.st_out = dst_c.data() + GUARD_F32; ds.st_out_cap = st_el;
    ds.st_tok = st_tok_el ? (dsttok_c.data() + GUARD_F32) : nullptr; ds.st_tok_cap = st_tok_el; ds.sst = st_tok_el ? sst : 0u;
    ds.Kx = c.has_kvx ? (dKx_c.data() + GUARD_F32) : nullptr; ds.kx_cap = c.has_kvx ? kv_el : 0u;
    ds.Vx = c.has_kvx ? (dVx_c.data() + GUARD_F32) : nullptr; ds.vx_cap = c.has_kvx ? kv_el : 0u;
    ds.Kc = dKc_c.data() + GUARD_F16; ds.kc_cap = kc_el;
    ds.Vc = dVc_c.data() + GUARD_F16; ds.vc_cap = vc_el;
    ds.R = dR.data(); ds.r_cap = hR.size();
    ds.Rc = dRc_c.data() + GUARD_F32; ds.rc_cap = rc_el;
    ds.rel_clip = drel_clip.data(); ds.rel_clip_cap = hrel_clip.size();
    ds.rel_bias = c.has_tab ? drel_bias.data() : nullptr; ds.rel_bias_cap = c.has_tab ? hrel_bias.size() : 0u;
    ds.tab = c.has_tab ? (dtab_c.data() + GUARD_F32) : nullptr; ds.tab_cap = tab_el;
    const ap::Plan dp = ap::Plan::make(ds);
    wait_event_checked(ap::launch(d.q, dp), skip_free);

    // Download outputs
    download_sync(d.q, hQ_r.data(), dQ_r.data(), hQ_r.size(), skip_free);
    download_sync(d.q, hQ_c.data(), dQ_c.data(), hQ_c.size(), skip_free);
    download_sync(d.q, hst_r.data(), dst_r.data(), hst_r.size(), skip_free);
    download_sync(d.q, hst_c.data(), dst_c.data(), hst_c.size(), skip_free);
    if (st_tok_el) {
        download_sync(d.q, hsttok_r.data(), dsttok_r.data(), hsttok_r.size(), skip_free);
        download_sync(d.q, hsttok_c.data(), dsttok_c.data(), hsttok_c.size(), skip_free);
    }
    if (c.has_kvx) {
        download_sync(d.q, hKx_r.data(), dKx_r.data(), hKx_r.size(), skip_free);
        download_sync(d.q, hKx_c.data(), dKx_c.data(), hKx_c.size(), skip_free);
        download_sync(d.q, hVx_r.data(), dVx_r.data(), hVx_r.size(), skip_free);
        download_sync(d.q, hVx_c.data(), dVx_c.data(), hVx_c.size(), skip_free);
    }
    download_sync(d.q, hKc_r.data(), dKc_r.data(), hKc_r.size(), skip_free);
    download_sync(d.q, hKc_c.data(), dKc_c.data(), hKc_c.size(), skip_free);
    download_sync(d.q, hVc_r.data(), dVc_r.data(), hVc_r.size(), skip_free);
    download_sync(d.q, hVc_c.data(), dVc_c.data(), hVc_c.size(), skip_free);
    download_sync(d.q, hRc_r.data(), dRc_r.data(), hRc_r.size(), skip_free);
    download_sync(d.q, hRc_c.data(), dRc_c.data(), hRc_c.size(), skip_free);
    if (c.has_tab) {
        download_sync(d.q, htab_r.data(), dtab_r.data(), htab_r.size(), skip_free);
        download_sync(d.q, htab_c.data(), dtab_c.data(), htab_c.size(), skip_free);
    }

    // Verify every single output word + guards + untouched padding/tail!
    if (!check_f32_buf(c.name, "Q", hQ_r, hQ_c, hQ_cpu, q_el)) return false;
    if (!check_f32_buf(c.name, "st_out", hst_r, hst_c, hst_out_cpu, st_el)) return false;
    if (!check_f32_buf(c.name, "Rc", hRc_r, hRc_c, hRc_cpu, rc_el)) return false;
    if (c.has_kvx) {
        if (!check_f32_buf(c.name, "Kx", hKx_r, hKx_c, hKx_cpu, kv_el)) return false;
        if (!check_f32_buf(c.name, "Vx", hVx_r, hVx_c, hVx_cpu, kv_el)) return false;
    }

    // st_tok: active [0..st_el) per token 0..M-2, untouched [st_el..sst) padding + guards
    if (st_tok_el) {
        for (size_t g = 0; g < GUARD_F32; ++g) {
            const size_t tail = GUARD_F32 + st_tok_el + g;
            if (fbits(hsttok_r[g]) != POISON_A_32 || fbits(hsttok_r[tail]) != POISON_A_32 ||
                fbits(hsttok_c[g]) != POISON_B_32 || fbits(hsttok_c[tail]) != POISON_B_32) {
                std::fprintf(stderr, "GUARD_FAIL %s st_tok g=%zu\n", c.name, g);
                return false;
            }
        }
        for (int t = 0; t < c.M - 1; ++t) {
            for (size_t i = 0; i < sst; ++i) {
                const size_t idx = static_cast<size_t>(t) * sst + i;
                const uint32_t br = fbits(hsttok_r[GUARD_F32 + idx]);
                const uint32_t bc = fbits(hsttok_c[GUARD_F32 + idx]);
                if (i < st_el) {
                    if (br != bc || bc != fbits(hst_tok_cpu[idx])) {
                        std::fprintf(stderr, "DIFF_STTOK %s t=%d i=%zu ref=0x%08x cand=0x%08x cpu=0x%08x\n",
                                     c.name, t, i, br, bc, fbits(hst_tok_cpu[idx]));
                        return false;
                    }
                } else {
                    if (br != POISON_A_32 || bc != POISON_B_32) {
                        std::fprintf(stderr, "STTOK_PAD_CLOBBER %s t=%d i=%zu\n", c.name, t, i);
                        return false;
                    }
                }
            }
        }
    }

    // Kc & Vc active mask + untouched slots + guards
    std::vector<uint8_t> kc_mask(kc_el, 0u), vc_mask(vc_el, 0u);
    for (int t = 0; t < c.M; ++t) {
        const int slot = (c.pos0 + t) & c.km;
        for (int ch = 0; ch < kd; ++ch) {
            kc_mask[static_cast<size_t>(slot) * kd + ch] = 1u;
            if (c.vld > 0) vc_mask[static_cast<size_t>(ch) * c.vld + slot] = 1u;
            else vc_mask[static_cast<size_t>(slot) * kd + ch] = 1u;
        }
    }
    if (!check_u16_buf(c.name, "Kc", hKc_r, hKc_c, hKc_cpu, kc_el, kc_mask)) return false;
    if (!check_u16_buf(c.name, "Vc", hVc_r, hVc_c, hVc_cpu, vc_el, vc_mask)) return false;

    // tab: active [0..live_cols) per row, untouched [live_cols..ext) + guards
    if (c.has_tab) {
        for (size_t g = 0; g < GUARD_F32; ++g) {
            const size_t tail = GUARD_F32 + tab_el + g;
            if (fbits(htab_r[g]) != POISON_A_32 || fbits(htab_r[tail]) != POISON_A_32 ||
                fbits(htab_c[g]) != POISON_B_32 || fbits(htab_c[tail]) != POISON_B_32) {
                std::fprintf(stderr, "GUARD_FAIL %s tab g=%zu\n", c.name, g);
                return false;
            }
        }
        for (int row = 0; row < nq; ++row) {
            for (int col = 0; col < c.ext; ++col) {
                const size_t idx = static_cast<size_t>(row) * c.ext + col;
                const uint32_t br = fbits(htab_r[GUARD_F32 + idx]);
                const uint32_t bc = fbits(htab_c[GUARD_F32 + idx]);
                if (col < live_cols) {
                    if (br != bc || bc != fbits(htab_cpu[idx])) {
                        std::fprintf(stderr, "DIFF_TAB %s row=%d col=%d ref=0x%08x cand=0x%08x cpu=0x%08x\n",
                                     c.name, row, col, br, bc, fbits(htab_cpu[idx]));
                        return false;
                    }
                } else {
                    if (br != POISON_A_32 || bc != POISON_B_32) {
                        std::fprintf(stderr, "TAB_TAIL_CLOBBER %s row=%d col=%d ref=0x%08x cand=0x%08x\n",
                                     c.name, row, col, br, bc);
                        return false;
                    }
                }
            }
        }
    }

    uint64_t h = fnv1a_u64(hQ_c.data() + GUARD_F32, q_el * sizeof(float));
    h = fnv1a_u64(hRc_c.data() + GUARD_F32, rc_el * sizeof(float), h);
    h = fnv1a_u64(hKc_c.data() + GUARD_F16, kc_el * sizeof(uint16_t), h);
    h = fnv1a_u64(hVc_c.data() + GUARD_F16, vc_el * sizeof(uint16_t), h);
    if (c.has_tab) h = fnv1a_u64(htab_c.data() + GUARD_F32, tab_el * sizeof(float), h);
    std::printf("[PASS] %-34s %s M=%d HKV=%d NH=%2d full=%d tab=%d live=%4d  0-ULP GPU+CPU  hash=%016llx\n",
                c.name, c.mode == ap::Mode::Dc ? "Dc" : "Rt", c.M, c.nkvh, c.nh,
                c.full ? 1 : 0, c.has_tab ? 1 : 0, c.tab_live, static_cast<unsigned long long>(h));
    return true;
}

} // namespace

int main() {
    bool skip_free = false;
    int rc = 1;
    try {
        Device d(0);
        std::printf("=== test_attn_prep_nopriv (#58D) on %s ===\n", d.name().c_str());

        // Stage 0: Fail-hard 0 B private & 0 B spill gate on ALL 3 candidate kernels
        (void)query_kernel_spill<apo::ApoDcK>(d, "incumbent apo::ApoDcK");
        (void)query_kernel_spill<apo::ApoRtK<8, false>>(d, "incumbent apo::ApoRtK<8,false>");

        const auto r_dc = query_kernel_spill<ap::ApoDcNoPrivK>(d, "candidate ApoDcNoPrivK");
        const auto r_rt_t = query_kernel_spill<ap::ApoRtNoPrivK<8, true>>(d, "candidate ApoRtNoPrivK<8,true>");
        const auto r_rt_f = query_kernel_spill<ap::ApoRtNoPrivK<8, false>>(d, "candidate ApoRtNoPrivK<8,false>");
        if (!r_dc.has_value() || r_dc->first != 0u || r_dc->second != 0u ||
            !r_rt_t.has_value() || r_rt_t->first != 0u || r_rt_t->second != 0u ||
            !r_rt_f.has_value() || r_rt_f->first != 0u || r_rt_f->second != 0u) {
            std::fprintf(stderr, "RESOURCE_GATE_FAIL: ALL 3 candidate kernels require 0 B private and 0 B spill\n");
            return 1;
        }

        // Stage 1: Fail-closed Plan::make validation
        int plan_checks = 0, plan_fails = 0;
        test_plan_validation(plan_checks, plan_fails);
        std::printf("[plan] %d/%d checks passed\n", plan_checks - plan_fails, plan_checks);
        if (plan_fails > 0) return 1;

        // Stage 2: Fail-closed live Sysman free VRAM preflight
        const size_t need_bytes = (64ull << 20) + (256ull << 20);
        size_t free_bytes = 0;
        if (!d.free_mem_opt(free_bytes) || free_bytes < need_bytes) {
            std::fprintf(stderr, "VRAM_PREFLIGHT_FAIL: free=%.1f MiB need=%.1f MiB\n",
                         static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(need_bytes) / (1024.0 * 1024.0));
            return 1;
        }
        std::printf("[vram] live Sysman free=%.1f MiB >= need=%.1f MiB OK\n",
                    static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(need_bytes) / (1024.0 * 1024.0));

        // Stage 3: Comprehensive GPU + CPU 0-ULP suite inside explicit cleanup scope
        {
            const std::vector<CaseCfg> cases = {
                // M sweep {1..8} across Dc & Rt, SWA & Full, short & long, HKV={2,4,8}
                {"dc_swa_m1_hkv8_short",      ap::Mode::Dc, 8, 2, true,  1, 24, 8, 1024,  128, 1023, 1023, 1024,  0,  0, false, true,  false, false, DataKind::Normal,     0x58D001ull},
                {"dc_swa_m2_hkv8_wrap",       ap::Mode::Dc, 8, 2, true,  2, 24, 8, 1024,  256, 1023, 1023, 1024,  0,  0, false, true,  true,  true,  DataKind::Normal,     0x58D002ull},
                {"dc_full_m3_hkv4_tp2_r1",    ap::Mode::Dc, 8, 2, true,  3, 12, 4, 1024,  384,   40, 0x7fffffff, 128, 12, 24, true,  true,  true,  true,  DataKind::Normal,     0x58D003ull},
                {"dc_full_m4_hkv2_tp4_r1",    ap::Mode::Dc, 8, 2, true,  4,  6, 2, 1024,  384,   19, 0x7fffffff, 128,  6, 24, true,  true,  true,  false, DataKind::Normal,     0x58D004ull},
                {"dc_swa_m5_hkv8_long_d2",    ap::Mode::Dc, 2, 2, true,  5, 24, 8, 1024,  640, 1021, 1023, 1024,  0,  0, false, true,  false, true,  DataKind::Normal,     0x58D005ull},
                {"dc_full_m6_hkv8_vld0",      ap::Mode::Dc, 8, 2, true,  6, 24, 8, 1024, 1024,   12, 0x7fffffff,   0,  0,  0, true,  true,  true,  true,  DataKind::Normal,     0x58D006ull},
                {"dc_swa_m7_hkv8_notab",      ap::Mode::Dc, 8, 2, true,  7, 24, 8, 1024,    0,  100, 1023, 1024,  0,  0, false, false, false, false, DataKind::Normal,     0x58D007ull},
                {"dc_full_m8_hkv8_alllive",   ap::Mode::Dc, 8, 2, true,  8, 24, 8, 1024,    0,   50, 0x7fffffff, 128,  0,  0, true,  true,  true,  false, DataKind::Normal,     0x58D008ull},

                // Rt (ApoRtNoPrivK<8, true> & <8, false>) across M={1..8}, HKV={2,4,8}, short & long, bias_first=t/f
                {"rt_swa_m1_hkv8_notab",      ap::Mode::Rt, 8, 2, true,  1, 24, 8, 1024,    0,   10, 1023, 1024,  0,  0, false, false, false, true,  DataKind::Normal,     0x58D101ull},
                {"rt_full_m2_hkv2_tp4_r3",    ap::Mode::Rt, 8, 2, true,  2,  6, 2, 1024,  640,   25, 0x7fffffff, 128, 18, 24, true,  true,  true,  true,  DataKind::Normal,     0x58D102ull},
                {"rt_swa_m3_hkv4_tp2_notab",  ap::Mode::Rt, 8, 2, false, 3, 12, 4, 1024,    0, 1022, 1023, 1024, 12, 24, false, false, true,  false, DataKind::Normal,     0x58D103ull},
                {"rt_full_m4_hkv4_tp2_long",  ap::Mode::Rt, 8, 2, true,  4, 12, 4, 1024, 1024,   15, 0x7fffffff, 128,  0, 24, true,  true,  false, false, DataKind::Normal,     0x58D104ull},
                {"rt_swa_m5_hkv8_bf_false",   ap::Mode::Rt, 8, 2, false, 5, 24, 8, 1024,  384,  500, 1023, 1024,  0,  0, false, true,  true,  true,  DataKind::Normal,     0x58D105ull},
                {"rt_swa_m6_hkv8_long_s2",    ap::Mode::Rt, 8, 2, true,  6, 24, 8, 1024,  640, 1020, 1023, 1024,  0,  0, false, true,  false, false, DataKind::Normal,     0x58D106ull},
                {"rt_full_m7_hkv2_vld0",      ap::Mode::Rt, 8, 2, true,  7,  6, 2, 1024, 1024,    8, 0x7fffffff,   0,  6, 24, true,  true,  true,  true,  DataKind::Normal,     0x58D107ull},
                {"rt_swa_m8_hkv8_long_s2",    ap::Mode::Rt, 8, 2, true,  8, 24, 8, 1024, 1024,  800, 1023, 1024,  0,  0, false, true,  true,  false, DataKind::Normal,     0x58D108ull},
                {"rt_full_m8_hkv8_notab",     ap::Mode::Rt, 8, 2, true,  8, 24, 8, 1024,    0,   32, 0x7fffffff, 128,  0,  0, true,  false, false, true,  DataKind::Normal,     0x58D109ull},

                // Signed zero, subnormal, and directed FP16 rounding-boundary cases on BOTH Dc & Rt
                {"dc_full_m4_signed_zero",    ap::Mode::Dc, 8, 2, true,  4, 12, 4,  512,  256,    4, 0x7fffffff,  64,  0,  0, true,  true,  true,  true,  DataKind::SignedZero,  0x58D201ull},
                {"rt_full_m4_signed_zero",    ap::Mode::Rt, 8, 2, true,  4, 12, 4,  512,  256,    4, 0x7fffffff,  64,  0,  0, true,  true,  true,  true,  DataKind::SignedZero,  0x58D202ull},
                {"dc_swa_m4_subnormal",       ap::Mode::Dc, 8, 2, true,  4, 12, 4,  512,  384,   10, 1023, 1024,  0,  0, false, true,  false, true,  DataKind::Subnormal,   0x58D203ull},
                {"rt_swa_m4_subnormal",       ap::Mode::Rt, 8, 2, true,  4, 12, 4,  512,  384,   10, 1023, 1024,  0,  0, false, true,  false, true,  DataKind::Subnormal,   0x58D204ull},
                {"dc_swa_m2_f16_boundary",    ap::Mode::Dc, 8, 2, true,  2,  6, 2,  256,  128,    2, 1023, 1024,  0,  0, false, true,  false, true,  DataKind::F16Boundary, 0x58D205ull},
                {"rt_swa_m2_f16_boundary",    ap::Mode::Rt, 8, 2, true,  2,  6, 2,  256,  128,    2, 1023, 1024,  0,  0, false, true,  false, true,  DataKind::F16Boundary, 0x58D206ull},
            };

            int passed = 0;
            for (const auto &cfg : cases) {
                if (run_case(d, &skip_free, cfg)) ++passed;
            }
            std::printf("=== SUMMARY: %d/%zu GPU+CPU 0-ULP cases PASS (plan %d/%d) ===\n",
                        passed, cases.size(), plan_checks - plan_fails, plan_checks);
            if (passed == static_cast<int>(cases.size()) && plan_fails == 0) rc = 0;
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        rc = 1;
    }
    if (skip_free) {
        std::fprintf(stderr, "FATAL: queue drain failed; non-zero exit\n");
        return 1;
    }
    return rc;
}
