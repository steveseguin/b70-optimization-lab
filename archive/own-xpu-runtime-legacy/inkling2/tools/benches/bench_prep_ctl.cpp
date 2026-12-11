// Tier-1 screen on card 0 for INK_PREP_OPT and INK_CTL_REUSE. No model file is needed.
//   scripts/build.sh bench_prep_ctl /tmp/bench_prep_ctl
//   BENCH_PROF=0 /tmp/bench_prep_ctl    (BENCH_ITERS=<n>, default 8; unprofiled wall clock)
//   BENCH_PROF=1 /tmp/bench_prep_ctl    (INK_PROF=1 event attribution plus the same wall-clock control samples)
// Exactness: four generic attn_prep arms at DSpark (4,3127), a separately labelled forced-long-table fallback, and the
// production tab=nullptr attn_prep_sg(8) at (3127,0) with FP32 Kx/Vx enabled/suppressed. Cases cover st_tok, full attention,
// wrapped slots, null-table and partial-table poison, true FP16 ties through the actual cache conversion, and red zones.
// Control exactness/timing includes all three ctl_norm_tiles -> dense_t -> ctl_out_r64 chains. A globally rotating,
// four-buffer 16 MiB follower is checksummed outside timing; paired wall samples include it. Final PASS is exactness-only.
#include <cmath>
#include "../../src/fused.hpp"
#include "../../src/tok_tiles.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace ink;
namespace ep = sycl::info::event_profiling;
namespace {
constexpr int NH = 24, NKV = 8, HD = 128, KD = NKV * HD, NR = 16, EXT = 1024, E = 2304, TS = 16;
constexpr std::size_t G = 64;

void need(bool ok, const char *what) { if (!ok) throw std::runtime_error(std::string("bench_prep_ctl: ") + what); }
double event_us(const sycl::event &e) {
    return (e.get_profiling_info<ep::command_end>() - e.get_profiling_info<ep::command_start>()) * 1e-3;
}
std::uint32_t fill_word(int byte) { return (std::uint32_t)(std::uint8_t)byte * 0x01010101u; }
std::uint32_t fbits(float f) { return std::bit_cast<std::uint32_t>(f); }
float from_bits(std::uint32_t u) { return std::bit_cast<float>(u); }

struct PrepOut {
    float *Qr = nullptr, *Q = nullptr, *Kxr = nullptr, *Kx = nullptr, *Vxr = nullptr, *Vx = nullptr;
    float *Rcr = nullptr, *Rc = nullptr, *Tr = nullptr, *tab = nullptr, *Sr = nullptr, *st = nullptr;
    float *Tkr = nullptr, *stok = nullptr;
    sycl::half *Kcr = nullptr, *Kc = nullptr, *Vcr = nullptr, *Vc = nullptr;
    std::size_t qn, kvn, rn, tn, sn, tokn, kn, vn;
    PrepOut(Device &d, int nt, int cap, int vld, bool dspark = false)
        : qn((std::size_t)nt * NH * HD), kvn((std::size_t)nt * KD), rn((std::size_t)nt * NH * NR),
          tn((std::size_t)nt * NH * EXT), sn(2 * KD * 3), tokn(dspark ? sn * (std::size_t)std::max(0, nt - 1) : 0),
          kn((std::size_t)cap * KD), vn((std::size_t)vld * KD) {
        auto f = [&](std::size_t n, float *&raw, float *&p) { raw = d.alloc<float>(n + 2 * G); p = raw + G; };
        auto h = [&](std::size_t n, sycl::half *&raw, sycl::half *&p) { raw = d.alloc<sycl::half>(n + 2 * G); p = raw + G; };
        f(qn, Qr, Q); f(kvn, Kxr, Kx); f(kvn, Vxr, Vx); f(rn, Rcr, Rc); f(tn, Tr, tab); f(sn, Sr, st); f(tokn, Tkr, stok);
        h(kn, Kcr, Kc); h(vn, Vcr, Vc);
    }
    void reset(Device &d, int byte, const std::vector<float> &q) const {
        for (auto [p, n] : {std::pair<float *, std::size_t>{Qr, qn + 2 * G}, {Kxr, kvn + 2 * G}, {Vxr, kvn + 2 * G},
                            {Rcr, rn + 2 * G}, {Tr, tn + 2 * G}, {Sr, sn + 2 * G}, {Tkr, tokn + 2 * G}})
            d.q.memset(p, byte, n * sizeof(float));
        d.q.memset(Kcr, byte, (kn + 2 * G) * sizeof(sycl::half));
        d.q.memset(Vcr, byte, (vn + 2 * G) * sizeof(sycl::half));
        d.q.memcpy(Q, q.data(), qn * sizeof(float)).wait_and_throw();
    }
    fz::PrepArgs args(const fz::PrepArgs &base, bool null_kv) const {
        fz::PrepArgs a = base;
        a.Q = Q; a.Kx = null_kv ? nullptr : Kx; a.Vx = null_kv ? nullptr : Vx; a.Kc = Kc; a.Vc = Vc;
        a.st_out = st; a.st_tok = tokn ? stok : nullptr; a.sst = tokn ? sn : 0;
        a.Rc = Rc; a.tab = tab;
        return a;
    }
};

std::vector<float> get_floats(Device &d, const float *p, std::size_t n) {
    std::vector<float> v(n);
    d.q.memcpy(v.data(), p, n * sizeof(float)).wait_and_throw();
    return v;
}
std::vector<std::uint16_t> get_halfs(Device &d, const sycl::half *p, std::size_t n) {
    std::vector<std::uint16_t> v(n);
    d.q.memcpy(v.data(), p, n * sizeof(std::uint16_t)).wait_and_throw();
    return v;
}
void compare_floats(Device &d, const char *name, const float *ar, const float *br, std::size_t n, int pa, int pb) {
    const auto a = get_floats(d, ar, n + 2 * G), b = get_floats(d, br, n + 2 * G);
    for (std::size_t i = 0; i < n; ++i)
        if (fbits(a[G + i]) != fbits(b[G + i])) {
            std::fprintf(stderr, "bench_prep_ctl: %s DIFF %zu: %08x / %08x\n", name, i, fbits(a[G + i]), fbits(b[G + i]));
            throw std::runtime_error("bench_prep_ctl: FP32 bit mismatch");
        }
    for (std::size_t i = 0; i < G; ++i) {
        need(fbits(a[i]) == fill_word(pa) && fbits(a[G + n + i]) == fill_word(pa), "reference FP32 red zone");
        need(fbits(b[i]) == fill_word(pb) && fbits(b[G + n + i]) == fill_word(pb), "optimized FP32 red zone");
    }
}
void require_float_fill(Device &d, const char *name, const float *raw, std::size_t n, int poison) {
    const auto v = get_floats(d, raw, n + 2 * G);
    for (std::size_t i = 0; i < v.size(); ++i)
        if (fbits(v[i]) != fill_word(poison)) {
            std::fprintf(stderr, "bench_prep_ctl: %s wrote word %zu\n", name, i);
            throw std::runtime_error("bench_prep_ctl: untouched output poison changed");
        }
}
void compare_table(Device &d, const float *ar, const float *br, std::size_t n, int pa, int pb, int tab_live) {
    const auto a = get_floats(d, ar, n + 2 * G), b = get_floats(d, br, n + 2 * G);
    const int written = bias_segs(EXT, tab_live, fz::PREP_WG) * fz::PREP_WG;
    for (std::size_t i = 0; i < n; ++i) {
        const int dd = (int)(i % EXT);
        if (dd < written) {
            if (fbits(a[G + i]) != fbits(b[G + i])) {
                std::fprintf(stderr, "bench_prep_ctl: bias table DIFF %zu: %08x / %08x\n", i, fbits(a[G + i]), fbits(b[G + i]));
                throw std::runtime_error("bench_prep_ctl: bias-table bit mismatch");
            }
        } else {
            need(fbits(a[G + i]) == fill_word(pa) && fbits(b[G + i]) == fill_word(pb),
                 "bias table beyond the live segments was written");
        }
    }
    for (std::size_t i = 0; i < G; ++i) {
        need(fbits(a[i]) == fill_word(pa) && fbits(a[G + n + i]) == fill_word(pa), "reference table red zone");
        need(fbits(b[i]) == fill_word(pb) && fbits(b[G + n + i]) == fill_word(pb), "optimized table red zone");
    }
}
bool live_slot(int slot, int pos0, int nt, int km) {
    if (slot < 0 || slot > km) return false; // masked ring writes only slots in [0, km]
    const std::uint32_t delta = (std::uint32_t(slot) - std::uint32_t(pos0)) & std::uint32_t(km);
    return delta < std::uint32_t(nt); // callers use nt <= km + 1, so every live slot is unique
}
void compare_cache(Device &d, const char *name, const sycl::half *ar, const sycl::half *br, std::size_t n,
                   int pa, int pb, int pos0, int nt, int km, int ld, bool transposed) {
    const auto a = get_halfs(d, ar, n + 2 * G), b = get_halfs(d, br, n + 2 * G);
    const std::uint16_t ha = (std::uint16_t)(pa * 0x0101), hb = (std::uint16_t)(pb * 0x0101);
    for (std::size_t i = 0; i < n; ++i) {
        const int slot = transposed ? (int)(i % ld) : (int)(i / KD);
        const bool live = live_slot(slot, pos0, nt, km);
        if (live && a[G + i] != b[G + i]) {
            std::fprintf(stderr, "bench_prep_ctl: %s DIFF %zu: %04x / %04x\n", name, i, a[G + i], b[G + i]);
            throw std::runtime_error("bench_prep_ctl: cache bit mismatch");
        }
        if (!live) need(a[G + i] == ha && b[G + i] == hb, "cache outside the step was written");
    }
    for (std::size_t i = 0; i < G; ++i) {
        need(a[i] == ha && a[G + n + i] == ha, "reference cache red zone");
        need(b[i] == hb && b[G + n + i] == hb, "optimized cache red zone");
    }
}

void compare_prep(Device &d, const PrepOut &a, const PrepOut &b, int pa, int pb, int pos0, int nt, int vld, int km,
                  bool null_b, bool with_table, int tab_live) {
    compare_floats(d, "Q", a.Qr, b.Qr, a.qn, pa, pb);
    compare_floats(d, "Rc", a.Rcr, b.Rcr, a.rn, pa, pb);
    if (with_table) compare_table(d, a.Tr, b.Tr, a.tn, pa, pb, tab_live);
    else {
        require_float_fill(d, "reference tab=nullptr poison", a.Tr, a.tn, pa);
        require_float_fill(d, "optimized tab=nullptr poison", b.Tr, b.tn, pb);
    }
    compare_floats(d, "convolution state", a.Sr, b.Sr, a.sn, pa, pb);
    need(a.tokn == b.tokn, "DSpark state fixture mismatch");
    if (a.tokn) compare_floats(d, "DSpark token states", a.Tkr, b.Tkr, a.tokn, pa, pb);
    compare_cache(d, "K cache", a.Kcr, b.Kcr, a.kn, pa, pb, pos0, nt, km, 0, false);
    compare_cache(d, "V cache", a.Vcr, b.Vcr, a.vn, pa, pb, pos0, nt, km, vld, true);
    if (null_b) {
        require_float_fill(d, "null Kx", b.Kxr, b.kvn, pb);
        require_float_fill(d, "null Vx", b.Vxr, b.kvn, pb);
    } else {
        compare_floats(d, "Kx", a.Kxr, b.Kxr, a.kvn, pa, pb);
        compare_floats(d, "Vx", a.Vxr, b.Vxr, a.kvn, pa, pb);
    }
}

std::vector<float> crafted(std::mt19937 &rng, std::size_t n, float scale, bool positive = false) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v(n);
    for (std::size_t i = 0; i < n; ++i) {
        float x = nd(rng) * scale;
        if (positive) x = 0.5f + std::fabs(x);
        switch (i % 257) {
        case 3: x = 0.0f; break;
        case 5: x = -0.0f; break;
        case 7: x = std::ldexp(1.0f, -149); break;
        case 11: x = -std::ldexp(1.0f, -149); break;
        case 13: x = std::ldexp(1.0f, -140); break;
        case 17: x = from_bits(0x3f7fffffu); break;
        case 19: x = from_bits(0x3f800001u); break;
        case 23: x = from_bits(0x3f800002u); break;
        case 29: x = from_bits(0x3f801000u); break; // true binary16 midpoints and their binary32 neighbors
        case 31: x = from_bits(0x3f803000u); break;
        case 37: x = from_bits(0xbf801000u); break;
        case 41: x = from_bits(0xbf803000u); break;
        case 43: x = from_bits(0x3f800fffu); break;
        case 47: x = from_bits(0x3f801001u); break;
        case 53: x = from_bits(0x3f802fffu); break;
        case 59: x = from_bits(0x3f803001u); break;
        case 61: x = from_bits(0xbf800fffu); break;
        case 67: x = from_bits(0xbf801001u); break;
        case 71: x = from_bits(0xbf802fffu); break;
        case 73: x = from_bits(0xbf803001u); break;
        default: break;
        }
        v[i] = x;
    }
    return v;
}

struct Follower {
    static constexpr std::size_t N = (std::size_t)4 << 20, NSG = N / 256;
    std::array<std::uint32_t *, 4> buf{};
    std::uint32_t *out;
    static constexpr std::uint32_t word(int k) { return std::uint32_t(k + 1) * 0x01010101u; }
    explicit Follower(Device &d) {
        for (int k = 0; k < 4; ++k) {
            buf[k] = d.alloc<std::uint32_t>(N);
            d.q.memset(buf[k], k + 1, N * 4); // four different cache lines, not four aliases of one fill
        }
        out = d.alloc<std::uint32_t>(NSG);
        d.q.memset(out, 0, NSG * 4).wait_and_throw();
        verify(d);
    }
    void verify(Device &d) const { // always outside measured regions; every rotation buffer is checked
        std::vector<std::uint32_t> sums(NSG);
        for (int k = 0; k < 4; ++k) {
            run(d, k).wait_and_throw();
            d.q.memcpy(sums.data(), out, NSG * 4).wait_and_throw();
            const std::uint32_t expected = word(k) * 256u;
            need(std::all_of(sums.begin(), sums.end(), [&](std::uint32_t v) { return v == expected; }),
                 "16 MiB follower checksum");
        }
    }
    sycl::event run(Device &d, int k) const {
        return d.q.parallel_for(sycl::nd_range<1>(sycl::range<1>(N / 16), sycl::range<1>(256)),
                                [=, p = buf[k & 3], o = out](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const std::size_t base = (it.get_group(0) * 256 + sg.get_group_id()[0] * 16) * 16;
            std::uint32_t acc = 0;
            for (int j = 0; j < 16; ++j) acc += p[base + j * 16 + sg.get_local_id()[0]];
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<std::uint32_t>());
            if (sg.leader()) o[it.get_group(0) * 16 + sg.get_group_linear_id()] = acc;
        });
    }
};
constexpr std::size_t Follower::N, Follower::NSG;
} // namespace

int main(int argc, char **argv) {
    if (argc != 1) { std::fprintf(stderr, "usage: bench_prep_ctl   (card 0)\n"); return 2; }
    int iters = 8;
    if (const char *s = std::getenv("BENCH_ITERS")) {
        char *end = nullptr;
        const long n = std::strtol(s, &end, 10);
        if (!s[0] || *end || n < 1 || n > 1000) { std::fprintf(stderr, "bench_prep_ctl: bad BENCH_ITERS\n"); return 2; }
        iters = (int)n;
    }
    try {
        const bool profile = live_env_flag("BENCH_PROF", false);
        setenv("INK_PROF", profile ? "1" : "0", 1); // before Device: BENCH_PROF=0 is the unprofiled wall-clock gate
        Device d(0);
        need(d.dev.has(sycl::aspect::ext_intel_pci_address), "card 0 is not the expected Intel device");
        std::printf("timing mode: BENCH_PROF=%d INK_PROF=%d (%s)\n", profile, profile,
                    profile ? "event attribution plus wall clock" : "wall clock only");
        const int max_nt = 3127, pos_s = 3127, cap = pos_s + 4, vld = (cap + 15) / 16 * 16;
        std::mt19937 rng(12028);
        auto up = [&](std::size_t n, float scale, bool positive = false) {
            const auto h = crafted(rng, n, scale, positive);
            float *p = d.alloc<float>(n);
            d.q.memcpy(p, h.data(), n * sizeof(float)).wait_and_throw();
            return p;
        };
        const std::vector<float> hq = crafted(rng, (std::size_t)max_nt * NH * HD, 0.3f);
        const float *qclip = up(NH * HD, 0.2f, true), *tau = up(max_nt, 0.01f, true);
        const float *kr = up((std::size_t)max_nt * KD, 0.3f), *vr = up((std::size_t)max_nt * KD, 0.3f);
        const float *kc = up(KD * 4, 0.2f), *vc = up(KD * 4, 0.2f), *stin = up(2 * KD * 3, 0.2f);
        const float *dk = up((std::size_t)max_nt * NKV * 4, 0.1f), *dv = up((std::size_t)max_nt * NKV * 4, 0.1f);
        const float *r = up((std::size_t)max_nt * NH * NR, 0.3f), *rclip = up(NH * NR, 0.2f, true);
        const auto hb = crafted(rng, EXT * NR, 0.4f);
        float *bias = d.alloc<float>(hb.size());
        d.q.memcpy(bias, hb.data(), hb.size() * 4).wait_and_throw();
        fz::PrepArgs base{};
        base.ntok = max_nt; base.pos0 = 0; base.nh = NH; base.nkvh = NKV; base.hd = HD; base.nr = NR; base.ext = EXT;
        base.full = false; base.tau = tau; base.q_clip = qclip; base.qk_clip = 22.627416610717773f;
        base.Kr = kr; base.Vr = vr; base.dynK = dk; base.dynV = dv; base.k_conv = kc; base.v_conv = vc;
        base.st_in = stin; base.st_tok = nullptr; base.sst = 0; base.vld = vld; base.km = 0x7fffffff;
        base.eps = 1e-6f; base.kv_scale = fz::conv_scale(false); base.R = r; base.rel_clip = rclip;
        base.rel_clip_thr = 8.0f; base.rel_bias = bias; base.tab_live = 0; base.mr = nullptr;

        // Generic attn_prep remains the DSpark-3K check at (4,3127). The forced (3127,0) table is only a fallback diagnostic.
        for (int shape = 0; shape < 2; ++shape) {
            const bool dspark = shape == 0;
            const int nt = dspark ? 4 : max_nt, pos0 = dspark ? pos_s : 0;
            const char *label = dspark ? "DSpark-3K generic attn_prep" : "FALLBACK DIAGNOSTIC forced-long-table generic attn_prep";
            const std::vector<float> q(hq.begin(), hq.begin() + (std::size_t)nt * NH * HD);
            PrepOut ref(d, nt, cap, vld, dspark), opt(d, nt, cap, vld, dspark);
            ref.reset(d, 0xa5, q); opt.reset(d, 0x5a, q);
            fz::PrepArgs ba = base; ba.ntok = nt; ba.pos0 = pos0;
            fz::attn_prep(d.q, ref.args(ba, false)).wait_and_throw();
            fz::attn_prep(d.q, opt.args(ba, true)).wait_and_throw();
            compare_prep(d, ref, opt, 0xa5, 0x5a, pos0, nt, vld, ba.km, true, true, ba.tab_live);
            if (dspark) {
                PrepOut dump(d, nt, cap, vld, true);
                dump.reset(d, 0x3c, q);
                fz::attn_prep(d.q, dump.args(ba, false)).wait_and_throw();
                compare_prep(d, ref, dump, 0xa5, 0x3c, pos0, nt, vld, ba.km, false, true, ba.tab_live);

                // Also exercise the SG implementation's DSpark intermediate state writes; this is not the prompt timing row.
                PrepOut sgref(d, nt, cap, vld, true), sgopt(d, nt, cap, vld, true);
                sgref.reset(d, 0x69, q); sgopt.reset(d, 0x96, q);
                fz::PrepArgs sa = sgref.args(ba, false), so = sgopt.args(ba, true);
                sa.tab = nullptr; so.tab = nullptr;
                fz::attn_prep_sg(d.q, sa, 8).wait_and_throw();
                fz::attn_prep_sg(d.q, so, 8).wait_and_throw();
                compare_prep(d, sgref, sgopt, 0x69, 0x96, pos0, nt, vld, ba.km, true, false, 0);
            }
            std::printf("%s nt=%d pos0=%d: EXACTNESS: PASS (Q/Rc/table/state/KV, poisons, red zones%s)\n",
                        label, nt, pos0, dspark ? ", st_tok, dump KV, SG st_tok/tab poison" : "");

            PrepOut &tm = ref;
            std::array<double, 2> us{};
            std::array<int, 2> order = {0, 1};
            for (int rep = 0; rep < iters; ++rep) {
                if (rep & 1) std::swap(order[0], order[1]);
                for (int arm : order) {
                    d.q.memcpy(tm.Q, q.data(), q.size() * 4).wait_and_throw(); // restoration is outside every sample
                    const double t0 = now_s();
                    sycl::event e = fz::attn_prep(d.q, tm.args(ba, arm == 1));
                    e.wait_and_throw();
                    us[arm] += profile ? event_us(e) : (now_s() - t0) * 1e6;
                }
                if (rep & 1) std::swap(order[0], order[1]);
            }
            static const char *names[2] = {"base", "null Kx/Vx"};
            for (int arm = 0; arm < 2; ++arm) {
                us[arm] /= iters;
                std::printf("  %s nt=%d pos0=%d %-17s %10.2f us %s\n", label, nt, pos0, names[arm], us[arm],
                            profile ? "event" : "wall");
            }
            std::printf("  %s null-base delta: %+.2f us %s\n", label, us[1] - us[0], profile ? "event" : "wall");
        }

        // Full attention, wrapped cache slots and a partially live bias table, all with non-null DSpark token states.
        {
            constexpr int nt = 4, pos0 = 62, km = 63;
            const std::vector<float> q(hq.begin(), hq.begin() + (std::size_t)nt * NH * HD);
            PrepOut ref(d, nt, cap, vld, true), opt(d, nt, cap, vld, true);
            ref.reset(d, 0xc3, q); opt.reset(d, 0x3c, q);
            fz::PrepArgs ba = base;
            ba.ntok = nt; ba.pos0 = pos0; ba.km = km; ba.full = true; ba.kv_scale = fz::conv_scale(true);
            ba.tab_live = bias_live_dist(EXT, pos0 + nt - 1); // 66: one 128-entry segment live, all later entries poisoned
            fz::attn_prep(d.q, ref.args(ba, false)).wait_and_throw();
            fz::attn_prep(d.q, opt.args(ba, true)).wait_and_throw();
            compare_prep(d, ref, opt, 0xc3, 0x3c, pos0, nt, vld, km, true, true, ba.tab_live);
            std::printf("full=true nt=4 pos0=62 km=63 st_tok non-null partial table: EXACTNESS: PASS\n");
        }

        // Production 3K prompt gate: the engine's actual tab=nullptr attn_prep_sg(...,8), not the generic long-table kernel.
        {
            constexpr int nt = 3127, pos0 = 0;
            const std::vector<float> q(hq.begin(), hq.end());
            PrepOut ref(d, nt, cap, vld), opt(d, nt, cap, vld);
            ref.reset(d, 0x69, q); opt.reset(d, 0x96, q);
            fz::PrepArgs ba = base; ba.ntok = nt; ba.pos0 = pos0;
            fz::PrepArgs ra = ref.args(ba, false), oa = opt.args(ba, true);
            ra.tab = nullptr; oa.tab = nullptr;
            fz::attn_prep_sg(d.q, ra, 8).wait_and_throw();
            fz::attn_prep_sg(d.q, oa, 8).wait_and_throw();
            compare_prep(d, ref, opt, 0x69, 0x96, pos0, nt, vld, ba.km, true, false, 0);
            std::printf("PRODUCTION PROMPT attn_prep_sg nt=3127 pos0=0 sgw=8: EXACTNESS: PASS (including tab poison)\n");

            std::array<double, 2> us{};
            std::array<int, 2> order = {0, 1};
            for (int rep = 0; rep < iters; ++rep) {
                if (rep & 1) std::swap(order[0], order[1]);
                for (int arm : order) {
                    d.q.memcpy(ref.Q, q.data(), q.size() * 4).wait_and_throw();
                    fz::PrepArgs a = ref.args(ba, arm == 1); a.tab = nullptr;
                    const double t0 = now_s();
                    sycl::event e = fz::attn_prep_sg(d.q, a, 8);
                    e.wait_and_throw();
                    us[arm] += profile ? event_us(e) : (now_s() - t0) * 1e6;
                }
                if (rep & 1) std::swap(order[0], order[1]);
            }
            us[0] /= iters; us[1] /= iters;
            std::printf("  PRODUCTION PROMPT SG FP32 Kx/Vx enabled:   %10.2f us %s\n", us[0], profile ? "event" : "wall");
            std::printf("  PRODUCTION PROMPT SG FP32 Kx/Vx suppressed: %10.2f us %s\n", us[1], profile ? "event" : "wall");
            std::printf("  PRODUCTION PROMPT SG suppressed-enabled delta: %+.2f us %s\n", us[1] - us[0],
                        profile ? "event" : "wall");
        }

        // Zero-tap convolution is an exact passthrough for the current K input. Disabling only the clip for this focused
        // fixture sends the binary32 witnesses unchanged to attn_prep_sg's real sycl::half cache conversion.
        {
            struct Witness { std::uint32_t f; std::uint16_t h; };
            constexpr Witness ws[] = {
                {0x3f801000u, 0x3c00}, {0x3f800fffu, 0x3c00}, {0x3f801001u, 0x3c01},
                {0x3f803000u, 0x3c02}, {0x3f802fffu, 0x3c01}, {0x3f803001u, 0x3c02},
                {0xbf801000u, 0xbc00}, {0xbf800fffu, 0xbc00}, {0xbf801001u, 0xbc01},
                {0xbf803000u, 0xbc02}, {0xbf802fffu, 0xbc01}, {0xbf803001u, 0xbc02},
                {0x00000000u, 0x0000}, {0x00000001u, 0x0000}, {0x80000001u, 0x8000},
            };
            std::vector<float> hw(KD, 0.25f);
            for (std::size_t i = 0; i < std::size(ws); ++i) hw[i] = from_bits(ws[i].f);
            float *wr = d.alloc<float>(hw.size()), *zero = d.alloc<float>(KD * 4);
            d.q.memcpy(wr, hw.data(), hw.size() * 4);
            d.q.memset(zero, 0, KD * 4 * 4).wait_and_throw();
            const std::vector<float> q(hq.begin(), hq.begin() + NH * HD);
            PrepOut out(d, 1, 1, 16);
            out.reset(d, 0xa5, q);
            fz::PrepArgs wa = base;
            wa.ntok = 1; wa.pos0 = 0; wa.Kr = wr; wa.k_conv = zero; wa.qk_clip = INFINITY; wa.kv_scale = 1.0f; wa.vld = 16;
            fz::PrepArgs a = out.args(wa, false); a.tab = nullptr;
            fz::attn_prep_sg(d.q, a, 8).wait_and_throw();
            const auto halves = get_halfs(d, out.Kc, out.kn);
            for (std::size_t i = 0; i < std::size(ws); ++i) {
                if (halves[i] != ws[i].h)
                    std::fprintf(stderr, "bench_prep_ctl: FP16 witness %zu %08x -> %04x, expected %04x\n",
                                 i, ws[i].f, halves[i], ws[i].h);
                need(halves[i] == ws[i].h, "FP16 KV round-to-nearest-even witness");
            }
            std::printf("FP16 KV midpoints, sign mirrors, +/-1-ULP neighbors and subnormals: EXACTNESS: PASS\n");
        }

        // Three real control chains at the prompt shape: ctl_norm_tiles -> dense_t(F32, 64 x 4608) -> ctl_out_r64.
        const int M = max_nt, tiles = (M + TS - 1) / TS;
        const std::size_t xn = (std::size_t)tiles * 2 * E * TS, cn = (std::size_t)M * E, zn = (std::size_t)M * 64;
        const auto hc = crafted(rng, cn, 0.8f);
        std::array<std::vector<float>, 3> hm;
        for (int mod = 0; mod < 3; ++mod) hm[mod] = crafted(rng, cn, 0.4f + 0.1f * mod);
        float *cur0 = d.alloc<float>(cn), *cur1 = d.alloc<float>(cn);
        d.q.memcpy(cur0, hc.data(), cn * 4); d.q.memcpy(cur1, hc.data(), cn * 4).wait_and_throw();
        std::array<float *, 3> msg{};
        for (int mod = 0; mod < 3; ++mod) { msg[mod] = d.alloc<float>(cn); d.q.memcpy(msg[mod], hm[mod].data(), cn * 4); }
        float *xr0 = d.alloc<float>(xn + 2 * G), *xr1 = d.alloc<float>(xn + 2 * G), *x0 = xr0 + G, *x1 = xr1 + G;
        d.q.memset(xr0, 0xa5, (xn + 2 * G) * 4); d.q.memset(xr1, 0x5a, (xn + 2 * G) * 4).wait_and_throw();

        Tensor down_t;
        down_t.name = "bench.loop_down"; down_t.type = G_F32; down_t.ne = {2 * E, 64, 1, 1}; down_t.n_dims = 2;
        down_t.bytes = (std::size_t)2 * E * 64 * 4;
        std::array<float *, 3> down{}, gain{}, forget{}, z0{}, z1{}, y0{}, y0r{}, y1{}, y1r{}, z0r{}, z1r{};
        auto guarded = [&](std::size_t n, float *&raw) { raw = d.alloc<float>(n + 2 * G); return raw + G; };
        for (int mod = 0; mod < 3; ++mod) {
            down[mod] = up((std::size_t)2 * E * 64, 0.02f);
            gain[mod] = up((std::size_t)E * 64, 0.02f);
            forget[mod] = up((std::size_t)E * 64, 0.02f);
            z0[mod] = guarded(zn, z0r[mod]); z1[mod] = guarded(zn, z1r[mod]);
            y0[mod] = guarded(cn, y0r[mod]); y1[mod] = guarded(cn, y1r[mod]);
            d.q.memset(z0r[mod], 0xa5, (zn + 2 * G) * 4); d.q.memset(z1r[mod], 0x5a, (zn + 2 * G) * 4);
            d.q.memset(y0r[mod], 0xa5, (cn + 2 * G) * 4); d.q.memset(y1r[mod], 0x5a, (cn + 2 * G) * 4);
        }
        d.q.wait_and_throw();
        for (int mod = 0; mod < 3; ++mod) {
            ctl_norm_tiles(d.q, cur0, msg[mod], E, M, 1e-6f, x0, false);
            ctl_norm_tiles(d.q, cur1, msg[mod], E, M, 1e-6f, x1, mod > 0).wait_and_throw();
            const WView dv{&down_t, (const std::uint8_t *)down[mod], down_t.row_bytes(), K_RAW};
            dense_t(d.q, dv, M, x0, z0[mod], 64, DTune{4, 32});
            dense_t(d.q, dv, M, x1, z1[mod], 64, DTune{4, 32});
            ctl_out_r64(d.q, gain[mod], forget[mod], E, z0[mod], M, CtlOp{cur0, msg[mod], y0[mod], E});
            ctl_out_r64(d.q, gain[mod], forget[mod], E, z1[mod], M, CtlOp{cur0, msg[mod], y1[mod], E}).wait_and_throw();
            compare_floats(d, "ctl chain Xd", xr0, xr1, xn, 0xa5, 0x5a); // consumers must leave the retained half untouched
            compare_floats(d, "ctl chain dense_t", z0r[mod], z1r[mod], zn, 0xa5, 0x5a);
            compare_floats(d, "ctl chain ctl_out_r64", y0r[mod], y1r[mod], cn, 0xa5, 0x5a);
            if (mod == 0) { // a reuse implementation that still reads its norm source must fail modules 1 and 2
                std::vector<float> bad(cn, std::numeric_limits<float>::quiet_NaN());
                d.q.memcpy(cur1, bad.data(), cn * 4).wait_and_throw();
            }
        }
        std::printf("ctl 3 modules nt=3127 (norm + dense_t + ctl_out_r64): EXACTNESS: PASS (poisoned norm source)\n");

        Follower follower(d);
        std::array<double, 2> wall_us{}, norm_us{}, dense_us{}, out_us{}, follow_us{};
        std::array<int, 2> order = {0, 1};
        std::vector<double> paired_wall;
        paired_wall.reserve(iters);
        std::uint64_t follower_submission = 0; // global across both arms: every fourth follower revisits a buffer
        for (int rep = 0; rep < iters; ++rep) {
            std::array<double, 2> pair{};
            if (rep & 1) std::swap(order[0], order[1]);
            for (int arm : order) {
                std::array<std::array<sycl::event, 3>, 3> ev; // operation, module
                const double t0 = now_s();
                for (int mod = 0; mod < 3; ++mod) {
                    ev[0][mod] = ctl_norm_tiles(d.q, cur0, msg[mod], E, M, 1e-6f, x0, arm == 1 && mod > 0);
                    const WView dv{&down_t, (const std::uint8_t *)down[mod], down_t.row_bytes(), K_RAW};
                    ev[1][mod] = dense_t(d.q, dv, M, x0, z0[mod], 64, DTune{4, 32});
                    ev[2][mod] = ctl_out_r64(d.q, gain[mod], forget[mod], E, z0[mod], M,
                                               CtlOp{cur0, msg[mod], y0[mod], E});
                }
                sycl::event f = follower.run(d, (int)(follower_submission++ & 3));
                f.wait_and_throw(); // wall time spans the first submission through this final throwing wait, follower included
                pair[arm] = (now_s() - t0) * 1e6;
                wall_us[arm] += pair[arm];
                if (profile) {
                    for (int mod = 0; mod < 3; ++mod) {
                        norm_us[arm] += event_us(ev[0][mod]);
                        dense_us[arm] += event_us(ev[1][mod]);
                        out_us[arm] += event_us(ev[2][mod]);
                    }
                    follow_us[arm] += event_us(f);
                }
            }
            paired_wall.push_back(pair[1] - pair[0]);
            if (rep & 1) std::swap(order[0], order[1]);
        }
        follower.verify(d); // all four distinct fills, outside every measured interval
        const double paired_mean = std::accumulate(paired_wall.begin(), paired_wall.end(), 0.0) / paired_wall.size();
        const auto [paired_min, paired_max] = std::minmax_element(paired_wall.begin(), paired_wall.end());
        for (int arm = 0; arm < 2; ++arm) {
            wall_us[arm] /= iters;
            std::printf("CONTROL nt=3127 %s full wall (3 modules + follower): %10.2f us\n", arm ? "reuse" : "base", wall_us[arm]);
        }
        std::printf("CONTROL paired follower-inclusive wall delta (reuse-base): mean %+.2f us, range [%+.2f, %+.2f]\n",
                    paired_mean, *paired_min, *paired_max);
        if (profile) {
            for (int arm = 0; arm < 2; ++arm) {
                norm_us[arm] /= iters; dense_us[arm] /= iters; out_us[arm] /= iters; follow_us[arm] /= iters;
                const double total = norm_us[arm] + dense_us[arm] + out_us[arm];
                std::printf("CONTROL %s events: norm %.2f + dense_t %.2f + ctl_out_r64 %.2f = %.2f us; follower %.2f us\n",
                            arm ? "reuse" : "base", norm_us[arm], dense_us[arm], out_us[arm], total, follow_us[arm]);
            }
            const double base = norm_us[0] + dense_us[0] + out_us[0] + follow_us[0];
            const double reuse = norm_us[1] + dense_us[1] + out_us[1] + follow_us[1];
            std::printf("CONTROL event-sum follower-inclusive delta (reuse-base): %+.2f us\n", reuse - base);
        } else {
            std::printf("CONTROL event attribution disabled; rerun with BENCH_PROF=1 for INK_PROF=1 timestamps\n");
        }
        std::printf("bench_prep_ctl: EXACTNESS: PASS\n");
        return 0;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "bench_prep_ctl: %s\n", e.what());
        return 1;
    }
}
