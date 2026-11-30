#define INK_AWP_HOST_ONLY 1
#include "wide_attn_prep.hpp"
#undef INK_AWP_HOST_ONLY

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace awp = ink::awp;
namespace swa9 = ink::swa9;

static uint64_t g_checks = 0, g_words = 0, g_fails = 0;
static uint64_t g_digest = 0xcbf29ce484222325ull;

static void mix_u64(uint64_t v) noexcept { g_digest ^= v; g_digest *= 0x100000001b3ull; }
static void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) { ++g_fails; std::fprintf(stderr, "FAIL: %s\n", what); }
}
template <class F> static void must_throw(F &&f, const char *what) {
    bool caught = false;
    try { f(); } catch (const std::exception &) { caught = true; }
    check(caught, what);
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ull) {}
    uint64_t next() noexcept {
        uint64_t x = s;
        x ^= x >> 12; x ^= x << 25; x ^= x >> 27;
        s = x;
        return x * 0x2545F4914F6CDD1Dull;
    }
    float uniform(float lo, float hi) noexcept {
        return lo + (hi - lo) * static_cast<float>(static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0));
    }
};

struct AlignedU16 {
    std::vector<uint16_t> raw;
    uint16_t *ptr = nullptr;
    size_t n = 0;
    explicit AlignedU16(size_t n_, size_t a = 64) : raw(n_ + a / 2u, 0), n(n_) {
        ptr = reinterpret_cast<uint16_t *>((reinterpret_cast<uintptr_t>(raw.data()) + a - 1u) & ~(a - 1u));
    }
};

// Completely independent IEEE-754 binary32 -> binary16 RNE oracle using exact binary64 scaling
static uint16_t oracle_f32_to_f16_rne(float x) noexcept {
    const uint32_t bits = std::bit_cast<uint32_t>(x);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    if (std::isnan(x)) {
        const uint16_t payload = static_cast<uint16_t>((bits & 0x007FFFFFu) >> 13);
        return static_cast<uint16_t>(sign | 0x7E00u | payload);
    }
    if (std::isinf(x)) return static_cast<uint16_t>(sign | 0x7C00u);
    if (x == 0.0f) return sign;

    const double ax = std::fabs(static_cast<double>(x));
    int exp_p1 = 0;
    (void)std::frexp(ax, &exp_p1);
    int e = exp_p1 - 1;

    if (e < -14) {
        const double scaled = std::ldexp(ax, 24);
        uint32_t q = static_cast<uint32_t>(std::floor(scaled));
        const double frac = scaled - static_cast<double>(q);
        if (frac > 0.5 || (frac == 0.5 && (q & 1u) != 0u)) ++q;
        return static_cast<uint16_t>(sign | q);
    }
    const double scaled = std::ldexp(ax, 10 - e);
    uint32_t q = static_cast<uint32_t>(std::floor(scaled));
    const double frac = scaled - static_cast<double>(q);
    if (frac > 0.5 || (frac == 0.5 && (q & 1u) != 0u)) ++q;
    if (q == 2048u) { q = 1024u; ++e; }
    if (e > 15) return static_cast<uint16_t>(sign | 0x7C00u);
    const uint32_t biased = static_cast<uint32_t>(e + 15);
    return static_cast<uint16_t>(sign | (biased << 10) | (q & 0x03FFu));
}

// Independent verbatim fz::attn_prep reference model (WG=128 wg_sum order, exact SeqRow K/V/R/tab/Q math)
static void ref_attn_prep(const awp::Spec &s, std::vector<float> &Q_io, std::vector<float> &Rc_out,
                          std::vector<float> &tab_out, std::vector<float> &st_out_pool,
                          uint16_t *kc_pool, uint16_t *vc_pool,
                          const std::vector<int> &slot_perm, size_t st_slot_f,
                          size_t kc_slot_h, size_t vc_slot_h) {
    const int nq = s.ntok * s.nh;
    const int nch = ink::bias_segs(s.ext, s.tab_live, awp::WG);

    for (int row = 0; row < nq; ++row) {
        const int t = row / s.nh, hh = row % s.nh;
        float *qr = Q_io.data() + static_cast<size_t>(row) * awp::WG;
        float v[awp::WG];
        float tot = 0.0f;
        for (int sg = 0; sg < awp::NSGW; ++sg) {
            float v2[awp::LN];
            for (int l = 0; l < awp::LN; ++l) {
                const int c = sg * awp::LN + l;
                v[c] = awp::host::mul_f32(qr[c], s.q_clip[static_cast<size_t>(hh) * awp::WG + c]);
                v2[l] = awp::host::mul_f32(v[c], v[c]);
            }
            tot = awp::host::add_f32(tot, awp::host::sg_sum0_host(v2));
        }
        const float norm = awp::host::add_f32(awp::host::mul_f32(std::sqrt(tot), 1.0f), 1e-6f);
        const float f = std::clamp(s.qk_clip / norm, 0.0f, 1.0f);
        for (int c = 0; c < awp::WG; ++c) {
            float x = awp::host::mul_f32(v[c], f);
            if (s.full) x = awp::host::mul_f32(x, *s.mr_host[t].tau);
            qr[c] = x;
        }
    }

    for (int isv = 0; isv < 2; ++isv) {
        const float *xr = isv ? s.Vr : s.Kr;
        const float *dyn = s.full ? (isv ? s.dynV : s.dynK) : nullptr;
        const float *cv = isv ? s.v_conv : s.k_conv;
        const int off = isv ? awp::KD_REQ : 0;
        for (int t = 0; t < s.ntok; ++t) {
            const int sl = slot_perm[static_cast<size_t>(t)];
            const awp::SeqRow &sr = s.mr_host[t];
            const int cslot = s.is_ring9 ? swa9::ring_slot_mod9(sr.pos) : (sr.pos & s.km);
            float *so_base = st_out_pool.data() + static_cast<size_t>(sl) * st_slot_f;
            uint16_t *kc = kc_pool + static_cast<size_t>(sl) * kc_slot_h;
            uint16_t *vc = vc_pool + static_cast<size_t>(sl) * vc_slot_h;
            for (int hh = 0; hh < s.nkvh; ++hh) {
                float win[awp::WG][4], v[awp::WG];
                float tot = 0.0f;
                for (int sg = 0; sg < awp::NSGW; ++sg) {
                    float v2[awp::LN];
                    for (int l = 0; l < awp::LN; ++l) {
                        const int lc = sg * awp::LN + l;
                        const int c = hh * awp::WG + lc;
                        const float *si = sr.st_in + static_cast<size_t>(off + c) * awp::CONV_ST;
                        win[lc][0] = si[0]; win[lc][1] = si[1]; win[lc][2] = si[2];
                        win[lc][3] = xr[static_cast<size_t>(t) * awp::KD_REQ + c];
                        float sm = 0.0f;
                        for (int i = 0; i < 4; ++i) sm = awp::host::mac_f32(sm, win[lc][i], cv[static_cast<size_t>(c) * 4u + i]);
                        if (dyn) {
                            const float *dt = dyn + static_cast<size_t>(t) * s.nkvh * 4u + hh * 4u;
                            for (int lag = 0; lag < 4; ++lag)
                                sm = awp::host::add_f32(sm, awp::host::mul_f32(win[lc][3 - lag], dt[lag]));
                        }
                        v[lc] = awp::host::mul_f32(awp::host::add_f32(win[lc][3], sm), s.kv_scale);
                        v2[l] = awp::host::mul_f32(v[lc], v[lc]);
                    }
                    tot = awp::host::add_f32(tot, awp::host::sg_sum0_host(v2));
                }
                const float f = !isv
                    ? std::clamp(s.qk_clip / awp::host::add_f32(awp::host::mul_f32(std::sqrt(tot), 1.0f), 1e-6f), 0.0f, 1.0f)
                    : (1.0f / std::sqrt(awp::host::add_f32(tot / static_cast<float>(awp::WG), s.eps)));
                for (int lc = 0; lc < awp::WG; ++lc) {
                    const int c = hh * awp::WG + lc;
                    const uint16_t xh = oracle_f32_to_f16_rne(awp::host::mul_f32(v[lc], f));
                    if (isv) vc[static_cast<size_t>(c) * s.vld + cslot] = xh;
                    else kc[static_cast<size_t>(cslot) * awp::KD_REQ + c] = xh;
                    float *so = so_base + static_cast<size_t>(off + c) * awp::CONV_ST;
                    so[0] = win[lc][1]; so[1] = win[lc][2]; so[2] = win[lc][3];
                }
            }
        }
    }

    for (int row = 0; row < nq; ++row) {
        const int t = row / s.nh, hh = row % s.nh;
        float v[awp::LN], v2[awp::LN];
        for (int i = 0; i < awp::LN; ++i) {
            v[i] = awp::host::mul_f32(s.R[static_cast<size_t>(row) * awp::LN + i], s.rel_clip[static_cast<size_t>(hh) * awp::LN + i]);
            v2[i] = awp::host::mul_f32(v[i], v[i]);
        }
        float tot = awp::host::add_f32(0.0f, awp::host::sg_sum0_host(v2));
        for (int k = 1; k < awp::NSGW; ++k) tot = awp::host::add_f32(tot, 0.0f);
        const float norm = awp::host::add_f32(awp::host::mul_f32(std::sqrt(tot), 1.0f), 1e-6f);
        const float f = std::clamp(s.rel_clip_thr / norm, 0.0f, 1.0f);
        float rc[awp::LN];
        for (int i = 0; i < awp::LN; ++i) {
            float x = awp::host::mul_f32(v[i], f);
            if (s.full) x = awp::host::mul_f32(x, *s.mr_host[t].tau);
            rc[i] = x;
            Rc_out[static_cast<size_t>(row) * awp::LN + i] = x;
        }
        for (int dd = 0; dd < nch * awp::WG; ++dd) {
            float acc = 0.0f;
            for (int i = 0; i < awp::LN; ++i)
                acc = awp::host::mac_f32(acc, s.rel_bias[static_cast<size_t>(dd) * awp::LN + i], rc[i]);
            tab_out[static_cast<size_t>(row) * s.ext + dd] = acc;
        }
    }
}

int main() {
    // 1. Independent IEEE-754 binary16 RNE corner & fuzz check (subnormal-to-normal carry 0x387fffff -> 0x0400)
    {
        struct Case { uint32_t in_bits; uint16_t expect; const char *desc; };
        const Case cases[] = {
            {0x00000000u, 0x0000u, "+0.0"},
            {0x80000000u, 0x8000u, "-0.0"},
            {0x33000000u, 0x0000u, "2^-25 tie-to-even -> 0"},
            {0x33000001u, 0x0001u, "2^-25 + 1ulp -> smallest subnormal"},
            {0x33800000u, 0x0001u, "2^-24 exact smallest subnormal"},
            {0x33c00000u, 0x0002u, "1.5*2^-24 tie-to-even -> 2"},
            {0x387fa000u, 0x03feu, "1022.5*2^-24 tie-to-even -> 0x03fe"},
            {0x387fc000u, 0x03ffu, "1023*2^-24 exact max subnormal"},
            {0x387fdfffu, 0x03ffu, "just below 1023.5*2^-24 -> 0x03ff"},
            {0x387fe000u, 0x0400u, "1023.5*2^-24 tie-to-even carry -> min normal 0x0400"},
            {0x387fffffu, 0x0400u, "0x387fffff subnormal-to-normal carry -> 0x0400"},
            {0xb87fffffu, 0x8400u, "-0x387fffff subnormal-to-normal carry -> 0x8400"},
            {0x38800000u, 0x0400u, "2^-14 exact min normal"},
            {0x3f800000u, 0x3c00u, "1.0"},
            {0xbf800000u, 0xbc00u, "-1.0"},
            {0x477fefffu, 0x7bffu, "just below overflow midpoint -> max finite 0x7bff"},
            {0x477ff000u, 0x7c00u, "65520.0 tie-to-even overflow -> +Inf"},
            {0xc77ff000u, 0xfc00u, "-65520.0 tie-to-even overflow -> -Inf"},
            {0x7f800000u, 0x7c00u, "+Inf"},
            {0xff800000u, 0xfc00u, "-Inf"},
            {0x7fc00000u, 0x7e00u, "qNaN"},
        };
        for (const Case &c : cases) {
            const float f = std::bit_cast<float>(c.in_bits);
            const uint16_t got_host = awp::host::f32_to_f16_rne(f);
            const uint16_t got_orc = oracle_f32_to_f16_rne(f);
            check(got_host == c.expect && got_orc == c.expect, c.desc);
            mix_u64(got_host); ++g_words;
        }
        Rng frng(0xF16CA5E1ull);
        bool fuzz_ok = true;
        for (int i = 0; i < 4096; ++i) {
            uint32_t bits = 0u;
            if (i < 1024) bits = 0x32800000u + static_cast<uint32_t>(frng.next() % 0x06800000u);
            else if (i < 2048) bits = 0x47000000u + static_cast<uint32_t>(frng.next() % 0x01000000u);
            else bits = static_cast<uint32_t>(frng.next());
            if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0u) continue;
            const float f = std::bit_cast<float>(bits);
            if (awp::host::f32_to_f16_rne(f) != oracle_f32_to_f16_rne(f)) fuzz_ok = false;
        }
        check(fuzz_ok, "f32_to_f16_rne matches independent binary64 IEEE-754 RNE oracle across 4096 boundary/fuzz values");
    }

    // 2. Exactness sweep for TR16_S2 across {SWA_MASK, SWA_RING9, FULL_LINEAR(km=INT_MAX, k_cap_pos!=vld)} x {M=20, 24, 32}
    Rng rng(0x24020001ull);
    constexpr size_t ST_SLOT_F = awp::PROD_ST_SLOT_F;
    constexpr size_t KV_ST_LEN = awp::KV_ST_SLICE_F;
    constexpr int ALLOC_SLOTS = awp::M_MAX + 2;

    std::vector<int> slot_perm(awp::M_MAX);
    for (int t = 0; t < awp::M_MAX; ++t) slot_perm[static_cast<size_t>(t)] = (t * 7 + 5) % awp::M_MAX;

    std::vector<float> q_clip(static_cast<size_t>(awp::NH_REQ) * awp::WG);
    std::vector<float> k_conv(static_cast<size_t>(awp::KD_REQ) * awp::CONV_W);
    std::vector<float> v_conv(static_cast<size_t>(awp::KD_REQ) * awp::CONV_W);
    std::vector<float> rel_clip(static_cast<size_t>(awp::NH_REQ) * awp::LN);
    std::vector<float> rel_bias(static_cast<size_t>(awp::EXT_REQ) * awp::LN);
    for (float &v : q_clip) v = rng.uniform(0.5f, 1.5f);
    for (float &v : k_conv) v = rng.uniform(-0.3f, 0.3f);
    for (float &v : v_conv) v = rng.uniform(-0.3f, 0.3f);
    for (float &v : rel_clip) v = rng.uniform(0.5f, 1.5f);
    for (float &v : rel_bias) v = rng.uniform(-0.4f, 0.4f);

    const size_t q_alloc = static_cast<size_t>(ALLOC_SLOTS) * awp::NH_REQ * awp::WG;
    const size_t kv_alloc = static_cast<size_t>(awp::M_MAX) * awp::KD_REQ;
    const size_t dyn_alloc = static_cast<size_t>(awp::M_MAX) * awp::NKVH_REQ * awp::CONV_W;
    const size_t r_alloc = static_cast<size_t>(ALLOC_SLOTS) * awp::NH_REQ * awp::LN;
    const size_t tab_alloc = static_cast<size_t>(ALLOC_SLOTS) * awp::NH_REQ * awp::EXT_REQ;

    std::vector<float> Q_init(q_alloc), Kr(kv_alloc), Vr(kv_alloc), dynK(dyn_alloc), dynV(dyn_alloc), R(r_alloc);
    std::vector<float> tau_vals(awp::M_MAX), st_in_pool(static_cast<size_t>(ALLOC_SLOTS) * ST_SLOT_F);
    for (float &v : Q_init) v = rng.uniform(-1.0f, 1.0f);
    for (float &v : Kr) v = rng.uniform(-1.0f, 1.0f);
    for (float &v : Vr) v = rng.uniform(-1.0f, 1.0f);
    for (float &v : dynK) v = rng.uniform(-0.2f, 0.2f);
    for (float &v : dynV) v = rng.uniform(-0.2f, 0.2f);
    for (float &v : R) v = rng.uniform(-1.0f, 1.0f);
    for (float &v : tau_vals) v = rng.uniform(0.8f, 1.4f);
    for (float &v : st_in_pool) v = rng.uniform(-0.5f, 0.5f);

    struct Mode { const char *name; bool full; bool is_ring9; int k_cap_pos; int vld; int km; int tab_live; int pos0; int pos_step; };
    const Mode modes[3] = {
        {"SWA_MASK",    false, false, 256,        256,        255,                              640,  1140, 13},
        {"SWA_RING9",   false, true,  swa9::RING, swa9::RING, 0,                                1024, 1140, 13},
        {"FULL_LINEAR", true,  false, 300,        320,        std::numeric_limits<int>::max(),  1024, 140,  4},
    };

    for (const Mode &md : modes) {
        const size_t kc_slot_h = static_cast<size_t>(md.k_cap_pos) * awp::KD_REQ;
        const size_t vc_slot_h = static_cast<size_t>(md.vld) * awp::KD_REQ;
        AlignedU16 kc_ref(static_cast<size_t>(ALLOC_SLOTS) * kc_slot_h, 64);
        AlignedU16 vc_ref(static_cast<size_t>(ALLOC_SLOTS) * vc_slot_h, 64);
        AlignedU16 kc_cand(static_cast<size_t>(ALLOC_SLOTS) * kc_slot_h, 64);
        AlignedU16 vc_cand(static_cast<size_t>(ALLOC_SLOTS) * vc_slot_h, 64);

        for (int ntok : {20, 24, 32}) {
            std::vector<bool> slot_live(static_cast<size_t>(ALLOC_SLOTS), false);
            std::vector<int> slot_cslot(static_cast<size_t>(ALLOC_SLOTS), -1);
            for (int t = 0; t < ntok; ++t) {
                const int sl = slot_perm[static_cast<size_t>(t)];
                const int pos = md.pos0 + t * md.pos_step;
                slot_live[static_cast<size_t>(sl)] = true;
                slot_cslot[static_cast<size_t>(sl)] = md.is_ring9 ? swa9::ring_slot_mod9(pos) : (pos & md.km);
            }

            std::vector<float> Q_ref = Q_init;
            std::vector<float> Rc_ref(r_alloc, std::bit_cast<float>(0x7FC0A5A5u));
            std::vector<float> tab_ref(tab_alloc, std::bit_cast<float>(0x7FC0A5A5u));
            std::vector<float> st_out_ref(static_cast<size_t>(ALLOC_SLOTS) * ST_SLOT_F, std::bit_cast<float>(0x7FC0A5A5u));
            std::fill(kc_ref.ptr, kc_ref.ptr + kc_ref.n, static_cast<uint16_t>(0x7E01u));
            std::fill(vc_ref.ptr, vc_ref.ptr + vc_ref.n, static_cast<uint16_t>(0x7E01u));

            std::vector<awp::SeqRow> mr_ref(static_cast<size_t>(ntok));
            for (int t = 0; t < ntok; ++t) {
                const size_t sl = static_cast<size_t>(slot_perm[static_cast<size_t>(t)]);
                mr_ref[static_cast<size_t>(t)].st_in = st_in_pool.data() + sl * ST_SLOT_F;
                mr_ref[static_cast<size_t>(t)].st_out = st_out_ref.data() + sl * ST_SLOT_F;
                mr_ref[static_cast<size_t>(t)].Kc = kc_ref.ptr + sl * kc_slot_h;
                mr_ref[static_cast<size_t>(t)].Vc = vc_ref.ptr + sl * vc_slot_h;
                mr_ref[static_cast<size_t>(t)].tau = md.full ? &tau_vals[static_cast<size_t>(t)] : nullptr;
                mr_ref[static_cast<size_t>(t)].pos = md.pos0 + t * md.pos_step;
            }
            awp::Spec base{};
            base.ntok = ntok; base.nh = awp::NH_REQ; base.nkvh = awp::NKVH_REQ; base.hd = awp::WG;
            base.nr = awp::LN; base.ext = awp::EXT_REQ; base.tab_live = md.tab_live;
            base.k_cap_pos = md.k_cap_pos; base.vld = md.vld; base.km = md.km;
            base.full = md.full; base.is_ring9 = md.is_ring9;
            base.qk_clip = 16.0f; base.rel_clip_thr = 8.0f; base.eps = 1e-6f;
            base.kv_scale = 1.0f / std::sqrt(md.full ? 9.0f : 5.0f);
            base.Q = Q_ref.data(); base.q_clip = q_clip.data();
            base.Kr = Kr.data(); base.Vr = Vr.data();
            base.dynK = md.full ? dynK.data() : nullptr; base.dynV = md.full ? dynV.data() : nullptr;
            base.k_conv = k_conv.data(); base.v_conv = v_conv.data();
            base.R = R.data(); base.Rc = Rc_ref.data();
            base.rel_clip = rel_clip.data(); base.rel_bias = rel_bias.data(); base.tab = tab_ref.data();
            base.mr = mr_ref.data(); base.mr_host = mr_ref.data(); base.mr_count = mr_ref.size();
            base.q_floats = q_alloc; base.q_clip_floats = q_clip.size();
            base.kr_floats = Kr.size(); base.vr_floats = Vr.size();
            base.dynk_floats = md.full ? dynK.size() : 0; base.dynv_floats = md.full ? dynV.size() : 0;
            base.k_conv_floats = k_conv.size(); base.v_conv_floats = v_conv.size();
            base.r_floats = R.size(); base.rc_floats = Rc_ref.size();
            base.rel_clip_floats = rel_clip.size(); base.rel_bias_floats = rel_bias.size();
            base.tab_floats = tab_ref.size(); base.st_slot_floats = ST_SLOT_F;
            base.k_slot_halves = kc_slot_h; base.v_slot_halves = vc_slot_h;

            ref_attn_prep(base, Q_ref, Rc_ref, tab_ref, st_out_ref, kc_ref.ptr, vc_ref.ptr, slot_perm, ST_SLOT_F, kc_slot_h, vc_slot_h);

            const int live_dist = ink::bias_segs(awp::EXT_REQ, md.tab_live, awp::WG) * awp::WG;
            const size_t live_q = static_cast<size_t>(ntok) * awp::NH_REQ * awp::WG;
            const size_t live_rc = static_cast<size_t>(ntok) * awp::NH_REQ * awp::LN;

            constexpr uint32_t su32 = 0x7FC0C101u;
            const float sent = std::bit_cast<float>(su32);
            constexpr uint16_t su16 = 0x7E11u;

            std::vector<float> Q_c = Q_init;
            for (size_t i = live_q; i < q_alloc; ++i) Q_c[i] = sent;
            std::vector<float> Rc_c(r_alloc, sent);
            std::vector<float> tab_c(tab_alloc, sent);
            std::vector<float> st_out_c(static_cast<size_t>(ALLOC_SLOTS) * ST_SLOT_F, sent);
            std::fill(kc_cand.ptr, kc_cand.ptr + kc_cand.n, su16);
            std::fill(vc_cand.ptr, vc_cand.ptr + vc_cand.n, su16);

            std::vector<awp::SeqRow> mr_c = mr_ref;
            for (int t = 0; t < ntok; ++t) {
                const size_t sl = static_cast<size_t>(slot_perm[static_cast<size_t>(t)]);
                mr_c[static_cast<size_t>(t)].st_out = st_out_c.data() + sl * ST_SLOT_F;
                mr_c[static_cast<size_t>(t)].Kc = kc_cand.ptr + sl * kc_slot_h;
                mr_c[static_cast<size_t>(t)].Vc = vc_cand.ptr + sl * vc_slot_h;
            }
            awp::Spec sp = base;
            sp.Q = Q_c.data(); sp.Rc = Rc_c.data(); sp.tab = tab_c.data();
            sp.mr = mr_c.data(); sp.mr_host = mr_c.data();

            const awp::Plan plan = awp::Plan::make(sp);
            awp::host::eval_host<0>(plan);

            size_t diffs = 0, guard_diffs = 0;
            if (std::memcmp(Q_c.data(), Q_ref.data(), live_q * sizeof(float)) != 0) ++diffs;
            if (std::memcmp(Rc_c.data(), Rc_ref.data(), live_rc * sizeof(float)) != 0) ++diffs;
            for (size_t i = live_q; i < q_alloc; ++i) if (std::bit_cast<uint32_t>(Q_c[i]) != su32) ++guard_diffs;
            for (size_t i = live_rc; i < r_alloc; ++i) if (std::bit_cast<uint32_t>(Rc_c[i]) != su32) ++guard_diffs;
            for (int row = 0; row < ntok * awp::NH_REQ; ++row) {
                const size_t base_t = static_cast<size_t>(row) * awp::EXT_REQ;
                for (int dd = 0; dd < live_dist; ++dd) {
                    const uint32_t bc = std::bit_cast<uint32_t>(tab_c[base_t + dd]);
                    const uint32_t br = std::bit_cast<uint32_t>(tab_ref[base_t + dd]);
                    if (bc != br) ++diffs;
                    if (dd < 16) { mix_u64(bc); ++g_words; }
                }
                for (int dd = live_dist; dd < awp::EXT_REQ; ++dd)
                    if (std::bit_cast<uint32_t>(tab_c[base_t + dd]) != su32) ++guard_diffs;
            }
            for (size_t i = static_cast<size_t>(ntok * awp::NH_REQ) * awp::EXT_REQ; i < tab_alloc; ++i)
                if (std::bit_cast<uint32_t>(tab_c[i]) != su32) ++guard_diffs;

            for (int sl = 0; sl < ALLOC_SLOTS; ++sl) {
                const float *sc = st_out_c.data() + static_cast<size_t>(sl) * ST_SLOT_F;
                const float *sr = st_out_ref.data() + static_cast<size_t>(sl) * ST_SLOT_F;
                const uint16_t *k_c = kc_cand.ptr + static_cast<size_t>(sl) * kc_slot_h;
                const uint16_t *k_r = kc_ref.ptr + static_cast<size_t>(sl) * kc_slot_h;
                const uint16_t *v_c = vc_cand.ptr + static_cast<size_t>(sl) * vc_slot_h;
                const uint16_t *v_r = vc_ref.ptr + static_cast<size_t>(sl) * vc_slot_h;
                if (!slot_live[static_cast<size_t>(sl)]) {
                    for (size_t i = 0; i < ST_SLOT_F; ++i)
                        if (std::bit_cast<uint32_t>(sc[i]) != su32) ++guard_diffs;
                    for (size_t i = 0; i < kc_slot_h; ++i) if (k_c[i] != su16) ++guard_diffs;
                    for (size_t i = 0; i < vc_slot_h; ++i) if (v_c[i] != su16) ++guard_diffs;
                } else {
                    if (std::memcmp(sc, sr, KV_ST_LEN * sizeof(float)) != 0) ++diffs;
                    for (size_t i = KV_ST_LEN; i < ST_SLOT_F; ++i)
                        if (std::bit_cast<uint32_t>(sc[i]) != su32) ++guard_diffs;
                    const int cslot = slot_cslot[static_cast<size_t>(sl)];
                    for (int p = 0; p < md.k_cap_pos; ++p) {
                        const size_t off = static_cast<size_t>(p) * awp::KD_REQ;
                        if (p == cslot) {
                            if (std::memcmp(k_c + off, k_r + off, awp::KD_REQ * sizeof(uint16_t)) != 0) ++diffs;
                        } else {
                            for (int c = 0; c < awp::KD_REQ; ++c)
                                if (k_c[off + c] != su16) ++guard_diffs;
                        }
                    }
                    for (int c = 0; c < awp::KD_REQ; ++c) {
                        const size_t row_off = static_cast<size_t>(c) * md.vld;
                        for (int p = 0; p < md.vld; ++p) {
                            if (p == cslot) {
                                if (v_c[row_off + p] != v_r[row_off + p]) ++diffs;
                            } else {
                                if (v_c[row_off + p] != su16) ++guard_diffs;
                            }
                        }
                    }
                    mix_u64(k_c[static_cast<size_t>(cslot) * awp::KD_REQ]); ++g_words;
                    mix_u64(v_c[cslot]); ++g_words;
                }
            }
            check(diffs == 0, "wide_attn_prep TR16_S2 exact parity (Q + Rc + tab + st_out + full Kc + full Vc)");
            check(guard_diffs == 0, "wide_attn_prep TR16_S2 guards untouched (tails, live_dist suffix, FFN state suffix, all untouched Kc/Vc halfwords)");

            if (md.full && ntok == 24) {
                for (int mut : {1, 2, 3}) {
                    Q_c = Q_init;
                    std::fill(tab_c.begin(), tab_c.end(), sent);
                    std::fill(st_out_c.begin(), st_out_c.end(), sent);
                    if (mut == 1) awp::host::eval_host<1>(plan);
                    else if (mut == 2) awp::host::eval_host<2>(plan);
                    else awp::host::eval_host<3>(plan);
                    const size_t sl0 = static_cast<size_t>(slot_perm[0]);
                    bool changed = std::memcmp(tab_c.data(), tab_ref.data(), static_cast<size_t>(ntok * awp::NH_REQ) * awp::EXT_REQ * sizeof(float)) != 0 ||
                                   std::memcmp(Q_c.data(), Q_ref.data(), live_q * sizeof(float)) != 0 ||
                                   std::memcmp(st_out_c.data() + sl0 * ST_SLOT_F, st_out_ref.data() + sl0 * ST_SLOT_F, KV_ST_LEN * sizeof(float)) != 0;
                    check(changed, "wide_attn_prep mutant caught");
                }
            }
        }
    }

    // 3. Negative Plan validation tests
    {
        const int k_cap = 300, vld = 320;
        const size_t kc_slot_h = static_cast<size_t>(k_cap) * awp::KD_REQ;
        const size_t vc_slot_h = static_cast<size_t>(vld) * awp::KD_REQ;
        AlignedU16 kc(24u * kc_slot_h, 64), vc(24u * vc_slot_h, 64);
        std::vector<float> st_out(24u * ST_SLOT_F, 0.0f), Q_n = Q_init, Rc_n(r_alloc, 0.0f), tab_n(tab_alloc, 0.0f);
        std::vector<awp::SeqRow> mr(24);
        for (int t = 0; t < 24; ++t) {
            mr[static_cast<size_t>(t)].st_in = st_in_pool.data() + static_cast<size_t>(t) * ST_SLOT_F;
            mr[static_cast<size_t>(t)].st_out = st_out.data() + static_cast<size_t>(t) * ST_SLOT_F;
            mr[static_cast<size_t>(t)].Kc = kc.ptr + static_cast<size_t>(t) * kc_slot_h;
            mr[static_cast<size_t>(t)].Vc = vc.ptr + static_cast<size_t>(t) * vc_slot_h;
            mr[static_cast<size_t>(t)].tau = &tau_vals[static_cast<size_t>(t)];
            mr[static_cast<size_t>(t)].pos = 100 + t;
        }
        awp::Spec sp{};
        sp.ntok = 24; sp.nh = awp::NH_REQ; sp.nkvh = awp::NKVH_REQ; sp.hd = awp::WG;
        sp.nr = awp::LN; sp.ext = awp::EXT_REQ; sp.tab_live = 1024;
        sp.k_cap_pos = k_cap; sp.vld = vld; sp.km = std::numeric_limits<int>::max();
        sp.full = true; sp.is_ring9 = false;
        sp.qk_clip = 16.0f; sp.rel_clip_thr = 8.0f; sp.eps = 1e-6f; sp.kv_scale = 1.0f / 3.0f;
        sp.Q = Q_n.data(); sp.q_clip = q_clip.data(); sp.Kr = Kr.data(); sp.Vr = Vr.data();
        sp.dynK = dynK.data(); sp.dynV = dynV.data(); sp.k_conv = k_conv.data(); sp.v_conv = v_conv.data();
        sp.R = R.data(); sp.Rc = Rc_n.data(); sp.rel_clip = rel_clip.data(); sp.rel_bias = rel_bias.data();
        sp.tab = tab_n.data(); sp.mr = mr.data(); sp.mr_host = mr.data(); sp.mr_count = 24;
        sp.q_floats = q_alloc; sp.q_clip_floats = q_clip.size(); sp.kr_floats = Kr.size(); sp.vr_floats = Vr.size();
        sp.dynk_floats = dynK.size(); sp.dynv_floats = dynV.size(); sp.k_conv_floats = k_conv.size(); sp.v_conv_floats = v_conv.size();
        sp.r_floats = R.size(); sp.rc_floats = Rc_n.size(); sp.rel_clip_floats = rel_clip.size(); sp.rel_bias_floats = rel_bias.size();
        sp.tab_floats = tab_n.size(); sp.st_slot_floats = ST_SLOT_F; sp.k_slot_halves = kc_slot_h; sp.v_slot_halves = vc_slot_h;

        check(awp::Plan::make(sp).valid(), "valid linear full-attention TR16_S2 baseline Plan (km=INT_MAX, k_cap_pos=300, vld=320)");
        { auto b = sp; b.ntok = 19; must_throw([&] { (void)awp::Plan::make(b); }, "reject ntok < 20"); }
        { auto b = sp; b.ntok = 33; must_throw([&] { (void)awp::Plan::make(b); }, "reject ntok > 32"); }
        { auto b = sp; b.is_ring9 = true; b.k_cap_pos = swa9::RING; b.vld = swa9::RING; b.km = 0; must_throw([&] { (void)awp::Plan::make(b); }, "reject ring9 on full layer"); }
        { auto b = sp; b.dynK = nullptr; must_throw([&] { (void)awp::Plan::make(b); }, "reject null dynK on full layer"); }
        { auto b = sp; b.mr_host = nullptr; must_throw([&] { (void)awp::Plan::make(b); }, "reject null mr_host"); }
        { auto m = mr; m[2].tau = nullptr; auto b = sp; b.mr_host = m.data(); must_throw([&] { (void)awp::Plan::make(b); }, "reject null tau on full layer"); }
        { auto m = mr; m[2].Kc = m[1].Kc; auto b = sp; b.mr_host = m.data(); must_throw([&] { (void)awp::Plan::make(b); }, "reject duplicate Kc slots"); }
        { auto m = mr; m[2].st_out = m[1].st_out; auto b = sp; b.mr_host = m.data(); must_throw([&] { (void)awp::Plan::make(b); }, "reject duplicate st_out slots"); }
        { auto b = sp; b.st_slot_floats = KV_ST_LEN; must_throw([&] { (void)awp::Plan::make(b); }, "reject st_slot_floats = 6144 (< production conv_n 19968)"); }
        { auto m = mr; m[2].st_out = st_in_pool.data() + 3u * ST_SLOT_F + KV_ST_LEN; auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)awp::Plan::make(b); }, "reject shifted st_out = st_in + 6144 overlapping live st_in FFN suffix"); }
        { auto m = mr; m[2].st_out = reinterpret_cast<float *>(m[5].Kc); auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)awp::Plan::make(b); }, "reject st_out[2] overlapping another row's Kc[5]"); }
        { auto m = mr; m[2].st_out = reinterpret_cast<float *>(m[5].Vc); auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)awp::Plan::make(b); }, "reject st_out[2] overlapping another row's Vc[5]"); }
        { auto m = mr; m[4].pos = k_cap; auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)awp::Plan::make(b); }, "reject linear km=INT_MAX pos >= k_cap_pos"); }
        { AlignedU16 kc_big(24u * static_cast<size_t>(352) * awp::KD_REQ, 64);
          auto m = mr;
          for (int t = 0; t < 24; ++t) m[static_cast<size_t>(t)].Kc = kc_big.ptr + static_cast<size_t>(t) * 352u * awp::KD_REQ;
          m[4].pos = vld;
          auto b = sp; b.k_cap_pos = 352; b.k_slot_halves = 352u * awp::KD_REQ; b.mr_host = m.data();
          must_throw([&] { (void)awp::Plan::make(b); }, "reject linear km=INT_MAX pos >= vld even when pos < k_cap_pos"); }
    }

#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "fma";
#endif
    std::printf("test_wide_attn_prep (%s): checks=%llu words=%llu digest=%016llx fails=%llu\n",
                mode, (unsigned long long)g_checks, (unsigned long long)g_words,
                (unsigned long long)g_digest, (unsigned long long)g_fails);
    return g_fails == 0 ? 0 : 1;
}
