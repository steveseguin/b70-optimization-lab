#define INK_XWT_HOST_ONLY 1
#include "../src/wide_ej_tail.hpp"
#undef INK_XWT_HOST_ONLY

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

namespace xwt = ink::xwt;
namespace xdw = ink::xdw;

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

struct AlignedU8 {
    std::vector<uint8_t> raw;
    uint8_t *ptr = nullptr;
    explicit AlignedU8(size_t n, size_t a = 64) : raw(n + a, 0) {
        ptr = reinterpret_cast<uint8_t *>((reinterpret_cast<uintptr_t>(raw.data()) + a - 1u) & ~(a - 1u));
    }
};
struct AlignedU16 {
    std::vector<uint16_t> raw;
    uint16_t *ptr = nullptr;
    explicit AlignedU16(size_t n, size_t a = 64) : raw(n + a / 2u, 0) {
        ptr = reinterpret_cast<uint16_t *>((reinterpret_cast<uintptr_t>(raw.data()) + a - 1u) & ~(a - 1u));
    }
};
struct AlignedF32 {
    std::vector<float> raw;
    float *ptr = nullptr;
    size_t n = 0;
    explicit AlignedF32(size_t n_, size_t a = 64) : raw(n_ + a / 4u, 0.0f), n(n_) {
        ptr = reinterpret_cast<float *>((reinterpret_cast<uintptr_t>(raw.data()) + a - 1u) & ~(a - 1u));
    }
};

static uint16_t f32_to_bf16_rne(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static uint16_t f32_to_f16_simple(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

// Independent 2-stage reference: WideBody<Q8> -> ob[mst, ROWS] + verbatim fz::attn_tail(mr)
static void ref_two_stage(const xwt::Spec &s, std::vector<float> &attn_ref, std::vector<float> &ffn_ref,
                          std::vector<std::vector<float>> &st_out_ref) {
    const int mp = s.mp;
    const size_t ps = xdw::pe_part(mp, xwt::COLS);
    std::vector<float> ob(static_cast<size_t>(s.mst) * xwt::ROWS, 0.0f);

    // Stage 1: Q8E matrix product -> ob
    for (int r16 = 0; r16 < xwt::NRB; ++r16) {
        for (int tk = 0; tk < s.mst; ++tk) {
            const int tt = tk >> 3, t = tk & 7;
            for (int r = 0; r < 16; ++r) {
                float tot = 0.0f;
                for (int gi = 0; gi < xwt::NG; ++gi) {
                    const uint8_t *wp = s.W + xdw::unit_off(xdw::WK_Q8, r16, xwt::NG, gi);
                    const uint16_t *pg = s.P + xdw::pe_group(mp, gi);
                    uint16_t sh[128];
                    std::memcpy(sh, wp + xdw::q8_scale(0), sizeof(sh));
                    float gsum = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        int8_t cb[512];
                        std::memcpy(cb, wp + xdw::code_block(j), sizeof(cb));
                        const uint16_t *pa = pg + xdw::pe_tile(mp, j, 0, tt);
                        const uint16_t *pb = pg + xdw::pe_tile(mp, j, 1, tt);
                        float c = 0.0f;
                        for (int part = 0; part < 3; ++part) {
                            const uint16_t *ap = pa + static_cast<size_t>(part) * ps + static_cast<size_t>(t) * 16u;
                            for (int kk = 0; kk < 8; ++kk) {
                                const int o0 = xdw::pair_off(0, kk);
                                c = std::fma(xwt::host::bf16_to_f32(ap[2 * kk]), static_cast<float>(cb[o0 + 4 * r]), c);
                                c = std::fma(xwt::host::bf16_to_f32(ap[2 * kk + 1]), static_cast<float>(cb[o0 + 1 + 4 * r]), c);
                            }
                        }
                        for (int part = 0; part < 3; ++part) {
                            const uint16_t *bp = pb + static_cast<size_t>(part) * ps + static_cast<size_t>(t) * 16u;
                            for (int kk = 0; kk < 8; ++kk) {
                                const int o1 = xdw::pair_off(1, kk);
                                c = std::fma(xwt::host::bf16_to_f32(bp[2 * kk]), static_cast<float>(cb[o1 + 4 * r]), c);
                                c = std::fma(xwt::host::bf16_to_f32(bp[2 * kk + 1]), static_cast<float>(cb[o1 + 1 + 4 * r]), c);
                            }
                        }
                        gsum = std::fma(xwt::host::f16_to_f32(sh[16 * j + r]), c, gsum);
                    }
                    tot = xwt::host::add_f32(tot, gsum);
                }
                ob[static_cast<size_t>(tk) * xwt::ROWS + static_cast<size_t>(r16 * 16 + r)] = tot;
            }
        }
    }

    // Stage 2: verbatim fz::attn_tail(mr)
    for (int tk = 0; tk < s.mst; ++tk) {
        for (int c = 0; c < xwt::ROWS; ++c) {
            const float *si = s.mr[tk].st_in + static_cast<size_t>(s.off + c) * 3u;
            const float win[4] = {si[0], si[1], si[2], ob[static_cast<size_t>(tk) * xwt::ROWS + c]};
            float sm = 0.0f;
            for (int i = 0; i < 4; ++i) sm = xwt::host::mac_f32(sm, win[i], s.cw[static_cast<size_t>(c) * 4u + i]);
            const float o = xwt::host::mul_f32(xwt::host::add_f32(win[3], sm), s.scale);
            const size_t idx = static_cast<size_t>(tk) * xwt::ROWS + c;
            attn_ref[idx] = o;
            if (s.inpSA) ffn_ref[idx] = xwt::host::add_f32(s.inpSA[idx], o);
            for (int k = 0; k < 3; ++k) st_out_ref[tk][static_cast<size_t>(s.off + c) * 3u + k] = win[1 + k];
        }
    }
}

int main() {
    Rng rng(0x23030001ull);
    AlignedU8 W(xwt::W_BYTES_Q8, 64);
    for (int r16 = 0; r16 < xwt::NRB; ++r16) {
        for (int gi = 0; gi < xwt::NG; ++gi) {
            uint8_t *wp = W.ptr + xdw::unit_off(xdw::WK_Q8, r16, xwt::NG, gi);
            for (size_t i = 0; i < 8u * 512u; ++i)
                wp[i] = static_cast<uint8_t>(static_cast<int8_t>((rng.next() % 17u) - 8));
            uint16_t sh[128];
            for (int i = 0; i < 128; ++i) sh[i] = f32_to_f16_simple(rng.uniform(-0.15f, 0.15f));
            std::memcpy(wp + xdw::q8_scale(0), sh, sizeof(sh));
        }
    }

    AlignedF32 cw(static_cast<size_t>(xwt::ROWS) * 4u, 64);
    for (size_t i = 0; i < cw.n; ++i) cw.ptr[i] = rng.uniform(-0.4f, 0.4f);

    const float scale = 1.0f / std::sqrt(5.0f);
    const int off = 32; // prefix channels (K/V conv state); full state slot also includes trailing E FFN conv channels
    const size_t st_elems = static_cast<size_t>(off + 2 * xwt::ROWS) * 3u; // [0, off*3) prefix | [off*3, (off+E)*3) attn | [(off+E)*3, (off+2E)*3) FFN suffix
    const int st_slots = xwt::M_MAX + 2; // 34 slots so 2 guard slots exist even at M = 32
    const uint32_t SENT_REF_U32 = 0x7FC0A55Au;
    const uint32_t SENT_RES_U32 = 0x7FC0CA11u;
    const uint32_t SENT_NORES_U32 = 0x7FC0CA22u;

    // Non-trivial permutation on [0, 32) so sequence slots are exercised out-of-order while slots 32..33 stay guards
    std::array<int, xwt::M_MAX> slot_perm{};
    for (int t = 0; t < xwt::M_MAX; ++t) slot_perm[static_cast<size_t>(t)] = (t * 7 + 5) % xwt::M_MAX;

    // Test both MP=16 (mst=9, 16) and MP=32 (mst=17, 32), both inpSA != nullptr and inpSA == nullptr
    for (int mst : {9, 16, 17, 32}) {
        const int mp = xwt::mp_for(mst);
        AlignedU16 P(xwt::pe_need_u16(mp), 64);
        for (size_t i = 0; i < xwt::pe_need_u16(mp); ++i)
            P.ptr[i] = f32_to_bf16_rne(rng.uniform(-0.5f, 0.5f));

        AlignedF32 inpSA(static_cast<size_t>(xwt::M_MAX + 2) * xwt::ROWS, 64);
        for (size_t i = 0; i < inpSA.n; ++i) inpSA.ptr[i] = rng.uniform(-1.0f, 1.0f);

        std::vector<float> st_in_pool(static_cast<size_t>(st_slots) * st_elems);
        for (float &v : st_in_pool) v = rng.uniform(-0.5f, 0.5f);

        for (bool has_res : {true, false}) {
            const uint32_t su32 = has_res ? SENT_RES_U32 : SENT_NORES_U32;
            const float sent = std::bit_cast<float>(su32);
            const float sent_ref = std::bit_cast<float>(SENT_REF_U32);

            std::vector<float> st_out_pool(static_cast<size_t>(st_slots) * st_elems, sent);
            std::vector<std::vector<float>> st_out_ref(static_cast<size_t>(mst), std::vector<float>(st_elems, sent_ref));
            std::vector<xwt::SeqRow> mr(static_cast<size_t>(mst));
            std::vector<bool> slot_live(static_cast<size_t>(st_slots), false);
            for (int tk = 0; tk < mst; ++tk) {
                const int sl = slot_perm[static_cast<size_t>(tk)];
                slot_live[static_cast<size_t>(sl)] = true;
                mr[static_cast<size_t>(tk)].st_in = st_in_pool.data() + static_cast<size_t>(sl) * st_elems;
                mr[static_cast<size_t>(tk)].st_out = st_out_pool.data() + static_cast<size_t>(sl) * st_elems;
            }

            // Retain 2 guard token rows even at M = 32
            const size_t out_alloc = static_cast<size_t>(xwt::M_MAX + 2) * xwt::ROWS;
            AlignedF32 attn_cand(out_alloc, 64);
            AlignedF32 ffn_cand(out_alloc, 64);
            std::fill(attn_cand.ptr, attn_cand.ptr + attn_cand.n, sent);
            std::fill(ffn_cand.ptr, ffn_cand.ptr + ffn_cand.n, sent);

            xwt::Spec sp{};
            sp.W = W.ptr; sp.w_bytes = xwt::W_BYTES_Q8;
            sp.rows = xwt::ROWS; sp.cols = xwt::COLS;
            sp.kind = xwt::KIND_Q8_0E; sp.gtype = xwt::TYPE_Q8_0;
            sp.P = P.ptr; sp.p_u16 = xwt::pe_need_u16(mp);
            sp.cw = cw.ptr; sp.cw_floats = cw.n;
            sp.mr = mr.data(); sp.mr_host = mr.data(); sp.mr_count = mr.size();
            sp.st_slot_floats = st_elems;
            sp.off = off; sp.scale = scale;
            sp.attn_out = attn_cand.ptr; sp.attn_out_floats = attn_cand.n;
            sp.inpSA = has_res ? inpSA.ptr : nullptr; sp.inpSA_floats = has_res ? inpSA.n : 0;
            sp.ffn_inp = has_res ? ffn_cand.ptr : nullptr; sp.ffn_inp_floats = has_res ? ffn_cand.n : 0;
            sp.mst = mst; sp.mp = mp;

            const xwt::Plan plan = xwt::Plan::make(sp);
            xwt::host::eval_host<0>(plan);

            std::vector<float> attn_ref(static_cast<size_t>(mst) * xwt::ROWS, sent_ref);
            std::vector<float> ffn_ref(static_cast<size_t>(mst) * xwt::ROWS, sent_ref);
            ref_two_stage(sp, attn_ref, ffn_ref, st_out_ref);

            size_t diffs = 0, guard_diffs = 0, state_diffs = 0;
            const size_t live_n = static_cast<size_t>(mst) * xwt::ROWS;
            for (size_t i = 0; i < live_n; ++i) {
                const uint32_t bc = std::bit_cast<uint32_t>(attn_cand.ptr[i]);
                const uint32_t br = std::bit_cast<uint32_t>(attn_ref[i]);
                if (bc != br) ++diffs;
                mix_u64(bc); ++g_words;
                if (has_res) {
                    const uint32_t fc = std::bit_cast<uint32_t>(ffn_cand.ptr[i]);
                    const uint32_t fr = std::bit_cast<uint32_t>(ffn_ref[i]);
                    if (fc != fr) ++diffs;
                    mix_u64(fc); ++g_words;
                } else {
                    if (std::bit_cast<uint32_t>(ffn_cand.ptr[i]) != su32) ++guard_diffs;
                }
            }
            for (size_t i = live_n; i < out_alloc; ++i) {
                if (std::bit_cast<uint32_t>(attn_cand.ptr[i]) != su32) ++guard_diffs;
                if (std::bit_cast<uint32_t>(ffn_cand.ptr[i]) != su32) ++guard_diffs;
            }
            const size_t ch_off = static_cast<size_t>(off) * 3u;
            const size_t ch_len = static_cast<size_t>(xwt::ROWS) * 3u;
            for (int tk = 0; tk < mst; ++tk) {
                const int sl = slot_perm[static_cast<size_t>(tk)];
                const float *got = st_out_pool.data() + static_cast<size_t>(sl) * st_elems;
                const float *exp = st_out_ref[static_cast<size_t>(tk)].data();
                if (std::memcmp(got + ch_off, exp + ch_off, ch_len * sizeof(float)) != 0) ++state_diffs;
                for (size_t i = 0; i < ch_off; ++i)
                    if (std::bit_cast<uint32_t>(got[i]) != su32) ++guard_diffs;
                for (size_t i = ch_off + ch_len; i < st_elems; ++i)
                    if (std::bit_cast<uint32_t>(got[i]) != su32) ++guard_diffs;
            }
            for (int sl = 0; sl < st_slots; ++sl) {
                if (slot_live[static_cast<size_t>(sl)]) continue;
                const float *got = st_out_pool.data() + static_cast<size_t>(sl) * st_elems;
                for (size_t i = 0; i < st_elems; ++i)
                    if (std::bit_cast<uint32_t>(got[i]) != su32) ++guard_diffs;
            }
            check(diffs == 0, "wide_ej_tail exact parity (attn_out + ffn_inp)");
            check(state_diffs == 0, "wide_ej_tail exact SeqRow st_out slice parity");
            check(guard_diffs == 0, "wide_ej_tail guards untouched (attn_out/ffn_inp tails, disabled ffn, state prefix/suffix/unused slots)");

            // Mutation tests at mst == 17, has_res == true
            if (mst == 17 && has_res) {
                for (int mut : {1, 2, 3}) {
                    std::fill(attn_cand.ptr, attn_cand.ptr + attn_cand.n, sent);
                    std::fill(ffn_cand.ptr, ffn_cand.ptr + ffn_cand.n, sent);
                    std::fill(st_out_pool.begin(), st_out_pool.end(), sent);
                    if (mut == 1) xwt::host::eval_host<1>(plan);
                    else if (mut == 2) xwt::host::eval_host<2>(plan);
                    else xwt::host::eval_host<3>(plan);
                    const int sl0 = slot_perm[0];
                    const float *got0 = st_out_pool.data() + static_cast<size_t>(sl0) * st_elems;
                    bool changed = std::memcmp(attn_cand.ptr, attn_ref.data(), live_n * sizeof(float)) != 0 ||
                                   std::memcmp(got0 + ch_off, st_out_ref[0].data() + ch_off, ch_len * sizeof(float)) != 0;
                    check(changed, "wide_ej_tail mutant caught");
                }
            }
        }
    }

    // Negative Plan validation tests (positive baseline uses REAL distinct SeqRow state spans & verified K_Q8_0E tag)
    {
        AlignedU16 P16(xwt::pe_need_u16(16), 64);
        AlignedF32 out(16u * xwt::ROWS, 64), res(16u * xwt::ROWS, 64), ffn(16u * xwt::ROWS, 64);
        const int neg_off = 2048;
        const size_t neg_slot_f = static_cast<size_t>(neg_off + 2 * xwt::ROWS) * 3u;
        std::vector<float> neg_st_in(16u * neg_slot_f, 0.0f);
        std::vector<float> neg_st_out(16u * neg_slot_f, 0.0f);
        std::vector<xwt::SeqRow> mr(16);
        for (int tk = 0; tk < 16; ++tk) {
            mr[static_cast<size_t>(tk)].st_in = neg_st_in.data() + static_cast<size_t>(tk) * neg_slot_f;
            mr[static_cast<size_t>(tk)].st_out = neg_st_out.data() + static_cast<size_t>(tk) * neg_slot_f;
        }
        xwt::Spec sp{};
        sp.W = W.ptr; sp.w_bytes = xwt::W_BYTES_Q8;
        sp.rows = xwt::ROWS; sp.cols = xwt::COLS;
        sp.kind = xwt::KIND_Q8_0E; sp.gtype = xwt::TYPE_Q8_0;
        sp.P = P16.ptr; sp.p_u16 = xwt::pe_need_u16(16);
        sp.cw = cw.ptr; sp.cw_floats = cw.n;
        sp.mr = mr.data(); sp.mr_host = mr.data(); sp.mr_count = mr.size();
        sp.st_slot_floats = neg_slot_f;
        sp.off = neg_off; sp.scale = scale;
        sp.attn_out = out.ptr; sp.attn_out_floats = out.n;
        sp.inpSA = res.ptr; sp.inpSA_floats = res.n;
        sp.ffn_inp = ffn.ptr; sp.ffn_inp_floats = ffn.n;
        sp.mst = 16; sp.mp = 16;

        check(xwt::Plan::make(sp).valid(), "valid baseline Plan (real SeqRow spans + K_Q8_0E)");
        { auto b = sp; b.mst = 8; b.mp = 16; must_throw([&] { (void)xwt::Plan::make(b); }, "reject mst < 9"); }
        { auto b = sp; b.mst = 33; b.mp = 32; must_throw([&] { (void)xwt::Plan::make(b); }, "reject mst > 32"); }
        { auto b = sp; b.mp = 32; must_throw([&] { (void)xwt::Plan::make(b); }, "reject wrong mp for mst=16"); }
        { auto b = sp; b.kind = 0; must_throw([&] { (void)xwt::Plan::make(b); }, "reject raw K_RAW view (not K_Q8_0E)"); }
        { auto b = sp; b.kind = 1; must_throw([&] { (void)xwt::Plan::make(b); }, "reject planar K_Q8_0P view (not K_Q8_0E)"); }
        { auto b = sp; b.gtype = 0; must_throw([&] { (void)xwt::Plan::make(b); }, "reject non-G_Q8_0 tensor type"); }
        { auto b = sp; b.rows = 1024; must_throw([&] { (void)xwt::Plan::make(b); }, "reject wrong rows"); }
        { auto b = sp; b.cols = 2048; must_throw([&] { (void)xwt::Plan::make(b); }, "reject wrong cols"); }
        { auto b = sp; b.W = W.ptr + 4; must_throw([&] { (void)xwt::Plan::make(b); }, "reject misaligned W"); }
        { auto b = sp; b.w_bytes = xwt::W_BYTES_Q8 - 1; must_throw([&] { (void)xwt::Plan::make(b); }, "reject short W"); }
        { auto b = sp; b.p_u16 = xwt::pe_need_u16(16) - 1; must_throw([&] { (void)xwt::Plan::make(b); }, "reject short P"); }
        { auto b = sp; b.cw_floats = xwt::ROWS * 4u - 1u; must_throw([&] { (void)xwt::Plan::make(b); }, "reject short cw"); }
        { auto b = sp; b.mr_count = 15; must_throw([&] { (void)xwt::Plan::make(b); }, "reject short mr"); }
        { auto b = sp; b.mr_host = nullptr; must_throw([&] { (void)xwt::Plan::make(b); }, "reject null mr_host"); }
        { auto b = sp; b.st_slot_floats = static_cast<size_t>(neg_off + xwt::ROWS) * 3u - 1u;
          must_throw([&] { (void)xwt::Plan::make(b); }, "reject undersized st_slot_floats"); }
        { auto m = mr; m[3].st_in = nullptr; auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)xwt::Plan::make(b); }, "reject null SeqRow st_in"); }
        { auto m = mr; m[3].st_out = nullptr; auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)xwt::Plan::make(b); }, "reject null SeqRow st_out"); }
        { auto m = mr;
          m[2].st_out = reinterpret_cast<float *>(reinterpret_cast<uintptr_t>(m[2].st_out) + 1u);
          auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)xwt::Plan::make(b); }, "reject misaligned SeqRow st_out"); }
        { auto m = mr; m[5].st_out = m[2].st_out; auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)xwt::Plan::make(b); }, "reject duplicate participating st_out slots"); }
        { auto m = mr; m[5].st_in = m[2].st_in; auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)xwt::Plan::make(b); }, "reject duplicate participating st_in slots"); }
        { auto m = mr; m[4].st_out = neg_st_in.data() + static_cast<size_t>(7) * neg_slot_f;
          auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)xwt::Plan::make(b); }, "reject st_out slice overlapping live st_in slice"); }
        { auto m = mr;
          m[4].st_out = neg_st_in.data() + static_cast<size_t>(7) * neg_slot_f + static_cast<size_t>(3 * xwt::ROWS);
          auto b = sp; b.mr_host = m.data();
          must_throw([&] { (void)xwt::Plan::make(b); }, "reject shifted st_out = st_in + 3*E overlapping live st_in FFN suffix"); }
        { auto m = mr;
          AlignedF32 big(neg_slot_f + 16u * xwt::ROWS, 64);
          m[0].st_out = big.ptr;
          auto b = sp; b.mr_host = m.data();
          b.attn_out = big.ptr + static_cast<size_t>(neg_off) * 3u;
          b.attn_out_floats = 16u * xwt::ROWS;
          must_throw([&] { (void)xwt::Plan::make(b); }, "reject st_out slice overlapping attn_out"); }
        { auto b = sp; b.ffn_inp = nullptr; must_throw([&] { (void)xwt::Plan::make(b); }, "reject null ffn_inp when inpSA set"); }
        { auto b = sp; b.ffn_inp = out.ptr; must_throw([&] { (void)xwt::Plan::make(b); }, "reject attn_out overlapping ffn_inp"); }
        { auto b = sp; b.attn_out = res.ptr; must_throw([&] { (void)xwt::Plan::make(b); }, "reject attn_out overlapping inpSA"); }
        { auto b = sp; b.scale = 0.0f; must_throw([&] { (void)xwt::Plan::make(b); }, "reject scale <= 0"); }
    }

#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "fma";
#endif
    std::printf("test_wide_ej_tail (%s): checks=%llu words=%llu digest=%016llx fails=%llu\n",
                mode, (unsigned long long)g_checks, (unsigned long long)g_words,
                (unsigned long long)g_digest, (unsigned long long)g_fails);
    return g_fails == 0 ? 0 : 1;
}
