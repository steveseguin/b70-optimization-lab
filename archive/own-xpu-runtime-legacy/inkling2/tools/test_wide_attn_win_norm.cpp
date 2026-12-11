#define INK_AWNW_HOST_ONLY 1
#include "wide_attn_win_norm.hpp"
#undef INK_AWNW_HOST_ONLY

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

namespace awnw = ink::awnw;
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

static uint16_t f32_to_f16(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = static_cast<int>((u >> 23) & 0xFFu) - 127 + 15;
    const uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

// Independent verbatim incumbent model: fz::attn_win_fused<3,3,1> / attn_win_fused_ring9<3,3,1>
// (multiplies unnormalized S * iv[g] inside P.V, no kb_slot hoist)
static void ref_incumbent(const awnw::Input &in, std::vector<float> &out) {
    auto ad = [&](int pos) -> int {
        return in.is_ring9 ? swa9::ring_slot_mod9(pos) : (pos & in.km);
    };
    std::vector<float> S(static_cast<size_t>(awnw::GH * awnw::WG));
    std::vector<float> part(static_cast<size_t>(awnw::GH * awnw::NB * awnw::CH));
    std::vector<float> red(static_cast<size_t>(awnw::GH * awnw::NS));
    std::array<float, 2 * awnw::GH> st{};

    for (int t = 0; t < in.ntok; ++t) {
        const int p = in.mr_host[t].pos;
        const uint16_t *Kb = in.mr_host[t].Kc;
        const uint16_t *Vb = in.mr_host[t].Vc;
        const int lo = std::max(0, p - in.win + 1);
        const int nk = p - lo + 1;
        const int nb = p / awnw::PVB - lo / awnw::PVB + 1;
        for (int kvh = 0; kvh < in.nkvh; ++kvh) {
            const size_t row0 = static_cast<size_t>(t) * static_cast<size_t>(in.nh) + static_cast<size_t>(kvh) * awnw::G;
            std::array<float, awnw::GH * awnw::HD> qs{};
            for (int l = 0; l < awnw::GH * awnw::HD; ++l) qs[static_cast<size_t>(l)] = in.Q[row0 * awnw::HD + static_cast<size_t>(l)];
            for (int sgi = 0; sgi < awnw::NS; ++sgi) {
                bool any_in = false;
                for (int lane = 0; lane < awnw::SG_SIZE; ++lane)
                    if (sgi * awnw::SG_SIZE + lane < nk) any_in = true;
                float sg_max[awnw::GH] = {-INFINITY, -INFINITY, -INFINITY};
                for (int lane = 0; lane < awnw::SG_SIZE; ++lane) {
                    const int l = sgi * awnw::SG_SIZE + lane;
                    const int j = lo + l;
                    const bool ok = l < nk;
                    float sc[awnw::GH] = {0.0f, 0.0f, 0.0f};
                    if (!in.skip || any_in) {
                        const uint16_t *kr = Kb + static_cast<size_t>(ad(ok ? j : p)) * static_cast<size_t>(in.nkvh) * awnw::HD +
                                             static_cast<size_t>(kvh) * awnw::HD;
                        for (int d0 = 0; d0 < awnw::HD; d0 += awnw::SG_SIZE)
                            for (int u = 0; u < awnw::SG_SIZE; ++u) {
                                const float kf = awnw::half_bits_to_f32(kr[d0 + u]);
                                for (int g = 0; g < awnw::GH; ++g)
                                    sc[g] = awnw::mac_f32(sc[g], qs[static_cast<size_t>(g * awnw::HD + d0 + u)], kf);
                            }
                    }
                    const int dist = p - j;
                    for (int g = 0; g < awnw::GH; ++g) {
                        float v = sc[g] * in.scale;
                        if (ok && dist < in.ext)
                            v = v + in.tab[(row0 + static_cast<size_t>(g)) * static_cast<size_t>(in.ext) + static_cast<size_t>(dist)];
                        v = ok ? v : -INFINITY;
                        S[static_cast<size_t>(g * awnw::WG + l)] = v;
                        sg_max[g] = (lane == 0) ? v : std::fmax(sg_max[g], v);
                    }
                }
                for (int g = 0; g < awnw::GH; ++g) red[static_cast<size_t>(g * awnw::NS + sgi)] = sg_max[g];
            }
            for (int g = 0; g < awnw::GH; ++g) {
                float mx = -INFINITY;
                for (int i = 0; i < awnw::NS; ++i) mx = std::fmax(mx, red[static_cast<size_t>(g * awnw::NS + i)]);
                st[static_cast<size_t>(g)] = std::fmax(mx, in.sink[row0 + static_cast<size_t>(g)]);
            }
            for (int g = 0; g < awnw::GH; ++g) {
                const float mx = st[static_cast<size_t>(g)];
                for (int s = 0; s < awnw::AW / awnw::SG_SIZE; ++s) {
                    float sgv[awnw::SG_SIZE];
                    for (int lane = 0; lane < awnw::SG_SIZE; ++lane) {
                        const int a = s * awnw::SG_SIZE + lane;
                        float acc = 0.0f;
                        for (int i = a; i < nk; i += awnw::AW) {
                            const float e = std::exp(S[static_cast<size_t>(g * awnw::WG + i)] - mx);
                            S[static_cast<size_t>(g * awnw::WG + i)] = e;
                            acc += e;
                        }
                        sgv[lane] = acc;
                    }
                    awnw::host::sg_xor_sum_host(sgv);
                    red[static_cast<size_t>(g * awnw::NS + s)] = sgv[0];
                }
            }
            for (int g = 0; g < awnw::GH; ++g) {
                float tt = 0.0f;
                for (int i = 0; i < awnw::AW / awnw::SG_SIZE; ++i) tt += red[static_cast<size_t>(g * awnw::NS + i)];
                st[static_cast<size_t>(awnw::GH + g)] =
                    1.0f / (tt + std::exp(in.sink[row0 + static_cast<size_t>(g)] - st[static_cast<size_t>(g)]));
            }
            float iv[awnw::GH];
            for (int g = 0; g < awnw::GH; ++g) iv[g] = st[static_cast<size_t>(awnw::GH + g)];
            for (int bi = 0; bi < nb; ++bi) {
                const int kb = (lo / awnw::PVB + bi) * awnw::PVB;
                const int ja = std::max(lo, kb);
                const int jb = std::min(p, kb + awnw::PVB - 1);
                for (int lc = 0; lc < awnw::CH; ++lc) {
                    const uint16_t *vr = Vb + static_cast<size_t>(kvh * awnw::HD + lc) * static_cast<size_t>(in.vld);
                    float acc[awnw::GH] = {0.0f, 0.0f, 0.0f};
                    for (int j = ja; j <= jb; ++j) {
                        const float vf = awnw::half_bits_to_f32(vr[ad(j)]);
                        const int rel = j - lo;
                        for (int g = 0; g < awnw::GH; ++g)
                            acc[g] = awnw::mac_f32(acc[g], S[static_cast<size_t>(g * awnw::WG + rel)] * iv[g], vf);
                    }
                    for (int g = 0; g < awnw::GH; ++g)
                        part[static_cast<size_t>((g * awnw::NB + bi) * awnw::CH + lc)] = acc[g];
                }
            }
            for (int g = 0; g < awnw::GH; ++g) {
                for (int lc = 0; lc < awnw::CH; ++lc) {
                    float acc = 0.0f;
                    for (int bi = 0; bi < nb; ++bi) acc += part[static_cast<size_t>((g * awnw::NB + bi) * awnw::CH + lc)];
                    const size_t i = (row0 + static_cast<size_t>(g)) * awnw::HD + static_cast<size_t>(lc);
                    out[i] = acc * (1.0f / (1.0f + std::exp(-in.gate[i])));
                }
            }
        }
    }
}

int main() {
    Rng rng(0x24010001ull);
    constexpr int NKVH = 2; // nh = 6 (2 KV heads x 3 Q heads = 6 heads; fast under ASan while covering full WG=1024 math)
    constexpr int NH = NKVH * awnw::G;
    constexpr int EXT = 1024;
    constexpr int WIN = 1024;
    const float SCALE = 1.0f / std::sqrt(static_cast<float>(awnw::HD));

    // Heterogeneous positions spanning short, partial-SG, exact block edges, wraparound, and 8K saturated windows
    constexpr std::array<int, awnw::M_MAX> POSITIONS = {
        0, 1, 15, 16, 17, 127, 128, 129, 255, 511, 512, 777, 1023, 1024, 1025, 1151,
        1152, 1153, 1500, 2047, 2048, 2049, 2176, 2303, 2304, 3000, 3127, 4095, 4096, 6000, 8191, 8192
    };
    std::array<int, awnw::M_MAX> slot_perm{};
    for (int t = 0; t < awnw::M_MAX; ++t) slot_perm[static_cast<size_t>(t)] = (t * 7 + 5) % awnw::M_MAX;

    // Dense inputs with 2 extra guard rows past M_MAX = 32
    constexpr int ALLOC_ROWS = awnw::M_MAX + 2;
    const size_t q_alloc = static_cast<size_t>(ALLOC_ROWS) * NH * awnw::HD;
    const size_t tab_alloc = static_cast<size_t>(awnw::M_MAX) * NH * EXT;
    const size_t sink_alloc = static_cast<size_t>(awnw::M_MAX) * NH;
    std::vector<float> Q(q_alloc), tab(tab_alloc), sink(sink_alloc), gate(q_alloc);
    for (float &v : Q) v = rng.uniform(-0.8f, 0.8f);
    for (float &v : tab) v = rng.uniform(-0.3f, 0.3f);
    for (float &v : sink) v = rng.uniform(-0.5f, 0.5f);
    for (float &v : gate) v = rng.uniform(-1.5f, 1.5f);
    // Inject signed-zero / extreme corners on row 0
    Q[0] = -0.0f; sink[0] = -0.0f; gate[0] = 0.0f;

    for (bool is_ring9 : {false, true}) {
        const int vld = is_ring9 ? swa9::RING : 2048;
        const int km = is_ring9 ? 0 : 2047;
        const size_t k_slot_h = static_cast<size_t>(vld) * NKVH * awnw::HD;
        const size_t v_slot_h = static_cast<size_t>(NKVH) * awnw::HD * static_cast<size_t>(vld);

        // Allocate 32 distinct per-sequence 32B-aligned KV pools (only 4 unique pools reused via distinct copies? No: allocate 32 real distinct slots!)
        // Wait: 32 * 2048 * 2 * 128 * 2B = 32 MiB total — super fast under ASan!
        AlignedU16 K_pool(static_cast<size_t>(awnw::M_MAX) * k_slot_h, 64);
        AlignedU16 V_pool(static_cast<size_t>(awnw::M_MAX) * v_slot_h, 64);
        for (size_t i = 0; i < K_pool.n; ++i) K_pool.ptr[i] = f32_to_f16(rng.uniform(-0.6f, 0.6f));
        for (size_t i = 0; i < V_pool.n; ++i) V_pool.ptr[i] = f32_to_f16(rng.uniform(-0.6f, 0.6f));

        const uint32_t SENT_REF_U32 = 0x7FC0A5A5u;
        const uint32_t SENT_CAND_U32 = is_ring9 ? 0x7FC0B909u : 0x7FC0B101u;

        const std::vector<int> widths = is_ring9 ? std::vector<int>{9, 16, 17, 32} : std::vector<int>{16, 17, 24, 32};
        for (int ntok : widths) {
            std::vector<awnw::SeqRow> mr(static_cast<size_t>(ntok));
            for (int t = 0; t < ntok; ++t) {
                const size_t sl = static_cast<size_t>(slot_perm[static_cast<size_t>(t)]);
                mr[static_cast<size_t>(t)].Kc = K_pool.ptr + sl * k_slot_h;
                mr[static_cast<size_t>(t)].Vc = V_pool.ptr + sl * v_slot_h;
                mr[static_cast<size_t>(t)].pos = POSITIONS[static_cast<size_t>(t)];
            }
            std::vector<float> out_ref(q_alloc, std::bit_cast<float>(SENT_REF_U32));
            std::vector<float> out_cand(q_alloc, std::bit_cast<float>(SENT_CAND_U32));

            awnw::Input in{};
            in.Q = Q.data(); in.tab = tab.data(); in.sink = sink.data(); in.gate = gate.data();
            in.out = out_cand.data();
            in.mr = mr.data(); in.mr_host = mr.data(); in.mr_count = mr.size();
            in.vld = vld; in.ntok = ntok; in.nh = NH; in.nkvh = NKVH; in.hd = awnw::HD;
            in.ext = EXT; in.win = WIN; in.scale = SCALE; in.km = km; in.is_ring9 = is_ring9; in.skip = true;
            in.q_floats = Q.size(); in.tab_floats = tab.size(); in.sink_floats = sink.size();
            in.gate_floats = gate.size(); in.out_floats = out_cand.size();
            in.k_slot_halves = k_slot_h; in.v_slot_halves = v_slot_h;

            const awnw::Plan plan = awnw::Plan::make(in);
            awnw::host::eval_host<0>(plan);
            ref_incumbent(in, out_ref);

            const size_t live_f = static_cast<size_t>(ntok) * NH * awnw::HD;
            size_t live_diffs = 0, guard_diffs = 0;
            for (size_t i = 0; i < live_f; ++i) {
                const uint32_t bc = std::bit_cast<uint32_t>(out_cand[i]);
                const uint32_t br = std::bit_cast<uint32_t>(out_ref[i]);
                if (bc != br) ++live_diffs;
                mix_u64(bc); ++g_words;
            }
            for (size_t i = live_f; i < q_alloc; ++i) {
                if (std::bit_cast<uint32_t>(out_cand[i]) != SENT_CAND_U32) ++guard_diffs;
                if (std::bit_cast<uint32_t>(out_ref[i]) != SENT_REF_U32) ++guard_diffs;
            }
            check(live_diffs == 0, is_ring9 ? "RING9 exact parity vs incumbent" : "MASK exact parity vs incumbent");
            check(guard_diffs == 0, "unused guard rows untouched");

            // Mutation tests at ntok == 17
            if (ntok == 17) {
                for (int mut : {1, 2, 3}) {
                    std::fill(out_cand.begin(), out_cand.end(), std::bit_cast<float>(SENT_CAND_U32));
                    if (mut == 1) awnw::host::eval_host<1>(plan);
                    else if (mut == 2) awnw::host::eval_host<2>(plan);
                    else awnw::host::eval_host<3>(plan);
                    check(std::memcmp(out_cand.data(), out_ref.data(), live_f * sizeof(float)) != 0, "mutant caught");
                }
            }
        }
    }

    // Negative Plan validation tests (positive baseline uses DISTINCT per-row K/V buffers + full 19,968-float live state slots)
    {
        const int vld = 2048;
        const size_t k_slot_h = static_cast<size_t>(vld) * NKVH * awnw::HD;
        const size_t v_slot_h = static_cast<size_t>(NKVH) * awnw::HD * static_cast<size_t>(vld);
        const size_t st_slot_f = awnw::PROD_ST_SLOT_F; // 19,968 floats (production conv_n, independent of NKVH)
        const size_t out_n = 16u * NH * awnw::HD;
        AlignedU16 K16(16u * k_slot_h, 64), V16(16u * v_slot_h, 64);
        // Trailing allocation padding past slot 15 so shifted-out in the FINAL live slot overlaps ONLY slot 15's FFN suffix (never another live slot's prefix!)
        std::vector<float> st_in_16(16u * st_slot_f + out_n, 0.0f), st_out_16(16u * st_slot_f + out_n, 0.0f);
        std::vector<awnw::SeqRow> mr(16);
        for (int t = 0; t < 16; ++t) {
            mr[static_cast<size_t>(t)].st_in = st_in_16.data() + static_cast<size_t>(t) * st_slot_f;
            mr[static_cast<size_t>(t)].st_out = st_out_16.data() + static_cast<size_t>(t) * st_slot_f;
            mr[static_cast<size_t>(t)].Kc = K16.ptr + static_cast<size_t>(t) * k_slot_h;
            mr[static_cast<size_t>(t)].Vc = V16.ptr + static_cast<size_t>(t) * v_slot_h;
            mr[static_cast<size_t>(t)].pos = 1500 + t;
        }
        std::vector<float> out(out_n, 0.0f);

        awnw::Input in{};
        in.Q = Q.data(); in.tab = tab.data(); in.sink = sink.data(); in.gate = gate.data();
        in.out = out.data(); in.mr = mr.data(); in.mr_host = mr.data(); in.mr_count = mr.size();
        in.vld = vld; in.ntok = 16; in.nh = NH; in.nkvh = NKVH; in.hd = awnw::HD;
        in.ext = EXT; in.win = WIN; in.scale = SCALE; in.km = 2047; in.is_ring9 = false; in.skip = true;
        in.q_floats = Q.size(); in.tab_floats = tab.size(); in.sink_floats = sink.size();
        in.gate_floats = gate.size(); in.out_floats = out.size();
        in.k_slot_halves = k_slot_h; in.v_slot_halves = v_slot_h; in.st_slot_floats = st_slot_f;

        check(awnw::Plan::make(in).valid(), "valid baseline Plan (distinct per-row K/V + full state slots)");
        { auto b = in; b.ntok = 15; must_throw([&] { (void)awnw::Plan::make(b); }, "reject mask ntok < 16"); }
        { auto b = in; b.is_ring9 = true; b.vld = swa9::RING; b.km = 0; b.ntok = 8; must_throw([&] { (void)awnw::Plan::make(b); }, "reject ring9 ntok < 9"); }
        { auto b = in; b.ntok = 33; must_throw([&] { (void)awnw::Plan::make(b); }, "reject ntok > 32"); }
        { auto b = in; b.km = 63; must_throw([&] { (void)awnw::Plan::make(b); }, "reject km < 127"); }
        { auto b = in; b.km = 1000; must_throw([&] { (void)awnw::Plan::make(b); }, "reject non-pow2-1 km"); }
        { auto b = in; b.is_ring9 = true; b.vld = 2048; b.km = 0; must_throw([&] { (void)awnw::Plan::make(b); }, "reject ring9 vld != 1152"); }
        { auto b = in; b.is_ring9 = true; b.vld = swa9::RING; b.km = 2047; must_throw([&] { (void)awnw::Plan::make(b); }, "reject ring9 km != 0"); }
        { auto b = in; b.mr_host = nullptr; must_throw([&] { (void)awnw::Plan::make(b); }, "reject null mr_host"); }
        { auto m = mr; m[3].pos = -1; auto b = in; b.mr_host = m.data(); must_throw([&] { (void)awnw::Plan::make(b); }, "reject negative pos"); }
        { auto m = mr; m[3].Kc = nullptr; auto b = in; b.mr_host = m.data(); must_throw([&] { (void)awnw::Plan::make(b); }, "reject null Kc"); }
        { auto m = mr; m[3].Vc = nullptr; auto b = in; b.mr_host = m.data(); must_throw([&] { (void)awnw::Plan::make(b); }, "reject null Vc"); }
        { auto m = mr; m[3].Kc = K16.ptr + 3u * k_slot_h + 1u; auto b = in; b.mr_host = m.data(); must_throw([&] { (void)awnw::Plan::make(b); }, "reject misaligned Kc <32B"); }
        { auto m = mr; m[3].Vc = V16.ptr + 3u * v_slot_h + 1u; auto b = in; b.mr_host = m.data(); must_throw([&] { (void)awnw::Plan::make(b); }, "reject misaligned Vc <32B"); }
        { auto m = mr; m[5].Kc = m[2].Kc; auto b = in; b.mr_host = m.data(); must_throw([&] { (void)awnw::Plan::make(b); }, "reject duplicate Kc slot"); }
        { auto m = mr; m[5].Vc = m[2].Vc; auto b = in; b.mr_host = m.data(); must_throw([&] { (void)awnw::Plan::make(b); }, "reject duplicate Vc slot"); }
        { auto m = mr; m[5].Kc = m[2].Vc; auto b = in; b.mr_host = m.data(); must_throw([&] { (void)awnw::Plan::make(b); }, "reject Kc overlapping another row Vc"); }
        { auto b = in; b.st_slot_floats = 6144; must_throw([&] { (void)awnw::Plan::make(b); }, "reject st_slot_floats = 6144 (< PROD_ST_SLOT_F 19968)"); }
        { auto b = in; b.st_slot_floats = awnw::PROD_ST_SLOT_F - 1u; must_throw([&] { (void)awnw::Plan::make(b); }, "reject st_slot_floats = PROD_ST_SLOT_F - 1"); }
        // Place shifted out inside FINAL live slot (slot 15) FFN suffix (offset 13,056 in [6144, 19968)) with trailing padding:
        // overlaps NO other live slot's prefix, proving the checker protects slot 15's trailing FFN suffix itself!
        constexpr size_t FFN_SUFFIX_OFF = 13056u;
        { auto b = in; b.out = st_in_16.data() + 15u * st_slot_f + FFN_SUFFIX_OFF;
          b.out_floats = out_n;
          must_throw([&] { (void)awnw::Plan::make(b); }, "reject shifted out overlapping FINAL live st_in slot FFN suffix"); }
        { auto b = in; b.out = st_out_16.data() + 15u * st_slot_f + FFN_SUFFIX_OFF;
          b.out_floats = out_n;
          must_throw([&] { (void)awnw::Plan::make(b); }, "reject shifted out overlapping FINAL live st_out slot FFN suffix"); }
        { auto b = in; b.k_slot_halves = k_slot_h / 4; must_throw([&] { (void)awnw::Plan::make(b); }, "reject short Kc capacity"); }
        { auto b = in; b.v_slot_halves = v_slot_h - 1; must_throw([&] { (void)awnw::Plan::make(b); }, "reject short Vc capacity"); }
        { auto b = in; b.out = Q.data(); b.out_floats = Q.size(); must_throw([&] { (void)awnw::Plan::make(b); }, "reject out overlapping Q"); }
        { auto b = in; b.out = reinterpret_cast<float *>(K16.ptr); b.out_floats = out.size();
          must_throw([&] { (void)awnw::Plan::make(b); }, "reject out overlapping live Kc"); }
    }

#ifdef INK_NO_FMA
    const char *mode = "INK_NO_FMA";
#else
    const char *mode = "fma";
#endif
    std::printf("test_wide_attn_win_norm (%s): checks=%llu words=%llu digest=%016llx fails=%llu\n",
                mode, (unsigned long long)g_checks, (unsigned long long)g_words,
                (unsigned long long)g_digest, (unsigned long long)g_fails);
    return g_fails == 0 ? 0 : 1;
}
