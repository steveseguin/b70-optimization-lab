// test_down_tail: host-only checks of src/xmx_moe_down_tail.hpp (built with -DINK_DOWN_TAIL_HOST_ONLY: the plan's index
// maps, the launch-shape checks and the tail oracle are the header's own functions) against a line-by-line transcription
// of the production code it replaces: xm::XFull MODE 1's grid (full_prod<1, 1, 4, 2, ...>) and fz::combine / conv_out /
// conv_save / ffn_tail (src/fused.hpp, mac() of src/formats.hpp). The study kernels call the production body and the
// production tail functions, so what can differ is an index, a layout, an order or a missed / extra store: that is what
// this test pins down.
//  1. plan: for E 2304 (the model) and other widths, SPW 1 / 2, ORD 0 / 1: every (strip, slot) owned by exactly one
//     (work-group, sub-group); ORD 1 a permutation; 1,152 sub-groups at E 2304 as production; local-array stores of the
//     sub-groups disjoint and inside [SPW][8][16] (512 B per strip); the tail sub-group of each strip unique and reading
//     exactly the words its strip's 8 slots stored; the shape and overlap checks accept the engine's shape and reject
//     each broken one (mapping mutants are shown to fail the coverage check)
//  2. down grid: the production grid (8 slots x 72 groups x 2 sub-groups) and every study grid compute the same set of
//     (expert, block, lane, input row) sums (a 5-segment fp32 model of XFull::body<1> at the real 1,152 x 2,304 shape) and
//     write the same yk words exactly once (ldy E and E + 32, poisoned gaps and guards untouched)
//  3. tail: production ffn_tail (ntok 1) over yk == the fused flow (local array from the study grid's stores, the window
//     read first, fz::combine on the local array, conv_out, stores, conv_save) == dt::ref_channel, bit for bit: ffn_out,
//     out, the whole state buffers (the 3 saved history words, every other word untouched, st_in unchanged), two chained
//     steps (cpar 0 then 1: step 1 reads step 0's history), three state offsets, escale null / normal / special, value sets
//     normal, special (+-0, subnormals, +-Inf, NaN payloads), zero (-0 witness: +0 slot values x -0 weights), overflow and
//     subnormal-heavy, every SPW / ORD layout, with mac() fused (MacFma) and separately rounded (MacSep) in every build
//  4. sensitivity: descending slot order, no expert scale, acc started from +0, weight before scale, a transposed local
//     array, swapped state parity, shifted history words, residual before the convolution and the other mac each change
//     at least one word; MacSep differs from MacFma on a crafted product (no contraction in this build)
// Build from inkling2 (and again with -DINK_NO_FMA; the DIGEST line must be the same in both builds):
//   g++ -std=c++20 -O2 -Wall -Wextra -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//     tools/test_down_tail.cpp -o /tmp/test_down_tail && /tmp/test_down_tail
#define INK_DOWN_TAIL_HOST_ONLY 1
#include "../src/xmx_moe_down_tail.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {
using namespace ink;
using dt::NU;
using dt::STRIP;
int fails = 0;
long cases = 0;
uint64_t words = 0;
#define CHECK(c, ...) do { if (!(c)) { if (++fails <= 40) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); } } } while (0)

uint32_t bits(float f) { return std::bit_cast<uint32_t>(f); }
float fb(uint32_t u) { return std::bit_cast<float>(u); }
constexpr uint32_t POISON_A = 0x7FA0C0DEu, POISON_B = 0x7FB0BEEFu; // signalling-NaN words: never an arithmetic result

uint64_t digest_add(uint64_t h, const float *p, size_t n) {
    for (size_t i = 0; i < n; ++i) { h ^= bits(p[i]); h *= 0x100000001B3ull; h ^= h >> 29; }
    return h;
}

// ---- production transcription: src/fused.hpp combine / conv_out / conv_save / ffn_tail (mr null, no YSeg) ----
inline float prod_combine(const float *y, const float *escale, const int32_t *ids, const float *w, int nu, int n, int t, int c) {
    if (nu <= 8) {
        float yv[8], wv[8], ev[8];
        int iv[8];
        for (int k = 0; k < 8; ++k) {
            const int s = t * nu + (k < nu ? k : 0);
            yv[k] = y[(size_t)s * n + c];
            wv[k] = w[s];
            iv[k] = ids[s];
        }
        for (int k = 0; k < 8; ++k) ev[k] = escale ? escale[iv[k]] : 1.0f;
        float acc = 0.0f;
        for (int k = 0; k < 8; ++k) {
            if (k >= nu) break;
            float v = yv[k];
            if (escale) v = v * ev[k];
            v = v * wv[k];
            acc = k == 0 ? v : acc + v;
        }
        return acc;
    }
    float acc = 0.0f;
    for (int k = 0; k < nu; ++k) {
        int s = t * nu + k;
        float v = y[(size_t)s * n + c];
        if (escale) v = v * escale[ids[s]];
        v = v * w[s];
        acc = k == 0 ? v : acc + v;
    }
    return acc;
}
template <class MAC> float prod_conv_out(const float *win, const float *w, int c, const float *dtp, float scale, MAC mac) {
    float s = 0.0f;
    for (int i = 0; i < 4; ++i) s = mac(s, win[i], w[c * 4 + i]);
    if (dtp)
        for (int lag = 0; lag < 4; ++lag) s = s + win[3 - lag] * dtp[lag];
    return (win[3] + s) * scale;
}
void prod_conv_save(float *st, int off, int c, const float *win) {
    for (int k = 0; k < 3; ++k) st[(size_t)(off + c) * 3 + k] = win[1 + k];
}
template <class MAC>
void prod_ffn_tail(const float *y, const float *escale, const int32_t *ids, const float *w, int nu, const float *st_in, float *st_out, int off,
                   const float *cw, float scale, float *ffn_out, const float *fi, float *out, int E, int ntok, MAC mac) {
    for (int t = 0; t < ntok; ++t)
        for (int c = 0; c < E; ++c) {
            float win[4];
            auto comb = [&](int tt) { return prod_combine(y, escale, ids, w, nu, E, tt, c); };
            for (int i = 0; i < 4; ++i) {
                int tt = t - 3 + i;
                win[i] = tt >= 0 ? comb(tt) : st_in[(size_t)(off + c) * 3 + (3 + tt)];
            }
            float o = prod_conv_out(win, cw, c, nullptr, scale, mac);
            size_t i = (size_t)t * E + c;
            ffn_out[i] = o;
            out[i] = fi[i] + o;
            if (t == ntok - 1) prod_conv_save(st_out, off, c, win);
        }
}

// ---- 1. plan ----
// owner[(b * 8 + k)] = linear (g, sgi) that computes strip b, slot k under the given map; true when every pair has one
template <class MAP> bool coverage(int E, int SPW, MAP strip_map, std::vector<int> *owner = nullptr) {
    const int nwg = dt::groups(E, SPW), nsg = dt::sg_per_wg(SPW), ns = dt::strips(E);
    std::vector<int> own((size_t)ns * NU, -1);
    bool ok = true;
    for (int g = 0; g < nwg; ++g)
        for (int sgi = 0; sgi < nsg; ++sgi) {
            const int b = strip_map(g, sgi, nwg), k = dt::slot_of(sgi);
            if (b < 0 || b >= ns || k < 0 || k >= NU) { ok = false; continue; }
            int &o = own[(size_t)b * NU + k];
            if (o >= 0) ok = false;
            o = g * nsg + sgi;
        }
    for (int o : own) ok = ok && o >= 0;
    if (owner) *owner = own;
    return ok;
}
void test_plan() {
    CHECK(dt::slm_bytes(1) == 512 && dt::slm_bytes(2) == 1024 && dt::slm_floats(1) == 128, "local array sizes");
    CHECK(dt::wg_items(1) == 128 && dt::wg_items(2) == 256 && dt::sg_per_wg(1) == 8, "work-group sizes");
    CHECK(dt::groups(2304, 1) == 144 && dt::groups(2304, 2) == 72 && dt::strips(2304) == 144, "the model's grid");
    CHECK(dt::groups(2304, 1) * dt::sg_per_wg(1) == 1152 && dt::orig_groups(2304) * dt::ORIG_SRF * NU == 1152, "1,152 sub-groups as production");
    CHECK(dt::steps_ok(1152) && dt::segments(1152) == 5 && 72 - 4 * dt::SEG == 8, "the down's 72 steps: 5 segments 16+16+16+16+8");
    for (int cols : {1120, 1144, 1160, 1176, 0, -16}) CHECK(!dt::steps_ok(cols), "steps rule accepts %d", cols);
    for (int cols : {64, 256, 1152, 1216, 2304}) CHECK(dt::steps_ok(cols), "steps rule rejects %d", cols);
    for (int E : {2304, 1152, 4608, 128, 2336, 2320, 64, 16}) {
        for (int SPW : {1, 2})
            for (int ORD : {0, 1}) {
                if (E % (16 * SPW)) continue;
                const int nwg = dt::groups(E, SPW);
                if (!dt::ord_ok(nwg, ORD)) { CHECK(ORD == 1 && nwg % 4 != 0, "ord_ok E %d SPW %d", E, SPW); continue; }
                ++cases;
                // ORD 1 is a permutation of the work-groups
                std::vector<int> pos(nwg);
                for (int g = 0; g < nwg; ++g) pos[g] = dt::wg_pos(g, nwg, ORD);
                std::vector<int> srt = pos;
                std::sort(srt.begin(), srt.end());
                for (int g = 0; g < nwg; ++g) CHECK(srt[g] == g, "wg_pos not a permutation E %d SPW %d ORD %d", E, SPW, ORD);
                std::vector<int> own;
                CHECK(coverage(E, SPW, [&](int g, int sgi, int n) { return dt::strip_of(g, sgi, n, SPW, ORD); }, &own),
                      "coverage E %d SPW %d ORD %d", E, SPW, ORD);
                // the local array: disjoint 16-float stores per sub-group inside [SPW][8][16]; the tail reads them back
                std::vector<int> slm(dt::slm_floats(SPW), -1);
                for (int sgi = 0; sgi < dt::sg_per_wg(SPW); ++sgi)
                    for (int ln = 0; ln < 16; ++ln) {
                        const int a = dt::slm_store(sgi) + ln;
                        CHECK(a >= 0 && a < dt::slm_floats(SPW) && slm[a] < 0, "local store sgi %d lane %d", sgi, ln);
                        if (a >= 0 && a < dt::slm_floats(SPW)) slm[a] = sgi * 16 + ln;
                    }
                for (int g = 0; g < nwg; ++g) {
                    int tails = 0;
                    for (int sgi = 0; sgi < dt::sg_per_wg(SPW); ++sgi) {
                        if (!dt::is_tail_sg(sgi)) continue;
                        ++tails;
                        const int j = dt::strip_in_wg(sgi), b = dt::strip_of(g, sgi, nwg, SPW, ORD);
                        for (int k = 0; k < NU; ++k)
                            for (int ln = 0; ln < 16; ++ln) {
                                const int a = dt::slm_read(j, k, ln), src = slm[a];
                                const int ssg = src / 16, sln = src % 16;
                                // the word was stored by the sub-group of slot k of the same strip, lane ln
                                CHECK(dt::slot_of(ssg) == k && sln == ln && dt::strip_of(g, ssg, nwg, SPW, ORD) == b,
                                      "tail read j %d k %d ln %d", j, k, ln);
                            }
                    }
                    CHECK(tails == SPW, "tail sub-groups per work-group %d", tails);
                }
            }
    }
    // mapping mutants must fail the coverage check
    CHECK(!coverage(2304, 1, [](int g, int sgi, int) { return g + sgi % 2; }), "mutant: strips overlap");
    CHECK(!coverage(2304, 2, [](int g, int sgi, int) { return g * 2 + sgi % 2; }), "mutant: SPW 2 strip from sgi %% 2");
    CHECK(!coverage(2304, 1, [](int g, int, int n) { return (g % 4) * (n / 4) + g / 3; }), "mutant: ORD 1 wrong divisor");
    // weight blocks: inside their expert, disjoint
    {
        const int steps = 72, nb = 144;
        const size_t es = (size_t)nb * steps * dt::TB;
        for (int b = 0; b < nb; ++b) {
            const size_t o = dt::wblock_off(5, es, b, steps);
            CHECK(o >= 5 * es && o + (size_t)steps * dt::TB <= 6 * es, "weight block %d outside its expert", b);
            if (b) CHECK(o == dt::wblock_off(5, es, b - 1, steps) + (size_t)steps * dt::TB, "weight blocks not consecutive");
        }
    }
    // launch-shape checks
    {
        const int E = 2304, nff = 1152, n_exp = 3;
        const size_t estride = (size_t)(E / 16) * (nff / 16) * dt::TB, hpp = (size_t)72 * nff;
        // W and Hp back the whole ranges fused_ok checks (n_exp experts of estride bytes, 3 parts of hpp words): an overlap
        // with another live buffer can then only be a real one, never an artefact of the heap layout
        std::vector<uint8_t> W((size_t)n_exp * estride);
        std::vector<int32_t> ids(NU, 0);
        std::vector<uint16_t> Hp(3 * hpp);
        dt::DownJob d{W.data(), estride, nff, E, ids.data(), Hp.data(), hpp, n_exp};
        for (int SPW : {1, 2})
            for (int ORD : {0, 1}) CHECK(dt::down_ok(SPW, ORD, d), "down_ok rejects the engine's shape SPW %d ORD %d", SPW, ORD);
        CHECK(!dt::down_ok(3, 0, d) && !dt::down_ok(1, 2, d), "down_ok accepts SPW 3 / ORD 2");
        auto rej = [&](dt::DownJob x, int SPW, int ORD, const char *what) { CHECK(!dt::down_ok(SPW, ORD, x), "down_ok accepts %s", what); };
        { auto x = d; x.W = nullptr; rej(x, 1, 0, "null W"); }
        { auto x = d; x.ids = nullptr; rej(x, 1, 0, "null ids"); }
        { auto x = d; x.Hp = nullptr; rej(x, 1, 0, "null Hp"); }
        { auto x = d; x.nff = 1120; rej(x, 1, 0, "70 steps"); }
        { auto x = d; x.E = 2300; rej(x, 1, 0, "E 2300"); }
        { auto x = d; x.E = 2320; x.estride = (size_t)145 * 72 * dt::TB; rej(x, 2, 0, "145 strips at SPW 2");
          CHECK(dt::down_ok(1, 0, x), "down_ok rejects 145 strips at SPW 1"); rej(x, 1, 1, "145 work-groups at ORD 1"); }
        { auto x = d; x.hpp = (size_t)NU * nff - 1; rej(x, 1, 0, "short part stride"); }
        { auto x = d; x.estride = estride - 1; rej(x, 1, 0, "short expert stride"); }
        std::vector<float> Y(16);
        CHECK(dt::remap_ok(1, 0, d, Y.data(), E) && !dt::remap_ok(1, 0, d, Y.data(), E - 1) && !dt::remap_ok(1, 0, d, nullptr, E), "remap_ok");
        // fused: separate buffers accepted, every overlap rejected
        const int off = 4352;
        std::vector<float> sin((size_t)(off + E) * 3), sout((size_t)(off + E) * 3), cw((size_t)4 * E), w(NU), fo(E), lo(E), fi(E), big((size_t)8 * E);
        dt::TailJob t{nullptr, w.data(), sin.data(), sout.data(), off, cw.data(), 0.5f, fo.data(), fi.data(), lo.data()};
        CHECK(dt::fused_ok(1, 0, d, t), "fused_ok rejects separate buffers");
        auto frej = [&](dt::TailJob x, const char *what) { CHECK(!dt::fused_ok(1, 0, d, x), "fused_ok accepts %s", what); };
        { auto x = t; x.w = nullptr; frej(x, "null w"); }
        { auto x = t; x.off = -1; frej(x, "off -1"); }
        { auto x = t; x.out = x.ffn_out; frej(x, "out == ffn_out"); }
        { auto x = t; x.out = const_cast<float *>(x.fi); frej(x, "out == fi"); }
        { auto x = t; x.ffn_out = big.data(); x.out = big.data() + E - 1; frej(x, "out overlapping ffn_out by one word"); }
        { auto x = t; x.st_out = const_cast<float *>(x.st_in); frej(x, "st_out == st_in"); }
        { auto x = t; x.st_out = const_cast<float *>(x.st_in) + 3; frej(x, "st_out overlapping st_in"); }
        { auto x = t; x.ffn_out = const_cast<float *>(x.cw); frej(x, "ffn_out over cw"); }
        { auto x = t; x.out = const_cast<float *>(x.w); frej(x, "out over w"); }
        std::vector<float> comb((size_t)(off + E) * 3 + E);
        { auto x = t; x.st_out = comb.data(); x.fi = comb.data() + (size_t)(off + E) * 3 - 1; frej(x, "fi over the last FFN state word of st_out"); }
        { auto x = t; x.st_out = comb.data(); x.fi = comb.data() + (size_t)(off + E) * 3; CHECK(dt::fused_ok(1, 0, d, x), "fused_ok rejects fi right after st_out's FFN states"); }
        { auto x = t; x.st_out = comb.data() + E; x.out = comb.data() + 3 * (size_t)off + 1; frej(x, "out over st_out's FFN states"); }
        { auto x = t; x.escale = cw.data(); CHECK(dt::fused_ok(1, 0, d, x), "fused_ok rejects a read-only escale"); }
        {   // Audit #53 #5: adjacent state copies carved out of ONE backing allocation, as the engine's two parities (conv,
            // cpar 0 / 1) are: every pointer fused_ok forms (st_in + 3 off, st_out + 3 off) stays inside it
            std::vector<float> adj((size_t)2 * 3 * ((size_t)off + E));
            auto x = t; x.st_out = adj.data(); x.st_in = adj.data() + 3 * ((size_t)off + E);
            CHECK(dt::fused_ok(1, 0, d, x), "fused_ok rejects adjacent st regions");
            x.st_in = adj.data(); x.st_out = adj.data() + 3 * ((size_t)off + E);
            CHECK(dt::fused_ok(1, 0, d, x), "fused_ok rejects adjacent st regions (other order)");
        }
        {   // the two FFN state ranges touching exactly, then overlapping by one word (one backing allocation)
            std::vector<float> adj(3 * (size_t)off + 6 * (size_t)E);
            auto x = t; x.st_out = adj.data(); x.st_in = adj.data() + 3 * (size_t)E;
            CHECK(dt::fused_ok(1, 0, d, x), "fused_ok rejects touching FFN state ranges");
            x.st_in = adj.data() + 3 * (size_t)E - 1;
            CHECK(!dt::fused_ok(1, 0, d, x), "fused_ok accepts FFN state ranges overlapping by one word");
            x.st_in = adj.data(); x.st_out = adj.data() + 3 * (size_t)E;
            CHECK(dt::fused_ok(1, 0, d, x), "fused_ok rejects touching FFN state ranges (other order)");
        }
        // Audit #53 #5 & Audit #56 #2-#3: written ranges against escale (n_expert entries), Hp (3 parts), W (all experts),
        // and overflow boundaries on hpp, off, and uintptr_t range endpoints
        { auto x = t; x.escale = x.ffn_out; frej(x, "escale == ffn_out"); }
        { auto x = t; x.escale = x.out; frej(x, "escale == out"); }
        { auto x = t; x.escale = x.st_out + 3 * (size_t)off + 3 * (size_t)E - 1; frej(x, "escale over the last FFN state word of st_out"); }
        {   // escale's n_exp entries right before / after ffn_out: accepted; one entry into it: rejected
            auto x = t; x.ffn_out = big.data() + n_exp; x.escale = big.data();
            CHECK(dt::fused_ok(1, 0, d, x), "fused_ok rejects escale right before ffn_out");
            x.escale = big.data() + 1;
            CHECK(!dt::fused_ok(1, 0, d, x), "fused_ok accepts escale's last entry over ffn_out");
            x.escale = x.ffn_out + E;
            CHECK(dt::fused_ok(1, 0, d, x), "fused_ok rejects escale right after ffn_out");
        }
        {   // Hp's 3 parts (3 hpp bf16 words) and W's full n_exp-expert tensor (first, second, last expert), aliased by a written range
            const size_t w_floats = ((size_t)n_exp * estride) / 4;
            std::vector<float> alias(std::max((3 * hpp * 2) / 4, w_floats) + 4 * (size_t)E);
            dt::DownJob dh = d; dh.Hp = reinterpret_cast<const uint16_t *>(alias.data());
            auto x = t; x.out = alias.data() + (3 * hpp * 2) / 4 - 1;
            CHECK(!dt::fused_ok(1, 0, dh, x), "fused_ok accepts out over Hp's last part");
            x.out = alias.data() + (3 * hpp * 2) / 4;
            CHECK(dt::fused_ok(1, 0, dh, x), "fused_ok rejects out right after Hp");
            dt::DownJob dw = d; dw.W = reinterpret_cast<const uint8_t *>(alias.data());
            x = t; x.ffn_out = alias.data() + estride / 4 - 1;
            CHECK(!dt::fused_ok(1, 0, dw, x), "fused_ok accepts ffn_out over W expert 0");
            x.ffn_out = alias.data() + estride / 4;
            CHECK(!dt::fused_ok(1, 0, dw, x), "fused_ok accepts ffn_out over W expert 1");
            x.ffn_out = alias.data() + w_floats - 1;
            CHECK(!dt::fused_ok(1, 0, dw, x), "fused_ok accepts ffn_out over W last expert");
            x.ffn_out = alias.data() + w_floats;
            CHECK(((size_t)n_exp * estride) % 4 == 0 && w_floats + E <= alias.size() && dt::fused_ok(1, 0, dw, x),
                  "fused_ok rejects ffn_out right after W's last expert");
        }
        {   // Audit #56 #3: malformed descriptor overflow checks (n_expert, hpp, off, estride)
            { auto x = d; x.n_expert = 0; rej(x, 1, 0, "n_expert 0"); }
            { auto x = d; x.n_expert = dt::NEXP_MAX + 1; rej(x, 1, 0, "n_expert > NEXP_MAX"); }
            { auto x = d; x.hpp = (size_t)1 << 63; rej(x, 1, 0, "hpp byte overflow");
              auto tx = t; tx.out = reinterpret_cast<float *>(const_cast<uint16_t *>(x.Hp));
              CHECK(!dt::fused_ok(1, 0, x, tx), "fused_ok accepts out == Hp under hpp overflow"); }
            { auto x = d; x.estride = std::numeric_limits<size_t>::max() / 2; rej(x, 1, 0, "w_bytes overflow"); }
            { auto x = t; x.off = INT_MAX; frej(x, "off == INT_MAX"); }
            { auto x = t; x.off = INT_MAX - E + 1; frej(x, "off + E > INT_MAX"); }
            CHECK(dt::overlap(fo.data(), std::numeric_limits<size_t>::max(), fo.data(), 4), "overlap fails closed on wrap");
        }
        CHECK(!dt::overlap(fo.data(), 0, fo.data(), 4) && dt::overlap(fo.data(), 4, fo.data() + 0, 1), "overlap()");
    }
}

// ---- 2. down grid ----
// a 5-segment fp32 model of XFull::body<1> for (expert e, block b, lane ln, input row r): per segment c1 = sum x1 w,
// c23 = sum x2 w then x3 w, tot = tot + (c1 + c23); inputs and weights from hashes (bf16-exact values)
uint32_t hsh(uint64_t x) { x ^= x >> 33; x *= 0xFF51AFD7ED558CCDull; x ^= x >> 33; x *= 0xC4CEB9FE1A85EC53ull; x ^= x >> 33; return (uint32_t)x; }
float body_model(int e, int b, int ln, int r, int steps) {
    float tot = 0.0f;
    const int row = b * 16 + ln;
    for (int k0 = 0; k0 < steps; k0 += dt::SEG) {
        const int ns = std::min(dt::SEG, steps - k0);
        float c1 = 0.0f, c23 = 0.0f;
        for (int k = k0; k < k0 + ns; ++k)
            for (int i = 0; i < 16; ++i) {
                const int col = k * 16 + i;
                const float wv = (float)((int)(hsh(((uint64_t)e << 40) ^ ((uint64_t)row << 20) ^ (uint64_t)col) % 25) - 12) * 0.5f;
                const uint32_t hx = hsh(((uint64_t)r << 32) ^ (uint64_t)col ^ 0xABCDEFull);
                const float x1 = (float)((int)(hx % 2001) - 1000) * 0.0078125f, x2 = x1 * 0x1p-9f, x3 = x1 * 0x1p-18f;
                c1 = c1 + x1 * wv;
                c23 = c23 + x2 * wv;
                c23 = c23 + x3 * wv;
            }
        c1 = c1 + c23;
        tot = tot + c1;
    }
    return tot;
}
using Key = std::tuple<int, int, int, int>; // expert, block, lane, input row
void test_down_grid(std::vector<float> &ytrue, const std::vector<int32_t> &ids) {
    const int E = 2304, nff = 1152, steps = nff / 16;
    std::map<Key, float> val; // the production grid's sums
    for (int ldy : {E, E + 32}) {
        const size_t G = 64, n = (size_t)NU * ldy;
        std::vector<uint32_t> yo(n + 2 * G, POISON_A), cnt(n, 0);
        // production: work-group (t, gi), sub-group sgi: slot t, block gi * 2 + sgi, row t, Y[slots[t] ldy + 16 blk + ln]
        for (int t = 0; t < NU; ++t)
            for (int gi = 0; gi < dt::orig_groups(E); ++gi)
                for (int sgi = 0; sgi < dt::ORIG_SRF; ++sgi) {
                    const int blk = dt::orig_block(gi, sgi);
                    for (int ln = 0; ln < 16; ++ln) {
                        const Key key{ids[t], blk, ln, t};
                        auto it = val.find(key);
                        if (it == val.end()) it = val.emplace(key, body_model(ids[t], blk, ln, t, steps)).first;
                        const size_t yi = dt::yk_index(t, ldy, blk * 16 + ln);
                        yo[G + yi] = bits(it->second);
                        ++cnt[yi];
                    }
                }
        for (int k = 0; k < NU; ++k)
            for (int c = 0; c < ldy; ++c) {
                const size_t yi = (size_t)k * ldy + c;
                CHECK(cnt[yi] == (c < E ? 1u : 0u), "production grid writes (%d, %d) %u times", k, c, cnt[yi]);
            }
        if (ldy == E) {
            ytrue.assign((size_t)NU * E, 0.0f);
            for (size_t i = 0; i < ytrue.size(); ++i) ytrue[i] = fb(yo[G + i]);
        }
        for (int SPW : {1, 2})
            for (int ORD : {0, 1}) {
                ++cases;
                const int nwg = dt::groups(E, SPW);
                std::vector<uint32_t> yr(n + 2 * G, POISON_B);
                std::vector<uint32_t> cr(n, 0);
                long miss = 0;
                for (int g = 0; g < nwg; ++g)
                    for (int sgi = 0; sgi < dt::sg_per_wg(SPW); ++sgi) {
                        const int b = dt::strip_of(g, sgi, nwg, SPW, ORD), k = dt::slot_of(sgi);
                        for (int ln = 0; ln < 16; ++ln) {
                            auto it = val.find(Key{ids[k], b, ln, k});
                            if (it == val.end()) { ++miss; continue; }
                            const size_t yi = dt::yk_index(k, ldy, b * 16 + ln);
                            yr[G + yi] = bits(it->second);
                            ++cr[yi];
                        }
                    }
                CHECK(miss == 0, "study grid SPW %d ORD %d: %ld sums production never forms", SPW, ORD, miss);
                long bad = 0;
                for (size_t i = 0; i < n; ++i) {
                    const int c = (int)(i % ldy);
                    bad += cr[i] != (c < E ? 1u : 0u);
                    bad += c < E ? yr[G + i] != yo[G + i] : yr[G + i] != POISON_B;
                }
                for (size_t i = 0; i < G; ++i) bad += (yr[i] != POISON_B) + (yr[G + n + i] != POISON_B);
                words += n;
                CHECK(bad == 0, "study grid SPW %d ORD %d ldy %d: %ld yk words differ / written twice / gaps written", SPW, ORD, ldy, bad);
            }
    }
    CHECK(val.size() == (size_t)NU * E, "distinct sums %zu", val.size());
}

// ---- 3. tail ----
enum Mut { M_NONE, M_DESC, M_NOSCALE, M_ZEROINIT, M_WFIRST, M_SLMT, M_PARITY, M_HIST, M_RESID, M_MAC, M_N };
const char *const mname[M_N] = {"none", "descending slots", "no expert scale", "acc from +0", "weight before scale", "transposed local array",
                                "swapped state parity", "shifted history", "residual before convolution", "other mac"};
float mut_combine(const float *y, const float *escale, const int32_t *ids, const float *w, int ln, Mut m) {
    float acc = 0.0f;
    for (int q = 0; q < NU; ++q) {
        const int k = m == M_DESC ? NU - 1 - q : q;
        float v = m == M_SLMT ? y[ln * NU + k] : y[k * STRIP + ln];
        const float es = escale ? escale[ids[k]] : 1.0f;
        if (m == M_WFIRST) { v = v * w[k]; if (escale) v = v * es; }
        else {
            if (escale && m != M_NOSCALE) v = v * es;
            v = v * w[k];
        }
        acc = m == M_ZEROINIT ? acc + v : (q == 0 ? v : acc + v);
    }
    return acc;
}
// the fused kernel's flow on the host: the study grid's local-array stores of the slot values yv[k][c], then per strip
// the tail sub-group: the window and fi first, combine on the local array, conv_out, stores, conv_save
template <class MAC, class MAC2>
void fused_flow(int SPW, int ORD, const std::vector<float> &yv, int E, const int32_t *ids, const dt::TailJob &t, MAC mac, MAC2 other, Mut m) {
    const int nwg = dt::groups(E, SPW);
    std::vector<float> slm((size_t)dt::slm_floats(SPW));
    for (int g = 0; g < nwg; ++g) {
        std::fill(slm.begin(), slm.end(), fb(POISON_B));
        for (int sgi = 0; sgi < dt::sg_per_wg(SPW); ++sgi) {
            const int b = dt::strip_of(g, sgi, nwg, SPW, ORD), k = dt::slot_of(sgi);
            for (int ln = 0; ln < 16; ++ln) slm[(size_t)dt::slm_store(sgi) + ln] = yv[(size_t)k * E + b * 16 + ln];
        }
        for (int sgi = 0; sgi < dt::sg_per_wg(SPW); ++sgi) {
            if (!dt::is_tail_sg(sgi)) continue;
            const int b = dt::strip_of(g, sgi, nwg, SPW, ORD), j = dt::strip_in_wg(sgi);
            for (int ln = 0; ln < 16; ++ln) {
                const int c = b * 16 + ln;
                float win[4];
                const float *sb = m == M_PARITY ? t.st_out : t.st_in;
                for (int i = 0; i < 3; ++i) win[i] = sb[dt::st_index(t.off, c, i)];
                const float fi = t.fi[c];
                const float *sp = slm.data() + dt::slm_tail_base(j);
                win[3] = m == M_NONE || m == M_PARITY || m == M_HIST || m == M_RESID || m == M_MAC
                             ? prod_combine(sp, t.escale, ids, t.w, NU, STRIP, 0, ln)
                             : mut_combine(sp, t.escale, ids, t.w, ln, m);
                const float o = m == M_MAC ? prod_conv_out(win, t.cw, c, nullptr, t.scale, other) : prod_conv_out(win, t.cw, c, nullptr, t.scale, mac);
                t.ffn_out[c] = o;
                t.out[c] = m == M_RESID ? fi + win[3] : fi + o;
                if (m == M_HIST)
                    for (int k = 0; k < 3; ++k) t.st_out[dt::st_index(t.off, c, k)] = win[k];
                else prod_conv_save(t.st_out, t.off, c, win);
            }
        }
    }
}

enum VSet { V_NORMAL, V_SPECIAL, V_ZERO, V_OVERFLOW, V_SUBN, V_N };
const char *const vname[V_N] = {"normal", "special", "zero", "overflow", "subnormal"};
enum ESet { E_NULL, E_NORMAL, E_SPECIAL, E_N };
float special(uint32_t h) {
    static const uint32_t sp[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x00400000u, 0x7F800000u, 0xFF800000u,
                                  0x7FC01234u, 0xFFC00042u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x00800000u, 0x3F800000u, 0xBF800000u, 0x0BADF00Du};
    return fb(sp[h % 16]);
}
struct TailCase {
    int E, off, SPW, ORD;
    std::vector<float> y, es, w, cw, fi, st[2];
    std::vector<int32_t> ids;
};
// expected = production over yk; got = the fused flow (mutant m); returns the number of differing words (all buffers)
template <class MAC, class MAC2> long run_tail(const TailCase &tc, MAC mac, MAC2 other, Mut m, bool use_es, uint64_t *dig) {
    const int E = tc.E, off = tc.off;
    const size_t G = 48, SN = (size_t)(off + E) * 3 + 64; // state buffer words (64 past the FFN states)
    long bad = 0;
    // two state copies per side: [0] = cpar 0's input, [1] its output; step 1 swaps them (reads step 0's history)
    std::vector<float> sp[2], sf[2];
    for (int p = 0; p < 2; ++p) {
        sp[p].assign(SN + 2 * G, fb(POISON_A));
        for (size_t i = 0; i < SN; ++i) sp[p][G + i] = tc.st[p][i];
        sf[p] = sp[p];
    }
    const float *es = use_es ? tc.es.data() : nullptr;
    for (int step = 0; step < 2; ++step) {
        const int cpar = step; // step 0 reads copy 0 and writes copy 1, step 1 the other way
        std::vector<float> fo_p(E + 2 * G, fb(POISON_A)), lo_p(E + 2 * G, fb(POISON_A)), fo_f(E + 2 * G, fb(POISON_B)), lo_f(E + 2 * G, fb(POISON_B));
        const std::vector<float> in_p = sp[cpar], in_f = sf[cpar];
        prod_ffn_tail(tc.y.data(), es, tc.ids.data(), tc.w.data(), NU, sp[cpar].data() + G, sp[cpar ^ 1].data() + G, off, tc.cw.data(), 0.4472135955f,
                      fo_p.data() + G, tc.fi.data(), lo_p.data() + G, E, 1, mac);
        dt::TailJob t{es, tc.w.data(), sf[cpar].data() + G, sf[cpar ^ 1].data() + G, off, tc.cw.data(), 0.4472135955f, fo_f.data() + G, tc.fi.data(), lo_f.data() + G};
        fused_flow(tc.SPW, tc.ORD, tc.y, E, tc.ids.data(), t, mac, other, m);
        // outputs equal; guards of each side keep its own poison
        for (int i = 0; i < E; ++i) {
            bad += bits(fo_p[G + i]) != bits(fo_f[G + i]);
            bad += bits(lo_p[G + i]) != bits(lo_f[G + i]);
        }
        for (size_t i = 0; i < G; ++i) {
            bad += (bits(fo_f[i]) != POISON_B) + (bits(fo_f[G + E + i]) != POISON_B) + (bits(lo_f[i]) != POISON_B) + (bits(lo_f[G + E + i]) != POISON_B);
            bad += (bits(fo_p[i]) != POISON_A) + (bits(lo_p[i]) != POISON_A);
        }
        // the state buffers word for word (both copies: the input unchanged, the output's FFN states equal, all else as before)
        for (int p = 0; p < 2; ++p)
            for (size_t i = 0; i < sp[p].size(); ++i) bad += bits(sp[p][i]) != bits(sf[p][i]);
        for (size_t i = 0; i < in_f.size(); ++i) bad += bits(in_f[i]) != bits(sf[cpar][i]);
        for (size_t i = 0; i < in_p.size(); ++i) bad += bits(in_p[i]) != bits(sp[cpar][i]);
        if (m == M_NONE) { // the header's oracle per channel
            long ob = 0;
            for (int c = 0; c < E; ++c) {
                float yv[NU], ev[NU];
                for (int k = 0; k < NU; ++k) { yv[k] = tc.y[(size_t)k * E + c]; ev[k] = es ? es[tc.ids[k]] : 1.0f; }
                const dt::TailOut r = dt::ref_channel(yv, es ? ev : nullptr, tc.w.data(), in_p.data() + G + dt::st_index(off, c, 0),
                                                      tc.cw.data() + (size_t)4 * c, 0.4472135955f, tc.fi[c], mac);
                ob += bits(r.ffn) != bits(fo_p[G + c]);
                ob += bits(r.out) != bits(lo_p[G + c]);
                for (int k = 0; k < 3; ++k) ob += bits(r.h[k]) != bits(sp[cpar ^ 1][G + dt::st_index(off, c, k)]);
            }
            CHECK(ob == 0, "dt::ref_channel differs from production in %ld words (E %d off %d step %d)", ob, E, off, step);
            if (dig) {
                *dig = digest_add(*dig, fo_p.data() + G, E);
                *dig = digest_add(*dig, lo_p.data() + G, E);
                *dig = digest_add(*dig, sp[cpar ^ 1].data() + G, SN);
            }
            words += (size_t)E * 5;
        }
    }
    return bad;
}
TailCase make_case(int E, int off, int SPW, int ORD, VSet vs, ESet esm, std::mt19937 &rng, const std::vector<float> *ytrue) {
    TailCase tc;
    tc.E = E; tc.off = off; tc.SPW = SPW; tc.ORD = ORD;
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<int> pool(128);
    std::iota(pool.begin(), pool.end(), 0);
    std::shuffle(pool.begin(), pool.end(), rng);
    tc.ids.assign(pool.begin(), pool.begin() + NU);
    tc.y.resize((size_t)NU * E);
    for (size_t i = 0; i < tc.y.size(); ++i) {
        const uint32_t h = (uint32_t)rng();
        float v = ytrue && E == 2304 ? (*ytrue)[i] * 0.001f : nd(rng) * 0.05f;
        switch (vs) {
        case V_SPECIAL: if (h % 7 == 0) v = special(h >> 3); break;
        case V_ZERO: v = 0.0f; break; // every slot +0 (with -0 weights below: -0 per slot, so the combine is -0 only from slot 0's start)
        case V_OVERFLOW: v = (h % 2 ? 1.0f : -1.0f) * std::ldexp(1.0f + (float)(h % 97) / 97.0f, 120 + (int)(h % 8)); break;
        case V_SUBN: v = (h % 2 ? 1.0f : -1.0f) * std::ldexp((float)(h % 1000 + 1), -149 + (int)(h % 12)); break;
        default: break;
        }
        tc.y[i] = v;
    }
    tc.w.resize(NU);
    float s = 0.0f;
    for (int k = 0; k < NU; ++k) { tc.w[k] = 1.0f / (1.0f + std::exp(-(1.0f + nd(rng)))); s += tc.w[k]; }
    s = s * 1.0f + 1e-20f;
    for (int k = 0; k < NU; ++k) tc.w[k] = (tc.w[k] / s) * 2.5f;
    if (vs == V_ZERO) for (int k = 0; k < NU; ++k) tc.w[k] = -0.0f; // +0 x -0 = -0 per slot: the combine is -0 (slot 0 start)
    if (vs == V_SPECIAL) { tc.w[2] = -0.0f; tc.w[5] = std::ldexp(1.0f, -130); }
    tc.es.resize(128);
    for (int e = 0; e < 128; ++e) {
        tc.es[e] = 0.5f + 0.01f * (float)(rng() % 200);
        if (esm == E_SPECIAL && e % 5 == 0) tc.es[e] = special((uint32_t)rng());
    }
    if (esm == E_SPECIAL) { tc.es[tc.ids[1]] = -0.0f; tc.es[tc.ids[3]] = std::ldexp(1.0f, -140); tc.es[tc.ids[6]] = 3.0e38f; }
    tc.cw.resize((size_t)4 * E);
    for (size_t i = 0; i < tc.cw.size(); ++i) {
        tc.cw[i] = nd(rng) * 0.5f;
        if (vs == V_SPECIAL && i % 53 == 7) tc.cw[i] = (i % 2) ? -0.0f : 0.0f;
    }
    tc.fi.resize(E);
    for (int c = 0; c < E; ++c) {
        tc.fi[c] = nd(rng) * 4.0f;
        if (vs == V_SPECIAL && c % 11 == 3) tc.fi[c] = special((uint32_t)rng());
        if (vs == V_ZERO) tc.fi[c] = c % 2 ? -0.0f : 0.0f;
    }
    const size_t SN = (size_t)(off + E) * 3 + 64;
    for (int p = 0; p < 2; ++p) {
        tc.st[p].resize(SN);
        for (size_t i = 0; i < SN; ++i) {
            const uint32_t h = (uint32_t)rng();
            tc.st[p][i] = i < (size_t)off * 3 || i >= (size_t)(off + E) * 3 ? fb(0x7F900000u + (uint32_t)(p << 16) + (uint32_t)(i & 0xFFFF)) : nd(rng) * 0.5f;
            if (vs == V_SPECIAL && i % 13 == 1 && i >= (size_t)off * 3 && i < (size_t)(off + E) * 3) tc.st[p][i] = special(h);
            if (vs == V_ZERO && i >= (size_t)off * 3 && i < (size_t)(off + E) * 3) tc.st[p][i] = h % 2 ? -0.0f : 0.0f;
        }
    }
    return tc;
}
void test_tail(const std::vector<float> &ytrue, uint64_t dig[2]) {
    std::mt19937 rng(2026);
    long mut_hits[M_N] = {0};
    long zero_witness = 0;
    for (int off : {4352, 0, 17})
        for (int v = 0; v < V_N; ++v)
            for (int esm = 0; esm < E_N; ++esm)
                for (int lay = 0; lay < 4; ++lay) {
                    const int SPW = 1 + (lay & 1), ORD = lay >> 1;
                    const TailCase tc = make_case(2304, off, SPW, ORD, (VSet)v, (ESet)esm, rng, &ytrue);
                    const bool use_es = esm != E_NULL;
                    ++cases;
                    const long b0 = run_tail(tc, dt::MacFma{}, dt::MacSep{}, M_NONE, use_es, &dig[0]);
                    const long b1 = run_tail(tc, dt::MacSep{}, dt::MacFma{}, M_NONE, use_es, &dig[1]);
                    const long b2 = run_tail(tc, dt::MacBuild{}, dt::MacFma{}, M_NONE, use_es, nullptr);
                    CHECK(b0 == 0 && b1 == 0 && b2 == 0, "tail off %d %s es %d SPW %d ORD %d: %ld / %ld / %ld words differ (fma / sep / build)", off,
                          vname[v], esm, SPW, ORD, b0, b1, b2);
                    if (v == V_ZERO) { // the -0 witness: every saved combine (history word 3) is -0
                        std::vector<float> fo(2304), lo(2304), s1 = tc.st[1];
                        prod_ffn_tail(tc.y.data(), use_es ? tc.es.data() : nullptr, tc.ids.data(), tc.w.data(), NU, tc.st[0].data(), s1.data(), off,
                                      tc.cw.data(), 0.4472135955f, fo.data(), tc.fi.data(), lo.data(), 2304, 1, dt::MacBuild{});
                        long nz = 0;
                        for (int c = 0; c < 2304; ++c) nz += bits(s1[dt::st_index(off, c, 2)]) == 0x80000000u;
                        if (esm != E_SPECIAL) CHECK(nz == 2304, "-0 witness: %ld of 2304 history words are -0", nz);
                        zero_witness += nz;
                    }
                    if (off == 4352 && lay < 2)
                        for (int m = 1; m < M_N; ++m) {
                            if (m == M_NOSCALE && !use_es) continue;
                            if (m == M_WFIRST && !use_es) continue;
                            mut_hits[m] += run_tail(tc, dt::MacBuild{}, std::conditional_t<std::is_same_v<dt::MacBuild, dt::MacFma>, dt::MacSep, dt::MacFma>{},
                                                    (Mut)m, use_es, nullptr);
                        }
                }
    for (int m = 1; m < M_N; ++m) CHECK(mut_hits[m] > 0, "sensitivity: mutant '%s' changed no word", mname[m]);
    std::printf("tail: -0 witness history words %ld; mutants caught:", zero_witness);
    for (int m = 1; m < M_N; ++m) std::printf(" %s %ld,", mname[m], mut_hits[m]);
    std::printf("\n");
}
} // namespace

int main() {
#ifdef INK_NO_FMA
    std::puts("build mode=INK_NO_FMA (dt::MacBuild = MacSep)");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacSep>, "MacBuild");
#else
    std::puts("build mode=fma (dt::MacBuild = MacFma)");
    static_assert(std::is_same_v<dt::MacBuild, dt::MacFma>, "MacBuild");
#endif
    { // a product whose separate rounding differs from the fused one: no contraction of MacSep in this build
        const float a = 1.0f + 0x1p-12f, acc = -(1.0f + 0x1p-11f);
        const float f = dt::MacFma{}(acc, a, a), s = dt::MacSep{}(acc, a, a);
        CHECK(bits(f) == bits(0x1p-24f) && bits(s) == 0u, "MacFma %a MacSep %a (expected 0x1p-24 and 0)", (double)f, (double)s);
    }
    test_plan();
    std::vector<int32_t> ids = {93, 4, 127, 60, 17, 0, 88, 41};
    std::vector<float> ytrue;
    test_down_grid(ytrue, ids);
    uint64_t dig[2] = {0xCBF29CE484222325ull, 0xCBF29CE484222325ull};
    test_tail(ytrue, dig);
    std::printf("DIGEST fma %016llx sep %016llx\n", (unsigned long long)dig[0], (unsigned long long)dig[1]);
    std::printf("%s: %ld cases, %llu words compared, %d failures\n", fails ? "FAIL" : "PASS", cases, (unsigned long long)words, fails);
    return fails ? 1 : 0;
}
