// test_ctl_out_pack64: host-only checks of src/ctl_out_pack64.hpp (Round 16 rank 2). No SYCL, no device.
// The two kernel arms run through the header's own run_host / run_plan_host (the same detail::item / row_dots the card
// kernels run). They are compared with a verbatim host copy of multi.hpp CtlRows<true>::operator() on the K_F32H
// rows, every 32-bit word strictly (NaN sign and payload included, every data set). Compared: the raw gain / forget
// dot values (DotOp) and the op's outputs (HostCtlOp: CtlOp's expression with std::tanh).
// Configurations: nm = 1, 2, 3; M = 1..8; shared / separate cur and x pointers; ldx 64 / 72 / 0 / 128; work-group
// sizes 16 / 64 / 256 / 768; value sets with +-0, subnormals, cancellation, Inf, NaN payloads, sNaN and signed-zero
// chunk sums.
// Every arm, the incumbent copy included, runs twice, into outputs poisoned with 0x7fc0beef and with 0x7fc0cafe, and
// each run must equal the incumbent run with the same poison. A word that a run never writes therefore differs in
// one of the two runs, even where the expected value is a NaN.
// Also checked: the packed layout (bijection, a 64-byte line per row group and pair); repack_word (the device
// repack's body) against the value-level host reference; every pointer / alignment / shape / overlap guard,
// including the whole weight slot; the Plan's immutability; the work-item mapping. Mutants must each change some
// bit. Operand-order mutants are among them, visible only in NaN payloads. The dropped zero padding is the one
// equivalence in INK_NO_FMA builds, checked as such.
// NaN payloads on the host: the header's host primitives (detail::add / mul / fma3) and this file's own (r_add /
// r_mul / r_fma, written separately) give the first NaN operand in source order, quieted. Plain + / * / std::fma at
// -O2 let GCC choose the surviving payload per inlining site, by the register order of commutative operands. That
// was the cause of the former 24,464 (FMA) / 1,115,209 (INK_NO_FMA) payload differences. The source operand order
// was identical, and -O0 builds gave 0.
// Build both, from inkling2 (UBSan fatal; both must report 0 failures):
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fsanitize=address,undefined -fno-sanitize-recover=all
//       tools/test_ctl_out_pack64.cpp -o /tmp/test_ctl_out_pack64 && /tmp/test_ctl_out_pack64
//   (again with -DINK_NO_FMA)
// INK_CTL64_HOST_ONLY is defined for the header include only; afterwards it is undefined again, or left as the
// command line defined it.
#ifdef INK_CTL64_HOST_ONLY
#include "../src/ctl_out_pack64.hpp"
#else
#define INK_CTL64_HOST_ONLY
#include "../src/ctl_out_pack64.hpp"
#undef INK_CTL64_HOST_ONLY
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
using namespace ink::ctl64;

#ifdef INK_NO_FMA
const char *const BUILD = "INK_NO_FMA";
constexpr bool FMA_BUILD = false;
#else
const char *const BUILD = "fma";
constexpr bool FMA_BUILD = true;
#endif

long checks = 0, failures = 0;
void check(bool ok, const std::string &what) {
    ++checks;
    if (!ok && ++failures <= 60) std::printf("FAIL: %s\n", what.c_str());
}
uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }
float fbits(uint32_t u) { return std::bit_cast<float>(u); }
float even_ref(uint32_t w) { return fbits(w << 16); }
float odd_ref(uint32_t w) { return fbits(w & 0xFFFF0000u); }
// native IEEE-754 host arithmetic (compiled with -ffp-contract=off): independent incumbent reference matching
// CtlRows<true> (multi.hpp) and formats.hpp's ink::mac(acc, a, b) verbatim. noinline keeps register operand order
// deterministic for native addss/mulss without any synthetic NaN-selection wrapper.
bool nan_bits(uint32_t u) { return (u & 0x7F800000u) == 0x7F800000u && (u & 0x007FFFFFu) != 0; }
[[gnu::noinline]] float r_add(float a, float b) { return a + b; }
[[gnu::noinline]] float r_mul(float a, float b) { return a * b; }
[[gnu::noinline]] float r_fma(float a, float b, float c) { return std::fma(a, b, c); }
[[gnu::noinline]] float mac_fma(float acc, float a, float b) { return r_fma(a, b, acc); }
[[gnu::noinline]] float mac_sep(float acc, float a, float b) {
    const float p = r_mul(a, b);
    return r_add(acc, p);
}
[[gnu::noinline]] float mac_ref(float acc, float a, float b) { return FMA_BUILD ? mac_fma(acc, a, b) : mac_sep(acc, a, b); }

// 64-byte aligned storage of T (no other effective type is ever used on it)
template <class T> struct ABuf {
    T *p = nullptr;
    size_t n = 0;
    explicit ABuf(size_t count) : n(count) {
        p = static_cast<T *>(::operator new[](std::max<size_t>(count, 1) * sizeof(T), std::align_val_t{64}));
        std::fill(p, p + std::max<size_t>(count, 1), T{});
    }
    ~ABuf() { ::operator delete[](p, std::align_val_t{64}); }
    ABuf(const ABuf &) = delete;
    ABuf &operator=(const ABuf &) = delete;
    T &operator[](size_t i) { return p[i]; }
    const T &operator[](size_t i) const { return p[i]; }
};

// a certified member's FP32 slot: words [0, PACK_WORDS) the K_F32H rows (row r, word p = h[2p] | h[2p + 1] << 16),
// words [PACK_WORDS, 2 PACK_WORDS) the packed copy (written by repack_word, the device repack's body)
struct Slot {
    ABuf<uint32_t> w{F32_BYTES / 4};
    const uint8_t *bytes() const { return reinterpret_cast<const uint8_t *>(w.p); }
    void set(int r, int col, uint16_t h) {
        uint32_t &x = w[(size_t)r * WORDS + col / 2];
        x = col & 1 ? ((x & 0xFFFFu) | ((uint32_t)h << 16)) : ((x & 0xFFFF0000u) | h);
    }
    void repack() {
        for (size_t i = 0; i < PACK_WORDS; ++i) repack_word(w.p, w.p + PACK_WORDS, i);
    }
};

// CtlOp's expression (gemv2.hpp) with std::tanh, operation by operation in its source order (the operand-order rule)
struct HostCtlOp {
    const float *cur = nullptr, *msg = nullptr;
    float *y = nullptr;
    int n = ROWS;
    void operator()(int k, int i, float g, float f) const {
        const size_t j = (size_t)k * n + i;
        const float fo = std::tanh(f), ga = std::tanh(g);
        y[j] = r_add(r_mul(r_add(r_mul(fo, -1.0f), 1.0f), cur[j]), r_mul(ga, msg[j])); // (fo * -1 + 1) * cur + ga * msg
    }
};
// DotOp plus a visit count per (token, row)
struct CountOp {
    float *g = nullptr, *f = nullptr;
    int n = ROWS;
    int *cnt = nullptr;
    void operator()(int k, int i, float gv, float fv) const {
        const size_t j = (size_t)k * n + i;
        g[j] = gv;
        f[j] = fv;
        ++cnt[j];
    }
};

// ---- multi.hpp CtlRows<true>::operator(), verbatim but for the op type, load_x32 (a plain copy of 32 floats) and the ----
// ---- operand-order rule's r_add / mac_ref for +, mac (every operand where CtlRows<true> writes it) ---------------------
template <class Op> struct IJob {
    const uint8_t *A, *B;
    size_t rb;
    int rows, cols;
    const float *x;
    Op op;
    int sg0;
    int ldx = 0;
};
template <class Op> struct IJobs {
    IJob<Op> j[4];
    int nj = 0, nsg = 0;
    int nt = 1;
};
template <class Op> void incumbent_item(const IJobs<Op> &m, int s0) {
    constexpr int SG = 16;
    if (s0 >= m.nsg * m.nt) return;
    const int t = s0 / m.nsg, s = s0 - t * m.nsg;
    int k = 0;
    for (int i = 1; i < 4; ++i)
        if (i < m.nj && m.j[i].sg0 <= s) k = i;
    const IJob<Op> &g = m.j[k];
    const int r = s - g.sg0, nc = g.cols / 32;
    const float *xt = g.x + (size_t)t * g.ldx;
    float va[SG], vb[SG];
    for (int l = 0; l < SG; ++l) { va[l] = 0.0f; vb[l] = 0.0f; }
    for (int c = 0; c < nc; ++c) {
        float xs[32];
        for (int i = 0; i < 32; ++i) xs[i] = xt[32 * c + i];
        for (int j = 0; j < 2; ++j) {
            float sm = 0.0f;
            const uint32_t *wr = (const uint32_t *)((j ? g.B : g.A) + (size_t)r * g.rb) + 16 * c;
            for (int q = 0; q < 4; ++q) {
                uint32_t v[4];
                for (int kk = 0; kk < 4; ++kk) v[kk] = wr[4 * q + kk];
                for (int kk = 0; kk < 4; ++kk) {
                    sm = mac_ref(sm, even_ref(v[kk]), xs[8 * q + 2 * kk]);
                    sm = mac_ref(sm, odd_ref(v[kk]), xs[8 * q + 2 * kk + 1]);
                }
            }
            if (j) vb[c % SG] = r_add(vb[c % SG], sm); else va[c % SG] = r_add(va[c % SG], sm);
        }
    }
    for (int off = SG / 2; off > 0; off >>= 1) {
        float ta[SG], tb[SG];
        for (int l = 0; l < SG; ++l) { ta[l] = r_add(va[l], va[l ^ off]); tb[l] = r_add(vb[l], vb[l ^ off]); }
        for (int l = 0; l < SG; ++l) { va[l] = ta[l]; vb[l] = tb[l]; }
    }
    g.op(t, r, va[0], vb[0]);
}
// control_multi's ctl_add: job j = module j, sg0 = j * rows, rb = 128 (K_F32H), the gain's rows and cols
template <class Op> IJobs<Op> incumbent_jobs(const JobsT<Op> &jb) {
    IJobs<Op> m;
    for (int k = 0; k < jb.nm; ++k) {
        IJob<Op> &g = m.j[m.nj++];
        g.A = jb.m[k].g; g.B = jb.m[k].f; g.rb = 2 * COLS; g.rows = ROWS; g.cols = COLS; g.x = jb.m[k].x; g.op = jb.m[k].op;
        g.sg0 = m.nsg; g.ldx = jb.m[k].ldx;
        m.nsg += ROWS;
    }
    m.nt = jb.nt;
    return m;
}
template <class Op> void run_incumbent(const JobsT<Op> &jb) {
    const IJobs<Op> m = incumbent_jobs(jb);
    for (int s0 = 0; s0 < m.nsg * m.nt; ++s0) incumbent_item(m, s0);
}

// ---- mutants of the PACK16 arm (each changes one property the invariant names) ------------------------------------------
// The two operand-order mutants (x * w instead of w * x; v[l ^ off] + v[l]) change only which NaN payload survives
// where two NaNs meet. The strict comparison sees exactly that.
// (Not a mutant: lane + chunk vs chunk + lane. Each lane gets one chunk on a +0.0f that is never a NaN, so both orders
// give the same bits.)
enum Mut { M_NONE, M_ONE_CHAIN, M_NO_ZERO_PAD, M_SWAP_EVEN_ODD, M_PACK_INDEX, M_OTHER_MAC, M_REVERSE_TERMS, M_LDX, M_JOB0,
           M_X_CHUNK, M_SWAP_MAC_OPERANDS, M_SWAP_BUTTERFLY_OPERANDS, M_COUNT };
const char *mut_name(int m) {
    static const char *n[] = {"none", "one 64-term chain", "no zero-padded lanes (g = c0 + c1)", "even/odd swapped",
                              "packed index transposed", "the other mac (FMA <-> rounded product)", "terms in reverse order",
                              "ldx ignored (t * 64)", "module 0's weights for every module", "chunk 1 reads x[0..31]",
                              "mac multiplicands swapped (x * w)", "butterfly operands swapped (v[l^off] + v[l])"};
    return n[m];
}
float mut_butterfly(const float *cs, int mu) {
    if (mu == M_NO_ZERO_PAD) return r_add(cs[0], cs[1]);
    float v[16];
    for (float &e : v) e = 0.0f;
    v[0] = r_add(v[0], cs[0]);
    v[1] = r_add(v[1], cs[1]);
    for (int off = 8; off > 0; off >>= 1) {
        float t[16];
        for (int l = 0; l < 16; ++l) t[l] = mu == M_SWAP_BUTTERFLY_OPERANDS ? r_add(v[l ^ off], v[l]) : r_add(v[l], v[l ^ off]);
        for (int l = 0; l < 16; ++l) v[l] = t[l];
    }
    return v[0];
}
template <class Op> void mutant_item(const JobsT<Op> &jb, int s0, int mu) {
    const Item it = item_of(s0, jb.nm);
    const ModT<Op> &m = jb.m[it.k];
    const ModT<Op> &mw = jb.m[mu == M_JOB0 ? 0 : it.k];
    const float *xt = m.x + (size_t)it.t * (mu == M_LDX ? (size_t)COLS : (size_t)m.ldx);
    float res[2];
    for (int j = 0; j < 2; ++j) {
        const uint32_t *P = reinterpret_cast<const uint32_t *>(j ? mw.f : mw.g) + PACK_WORDS;
        auto word = [&](int p) {
            if (mu == M_PACK_INDEX) return P[((size_t)(it.r / 16) * 16 + (size_t)(it.r % 16)) * 32 + p];
            return P[pack_index(it.r, p)];
        };
        auto mc = [&](float acc, float a, float b) { return (mu == M_OTHER_MAC) != FMA_BUILD ? mac_fma(acc, a, b) : mac_sep(acc, a, b); };
        float cs[2];
        if (mu == M_ONE_CHAIN) {
            float sm = 0.0f;
            for (int p = 0; p < 32; ++p) {
                sm = mc(sm, even_ref(word(p)), xt[2 * p]);
                sm = mc(sm, odd_ref(word(p)), xt[2 * p + 1]);
            }
            cs[0] = sm;
            cs[1] = 0.0f;
        } else {
            for (int c = 0; c < 2; ++c) {
                float sm = 0.0f;
                for (int i = 0; i < 16; ++i) {
                    const int w = mu == M_REVERSE_TERMS ? 15 - i : i, p = 16 * c + w;
                    const float e = even_ref(word(p)), o = odd_ref(word(p));
                    const int xp = mu == M_X_CHUNK ? w : p; // (chunk 1 with chunk 0's inputs)
                    const float xe = xt[2 * xp], xo = xt[2 * xp + 1];
                    if (mu == M_SWAP_EVEN_ODD) { sm = mc(sm, e, xo); sm = mc(sm, o, xe); }
                    else if (mu == M_REVERSE_TERMS) { sm = mc(sm, o, xo); sm = mc(sm, e, xe); }
                    else if (mu == M_SWAP_MAC_OPERANDS) { sm = mc(sm, xe, e); sm = mc(sm, xo, o); }
                    else { sm = mc(sm, e, xe); sm = mc(sm, o, xo); }
                }
                cs[c] = sm;
            }
        }
        res[j] = mut_butterfly(cs, mu);
    }
    m.op(it.t, it.r, res[0], res[1]);
}

// ---- data ------------------------------------------------------------------------------------------------------------
// D_EDGE: one NaN, the platform's default NaN (what Inf - Inf gives). D_PAYLOAD / D_NANORDER: mixed payloads, both
// signs and signalling NaNs, also where two NaNs meet. Every set is compared strictly, word for word.
enum Data { D_RANDOM, D_EDGE, D_CANCEL, D_NEGZERO, D_ZERO, D_PAYLOAD, D_NANORDER, D_COUNT };
const char *data_name(int d) {
    static const char *n[] = {"random", "edge (+-0, subnormal, Inf, default NaN)", "cancellation", "signed-zero chunk sums",
                              "all-zero inputs", "NaN payloads + sNaN", "NaN payload order"};
    return n[d];
}
uint32_t default_nan() {
    volatile float inf = INFINITY;
    const float n = inf - inf;
    return bits(n);
}
constexpr uint16_t W_EDGE[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x007F, 0x807F, 0x0080, 0x3F80, 0xBF80, 0x7F7F, 0xFF7F,
                               0x7F80, 0xFF80, 0x7FC0, 0x7FC1, 0xFFC0, 0x7F81, 0xFF81, 0x3C00, 0xC2F7};
constexpr uint32_t X_EDGE[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x80000001u, 0x007FFFFFu, 0x807FFFFFu, 0x00800000u,
                               0x3F800000u, 0xBF800000u, 0x7F7FFFFFu, 0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u,
                               0x7FC00001u, 0xFFC12345u, 0x7FA00001u, 0x3E9A3D71u, 0xC4D2B3F1u};
uint16_t hi16(float v) { return (uint16_t)(bits(v) >> 16); }
// D_EDGE: every NaN of the pools replaced by the default NaN (quiet; low halfword zero on x86 and on the card)
uint16_t edge_w(size_t i, int data) {
    const uint16_t h = W_EDGE[i % (sizeof W_EDGE / sizeof W_EDGE[0])];
    if (data == D_EDGE && std::isnan(fbits((uint32_t)h << 16))) return (uint16_t)(default_nan() >> 16);
    return h;
}
float edge_x(size_t i, int data) {
    const uint32_t u = X_EDGE[i % (sizeof X_EDGE / sizeof X_EDGE[0])];
    if (data == D_EDGE && std::isnan(fbits(u))) return fbits(default_nan());
    return fbits(u);
}

void fill_weights(Slot &s, int data, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.0f, 0.05f);
    std::uniform_int_distribution<int> u(0, 1 << 20);
    for (int r = 0; r < ROWS; ++r)
        for (int c = 0; c < COLS; ++c) {
            uint16_t h = hi16(nd(rng));
            switch (data) {
            case D_EDGE: case D_PAYLOAD: if (u(rng) % 7 == 0) h = edge_w((size_t)u(rng), data); break;
            case D_CANCEL: h = hi16((u(rng) & 1 ? 1.0f : -1.0f) * std::ldexp(1.0f + (u(rng) % 128) / 128.0f, -(u(rng) % 4))); break;
            case D_NEGZERO: h = (r % 3 == 0) ? 0x0000 : (uint16_t)(1 + u(rng) % 0x7F); break; // tiny positive subnormals / zeros
            case D_NANORDER:
                if (r % 4 == 1 && c == 5) h = 0x7FC1;          // chunk 0 NaN payload 0x41
                if (r % 4 == 1 && c == 40) h = 0x7FC2;         // chunk 1 NaN payload 0x42
                if (r % 4 == 2 && c == 7) h = 0xFFC3;
                if (r % 4 == 2 && c == 63) h = 0x7F81;         // signalling in the upper half
                if (r % 4 == 3 && c == 2) h = 0x7F80;          // Inf * 0 below gives NaN too
                break;
            default: break;
            }
            s.set(r, c, h);
        }
    s.repack();
}
void fill_x(float *x, size_t n, int data, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> u(0, 1 << 20);
    for (size_t i = 0; i < n; ++i) {
        float v = nd(rng);
        switch (data) {
        case D_EDGE: case D_PAYLOAD: if (u(rng) % 5 == 0) v = edge_x((size_t)u(rng), data); break;
        case D_CANCEL: v = (i % 64) < 48 ? (u(rng) & 1 ? 1.0f : -1.0f) * std::ldexp(1.0f, 60 + u(rng) % 8) + nd(rng) : nd(rng) * 1e-3f; break;
        case D_NEGZERO: v = -fbits(1u + (uint32_t)(u(rng) % 4)); break;  // tiny negative subnormals: products underflow to -0 (FMA)
        case D_NANORDER: if (i % 64 == 2) v = 0.0f; break;
        case D_ZERO: v = (i & 1) ? -0.0f : 0.0f; break;
        default: break;
        }
        x[i] = v;
    }
}
void fill_act(float *a, size_t n, int data, std::mt19937 &rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> u(0, 1 << 20);
    for (size_t i = 0; i < n; ++i) {
        float v = nd(rng);
        if ((data == D_EDGE || data == D_PAYLOAD) && u(rng) % 9 == 0) v = edge_x((size_t)u(rng), data);
        a[i] = v;
    }
}

// one configuration's buffers: nm modules' weights, x (shared or not), cur (shared or not), msg; outputs per arm
struct Config {
    int nm = 3, nt = 1, ldx = 64, wg = 64, data = D_RANDOM;
    bool share_x = false, share_cur = false;
};
struct Bufs {
    std::vector<std::unique_ptr<Slot>> g, f;
    std::vector<std::unique_ptr<ABuf<float>>> x, cur, msg;
};
void make_bufs(Bufs &b, const Config &c, uint32_t seed) {
    std::mt19937 rng(seed);
    const size_t xn = (size_t)(c.nt - 1) * c.ldx + COLS, an = (size_t)c.nt * ROWS;
    for (int k = 0; k < c.nm; ++k) {
        b.g.emplace_back(new Slot);
        b.f.emplace_back(new Slot);
        fill_weights(*b.g.back(), c.data, rng);
        fill_weights(*b.f.back(), c.data, rng);
        if (k == 0 || !c.share_x) { b.x.emplace_back(new ABuf<float>(xn)); fill_x(b.x.back()->p, xn, c.data, rng); }
        if (k == 0 || !c.share_cur) { b.cur.emplace_back(new ABuf<float>(an)); fill_act(b.cur.back()->p, an, c.data, rng); }
        b.msg.emplace_back(new ABuf<float>(an));
        fill_act(b.msg.back()->p, an, c.data, rng);
    }
}
template <class Op> JobsT<Op> make_jobs(const Bufs &b, const Config &c, const std::vector<Op> &ops) {
    JobsT<Op> jb;
    jb.nm = c.nm; jb.nt = c.nt; jb.wg = c.wg;
    for (int k = 0; k < c.nm; ++k) {
        jb.m[k].g = b.g[k]->bytes();
        jb.m[k].f = b.f[k]->bytes();
        jb.m[k].x = b.x[c.share_x ? 0 : k]->p;
        jb.m[k].ldx = c.ldx;
        jb.m[k].op = ops[k];
    }
    return jb;
}
// outputs of one arm: y (HostCtlOp) and g / f / visit counts (CountOp), per module, poisoned first
struct Outs {
    std::vector<std::unique_ptr<ABuf<float>>> y, g, f;
    std::vector<std::unique_ptr<ABuf<int>>> cnt;
    Outs(const Config &c, uint32_t poison) {
        const size_t an = (size_t)c.nt * ROWS;
        for (int k = 0; k < c.nm; ++k) {
            y.emplace_back(new ABuf<float>(an)); g.emplace_back(new ABuf<float>(an)); f.emplace_back(new ABuf<float>(an));
            cnt.emplace_back(new ABuf<int>(an));
            for (size_t i = 0; i < an; ++i) { y.back()->p[i] = fbits(poison); g.back()->p[i] = fbits(poison); f.back()->p[i] = fbits(poison); }
        }
    }
};
std::vector<HostCtlOp> ctl_ops(const Bufs &b, const Config &c, Outs &o) {
    std::vector<HostCtlOp> v;
    for (int k = 0; k < c.nm; ++k) v.push_back(HostCtlOp{b.cur[c.share_cur ? 0 : k]->p, b.msg[k]->p, o.y[k]->p, ROWS});
    return v;
}
std::vector<CountOp> dot_ops(const Config &c, Outs &o) {
    std::vector<CountOp> v;
    for (int k = 0; k < c.nm; ++k) v.push_back(CountOp{o.g[k]->p, o.f[k]->p, ROWS, o.cnt[k]->p});
    return v;
}
// arm: 0 incumbent copy, 1 ORIG, 2 PACK16 (run_host, or with via_plan make_plan + run_plan_host: run()'s path),
// 10 + mu: mutant mu of PACK16
void run_arm(int arm, const Bufs &b, const Config &c, Outs &o, bool via_plan = false) {
    const JobsT<HostCtlOp> jc = make_jobs(b, c, ctl_ops(b, c, o));
    const JobsT<CountOp> jd = make_jobs(b, c, dot_ops(c, o));
    if (arm == 0) { run_incumbent(jc); run_incumbent(jd); }
    else if ((arm == CTL64_ORIG || arm == CTL64_PACK16) && via_plan) { run_plan_host(make_plan(jc, arm)); run_plan_host(make_plan(jd, arm)); }
    else if (arm == CTL64_ORIG) { run_host<CTL64_ORIG>(jc); run_host<CTL64_ORIG>(jd); }
    else if (arm == CTL64_PACK16) { run_host<CTL64_PACK16>(jc); run_host<CTL64_PACK16>(jd); }
    else {
        validate(jc, CTL64_PACK16);
        for (int s0 = 0; s0 < c.nt * c.nm * ROWS; ++s0) { mutant_item(jc, s0, arm - 10); mutant_item(jd, s0, arm - 10); }
    }
}
// strict differences between a reference's outputs and an arm's (y, g, f): every unequal 32-bit word, NaN sign and
// payload included; nan_both = how many of those have NaNs on both sides (reported; must be 0 like the rest); visits:
// (token, row) values not visited exactly once by either side; first: the first unequal word
struct Diff {
    size_t words = 0, nan_both = 0, visits = 0;
    std::string first;
};
Diff diffs(const Config &c, const Outs &a, const Outs &b, bool count_visits) {
    const size_t an = (size_t)c.nt * ROWS;
    Diff d;
    auto one = [&](const char *out, int k, size_t i, uint32_t want, uint32_t got) {
        if (want == got) return;
        ++d.words;
        d.nan_both += nan_bits(want) && nan_bits(got);
        if (d.first.empty()) {
            char s[160];
            std::snprintf(s, sizeof s, "first: %s module %d token %zu row %zu: want %08x got %08x", out, k, i / ROWS, i % ROWS, want, got);
            d.first = s;
        }
    };
    for (int k = 0; k < c.nm; ++k)
        for (size_t i = 0; i < an; ++i) {
            one("y", k, i, bits(a.y[k]->p[i]), bits(b.y[k]->p[i]));
            one("gain dot", k, i, bits(a.g[k]->p[i]), bits(b.g[k]->p[i]));
            one("forget dot", k, i, bits(a.f[k]->p[i]), bits(b.f[k]->p[i]));
            if (count_visits) d.visits += (a.cnt[k]->p[i] != 1) + (b.cnt[k]->p[i] != 1);
        }
    return d;
}
// the outputs (g, f, y per (module, token, row)) into an FNV-1a/64 digest
void mix_outs(uint64_t &h, const Config &c, const Outs &o) {
    const size_t an = (size_t)c.nt * ROWS;
    for (int k = 0; k < c.nm; ++k)
        for (size_t i = 0; i < an; ++i)
            for (uint32_t w : {bits(o.g[k]->p[i]), bits(o.f[k]->p[i]), bits(o.y[k]->p[i])})
                for (int b = 0; b < 4; ++b) {
                    h ^= (w >> (8 * b)) & 0xffu;
                    h *= 1099511628211ull;
                }
}
constexpr uint32_t POISON[2] = {0x7FC0BEEFu, 0x7FC0CAFEu};
size_t words_total = 0, nan_both_total = 0;
uint64_t dig_arm[3] = {14695981039346656037ull, 14695981039346656037ull, 14695981039346656037ull}; // incumbent, ORIG, PACK16
std::string cfg_name(const Config &c) {
    char s[200];
    std::snprintf(s, sizeof s, "data=%s nm=%d M=%d ldx=%d wg=%d share_x=%d share_cur=%d", data_name(c.data), c.nm, c.nt, c.ldx,
                  c.wg, (int)c.share_x, (int)c.share_cur);
    return s;
}

// ---- the tests ---------------------------------------------------------------------------------------------------------
void test_constants() {
    check(HI16_BYTES == 294912 && F32_BYTES == 589824 && PACK_OFFSET == HI16_BYTES && PACK_WORDS == 73728, "slot constants");
    check(ROWS == 2304 && COLS == 64 && NC == 2 && WORDS == 32 && VL == 16, "shape constants");
    for (uint32_t w : {0x00000000u, 0x80007FC1u, 0x7F80FF81u, 0x12345678u, 0xFFFFFFFFu})
        check(bits(ink::cert::f32_even_from_pair(w)) == bits(even_ref(w)) && bits(ink::cert::f32_odd_from_pair(w)) == bits(odd_ref(w)),
              "cert pair decoder = halfword << 16");
}
// the header's host primitives (detail::add / detail::mac) against independent native arithmetic on every pair /
// triple of a value pool with +-0, subnormals, +-Inf, quiet and signalling NaNs of both signs and several payloads
void test_primitives() {
    const uint32_t pool[] = {0x00000000u, 0x80000000u, 0x00000001u, 0x807FFFFFu, 0x3F800000u, 0xBF800000u, 0x7F7FFFFFu,
                             0xFF7FFFFFu, 0x7F800000u, 0xFF800000u, 0x7FC00000u, 0xFFC00000u, 0x7FC00001u, 0xFFC12345u,
                             0x7FA00001u, 0xFF800001u, 0x7FFFFFFFu, 0x3E9A3D71u, 0xC4D2B3F1u, 0x00800000u};
    const size_t n = sizeof pool / sizeof pool[0];
    size_t bad_add = 0, bad_mac = 0;
    for (size_t i = 0; i < n; ++i)
        for (size_t j = 0; j < n; ++j) {
            const float a = fbits(pool[i]), b = fbits(pool[j]);
            bad_add += bits(detail::add(a, b)) != bits(r_add(a, b));
            for (size_t k = 0; k < n; ++k) {
                const float c = fbits(pool[k]);
                bad_mac += bits(detail::mac(c, a, b)) != bits(mac_ref(c, a, b));
            }
        }
    check(bad_add == 0 && bad_mac == 0,
          "header host primitives = native IEEE arithmetic on all pool pairs / triples (" + std::to_string(bad_add + bad_mac) + " differ)");
    // explicit multi-NaN probe (weight 0x7fc10000, x 0xffc12345, acc +0.0f) must match native std::fma / acc + (a * b)
    const float w_nan = fbits(0x7FC10000u), x_nan = fbits(0xFFC12345u);
    check(bits(detail::mac(0.0f, w_nan, x_nan)) == bits(mac_ref(0.0f, w_nan, x_nan)),
          "multi-NaN mac matches native arithmetic");
    volatile float inf = INFINITY;
    check(bits(detail::add(inf, -inf)) == bits(inf - inf) &&
              bits(detail::mac(1.0f, (float)inf, 0.0f)) == bits(mac_ref(1.0f, (float)inf, 0.0f)),
          "invalid operations match native default NaN");
}
void test_layout() {
    std::vector<int> seen(PACK_WORDS, 0);
    bool ok = true, inv = true, line = true;
    for (int r = 0; r < ROWS; ++r)
        for (int p = 0; p < WORDS; ++p) {
            const size_t i = pack_index(r, p);
            if (i >= PACK_WORDS) { ok = false; continue; }
            ++seen[i];
            inv = inv && pack_source(i) == (size_t)r * WORDS + p;
            // the 16 rows of a row group read one pair from 16 consecutive words of one 64-byte line
            if (r % 16 == 0) line = line && i % 16 == 0;
            else line = line && i == pack_index(r - 1, p) + 1;
        }
    check(ok && std::all_of(seen.begin(), seen.end(), [](int v) { return v == 1; }), "pack_index is a bijection onto 73,728 words");
    check(inv, "pack_source inverts pack_index");
    check(line, "each (row group, pair) is one aligned 16-word line");
    // item_of = CtlRows' (t, job, row) for every work-item
    bool map_ok = true;
    for (int nm = 1; nm <= 3; ++nm)
        for (int nt = 1; nt <= 8; ++nt) {
            const int nsg = nm * ROWS;
            for (int s0 = 0; s0 < nsg * nt; ++s0) {
                const int t = s0 / nsg, s = s0 - t * nsg;
                int k = 0;
                for (int i = 1; i < 4; ++i) if (i < nm && i * ROWS <= s) k = i;
                const Item it = item_of(s0, nm);
                map_ok = map_ok && it.t == t && it.k == k && it.r == s - k * ROWS;
            }
        }
    check(map_ok, "item_of matches CtlRows' work-item order for nm 1..3, M 1..8");
}
// a Plan whose old public fields could still be written (must be false: they are private, and arm() is a function)
template <class P> concept PlanPokeable = requires(P &p) { p.jb; } || requires(P &p) { p.jb_; } || requires(P &p) { p.arm = 0; } ||
                                          requires(P &p) { p.checked; } || requires(P &p) { p.arm_; };
template <class F> bool throws(F &&f) {
    try { f(); } catch (const std::invalid_argument &) { return true; }
    return false;
}
void test_repack() {
    std::mt19937 rng(0x51ab);
    Slot a, b;
    std::uniform_int_distribution<uint32_t> u;
    for (size_t i = 0; i < PACK_WORDS; ++i) a.w[i] = b.w[i] = u(rng);
    for (size_t i = 0; i < 64; ++i) a.w[i] = b.w[i] = (uint32_t)W_EDGE[i % 20] | ((uint32_t)W_EDGE[(i + 7) % 20] << 16);
    for (size_t i = PACK_WORDS; i < 2 * PACK_WORDS; ++i) { a.w[i] = 0xA5A5A5A5u; b.w[i] = 0x5A5A5A5Au; }
    std::vector<uint32_t> first(a.w.p, a.w.p + PACK_WORDS);
    a.repack(); b.repack();
    ABuf<uint32_t> ref(PACK_WORDS);
    repack_host(reinterpret_cast<const uint16_t *>(a.w.p), ref.p, ROWS, COLS);
    size_t bad = 0, unwritten = 0, moved = 0;
    for (size_t i = 0; i < PACK_WORDS; ++i) {
        bad += a.w[PACK_WORDS + i] != ref[i];
        unwritten += a.w[PACK_WORDS + i] != b.w[PACK_WORDS + i];
        moved += a.w[i] != first[i];
    }
    check(bad == 0, "repack_word = value-level repack_host for all 73,728 words (" + std::to_string(bad) + " differ)");
    check(unwritten == 0, "every packed word written (two poisons agree)");
    check(moved == 0, "the K_F32H first half is untouched by the repack");
    // the transposed-index mutant moves words
    size_t mut = 0;
    for (int r = 0; r < ROWS; ++r)
        for (int p = 0; p < WORDS; ++p) mut += ref[((size_t)(r / 16) * 16 + (size_t)(r % 16)) * 32 + p] != ref[pack_index(r, p)];
    check(mut > 0, "repack mutant (transposed index) detected");
    // guards
    const uint16_t *src = reinterpret_cast<const uint16_t *>(a.w.p);
    uint32_t *home = a.w.p + PACK_WORDS;
    check(!throws([&] { check_repack(src, home, ROWS, COLS); }), "repack accepts the slot's second half");
    check(throws([&] { check_repack(nullptr, home, ROWS, COLS); }), "repack rejects null source");
    check(throws([&] { check_repack(src, nullptr, ROWS, COLS); }), "repack rejects null destination");
    for (int rows : {0, -16, 16, 2288, 2320, 4608}) check(throws([&] { check_repack(src, home, rows, COLS); }), "repack rejects rows " + std::to_string(rows));
    for (int cols : {0, 32, 63, 65, 128}) check(throws([&] { check_repack(src, home, ROWS, cols); }), "repack rejects cols " + std::to_string(cols));
    check(throws([&] { check_repack(src + 2, home, ROWS, COLS); }), "repack rejects a misaligned source");
    check(throws([&] { check_repack(src, home + 1, ROWS, COLS); }), "repack rejects a misaligned destination");
    check(throws([&] { check_repack(src, a.w.p + 16, ROWS, COLS); }), "repack rejects overlapping source / destination");
    check(throws([&] { check_repack(src, a.w.p + PACK_WORDS - 16, ROWS, COLS); }), "repack rejects a destination overlapping the rows' end");
    check(throws([&] { repack_host(src, a.w.p, ROWS, COLS); }), "repack_host rejects in-place");
    check(!throws([&] { check_home(a.w.p, F32_BYTES); }), "home accepts a full FP32 slot");
    check(throws([&] { check_home(nullptr, F32_BYTES); }), "home rejects null");
    check(throws([&] { check_home(a.w.p, F32_BYTES - 4); }), "home rejects a short slot");
    check(throws([&] { check_home(reinterpret_cast<const uint8_t *>(a.w.p) + 4, F32_BYTES); }), "home rejects a misaligned slot");
}
void test_validate() {
    Config c;
    c.nm = 3; c.nt = 4;
    Bufs b;
    make_bufs(b, c, 7);
    Outs o(c, 0x7FC0DEADu);
    const JobsT<HostCtlOp> ok = make_jobs(b, c, ctl_ops(b, c, o));
    check(!throws([&] { validate(ok, CTL64_ORIG); validate(ok, CTL64_PACK16); }), "validate accepts the engine shape");
    auto rej = [&](const char *what, const std::function<void(JobsT<HostCtlOp> &)> &mut, int arm = CTL64_PACK16) {
        JobsT<HostCtlOp> j = ok;
        mut(j);
        check(throws([&] { validate(j, arm); }), std::string("validate rejects ") + what);
    };
    rej("arm 0", [](auto &) {}, CTL64_INCUMBENT);
    rej("arm 3", [](auto &) {}, 3);
    rej("nm 0", [](auto &j) { j.nm = 0; });
    rej("nm 4", [](auto &j) { j.nm = 4; });
    rej("nm -1", [](auto &j) { j.nm = -1; });
    rej("M 0", [](auto &j) { j.nt = 0; });
    rej("M 9", [](auto &j) { j.nt = 9; });
    for (int wg : {0, 8, 24, 100, 1152, 2304, -64}) rej(("wg " + std::to_string(wg)).c_str(), [wg](auto &j) { j.wg = wg; });
    rej("null gain", [](auto &j) { j.m[1].g = nullptr; });
    rej("null forget", [](auto &j) { j.m[2].f = nullptr; });
    rej("misaligned gain", [](auto &j) { j.m[0].g += 16; });
    rej("misaligned forget", [](auto &j) { j.m[1].f += 2; });
    rej("null x", [](auto &j) { j.m[0].x = nullptr; });
    rej("misaligned x", [](auto &j) { j.m[2].x += 1; });
    rej("negative ldx", [](auto &j) { j.m[0].ldx = -64; });
    rej("ldx 32 at M > 1", [](auto &j) { j.m[0].ldx = 32; });
    rej("ldx 66 at M > 1", [](auto &j) { j.m[1].ldx = 66; });
    rej("null cur", [](auto &j) { j.m[1].op.cur = nullptr; });
    rej("null msg", [](auto &j) { j.m[2].op.msg = nullptr; });
    rej("null y", [](auto &j) { j.m[0].op.y = nullptr; });
    rej("misaligned cur", [](auto &j) { j.m[0].op.cur = reinterpret_cast<const float *>(reinterpret_cast<const char *>(j.m[0].op.cur) + 1); });
    rej("op.n 2048", [](auto &j) { j.m[0].op.n = 2048; });
    rej("y on its own cur", [](auto &j) { j.m[0].op.y = const_cast<float *>(j.m[0].op.cur); });
    rej("y on another module's msg", [](auto &j) { j.m[0].op.y = const_cast<float *>(j.m[2].op.msg) + 100; });
    rej("y on x", [](auto &j) { j.m[1].op.y = const_cast<float *>(j.m[1].x); });
    // the whole weight slot is protected for both arms: the K_F32H rows (ORIG's, and every engine reader's) and the
    // packed copy (PACK16's)
    auto slot_at = [](const uint8_t *slot, size_t byte) { return reinterpret_cast<float *>(const_cast<uint8_t *>(slot) + byte); };
    for (int arm : {CTL64_ORIG, CTL64_PACK16}) {
        const std::string an = std::string(" (") + arm_name(arm) + ")";
        rej(("y on a gain's packed half" + an).c_str(), [&](auto &j) { j.m[1].op.y = slot_at(j.m[0].g, PACK_OFFSET); }, arm);
        rej(("y on a forget's packed half" + an).c_str(), [&](auto &j) { j.m[0].op.y = slot_at(j.m[2].f, PACK_OFFSET + 4096); }, arm);
        rej(("y on a forget's rows" + an).c_str(), [&](auto &j) { j.m[1].op.y = slot_at(j.m[2].f, 0); }, arm);
        rej(("y on a gain's rows' last word" + an).c_str(), [&](auto &j) { j.m[2].op.y = slot_at(j.m[1].g, PACK_OFFSET - 4); }, arm);
        rej(("y on a slot's last word" + an).c_str(), [&](auto &j) { j.m[0].op.y = slot_at(j.m[1].f, F32_BYTES - 4); }, arm);
    }
    rej("two y overlapping", [](auto &j) { j.m[2].op.y = j.m[1].op.y + 5; });
    // read-only sharing is fine: one cur and one x for all modules
    {
        JobsT<HostCtlOp> j = ok;
        j.m[1].op.cur = j.m[2].op.cur = j.m[0].op.cur;
        j.m[1].x = j.m[2].x = j.m[0].x;
        check(!throws([&] { validate(j, CTL64_ORIG); validate(j, CTL64_PACK16); }), "validate accepts shared cur and x");
        j.m[1].op.y = slot_at(j.m[0].g, PACK_OFFSET);
        check(throws([&] { validate(j, CTL64_ORIG); }), "ORIG rejects an output in the packed half (PACK16's weights)");
        check(throws([&] { validate(j, CTL64_PACK16); }), "PACK16 rejects an output in the packed half it reads");
        j.m[1].op.y = slot_at(j.m[0].g, 0);
        check(throws([&] { validate(j, CTL64_PACK16); }), "PACK16 rejects an output in the K_F32H rows (ORIG's and the engine's)");
    }
    // the slot's edges: an output ending exactly at a slot's first byte, or starting exactly past its last, is accepted
    {
        const size_t vw = (size_t)c.nt * ROWS, sw = F32_BYTES / 4;
        ABuf<uint32_t> after(sw + vw), before(vw + sw);
        for (int arm : {CTL64_ORIG, CTL64_PACK16}) {
            const std::string an = std::string(" (") + arm_name(arm) + ")";
            JobsT<HostCtlOp> j = ok;
            j.m[0].g = reinterpret_cast<const uint8_t *>(after.p);
            j.m[0].op.y = reinterpret_cast<float *>(after.p + sw);
            check(!throws([&] { validate(j, arm); }), "an output right after a slot is accepted" + an);
            j.m[0].op.y = reinterpret_cast<float *>(after.p + sw - 1);
            check(throws([&] { validate(j, arm); }), "an output from a slot's last word is rejected" + an);
            j = ok;
            j.m[2].f = reinterpret_cast<const uint8_t *>(before.p + vw);
            j.m[2].op.y = reinterpret_cast<float *>(before.p);
            check(!throws([&] { validate(j, arm); }), "an output right before a slot is accepted" + an);
            j.m[2].f = reinterpret_cast<const uint8_t *>(before.p + vw - 16);
            check(throws([&] { validate(j, arm); }), "an output reaching a slot's first word is rejected" + an);
        }
    }
    {
        JobsT<HostCtlOp> j = ok;
        j.nt = 1;
        j.m[0].ldx = 0;
        j.m[1].ldx = 3; // unused at M = 1 (control(): ldx 0)
        check(!throws([&] { validate(j, CTL64_PACK16); }), "M = 1 ignores ldx >= 0");
        j.nt = 2;
        j.m[1].ldx = 0;
        check(!throws([&] { validate(j, CTL64_PACK16); }), "M > 1 accepts ldx 0 (one x for every token)");
    }
    {
        Outs od(c, 0);
        JobsT<CountOp> j = make_jobs(b, c, dot_ops(c, od));
        check(!throws([&] { validate(j, CTL64_PACK16); }), "validate accepts the dot op");
        j.m[0].op.f = j.m[0].op.g + 10;
        check(throws([&] { validate(j, CTL64_PACK16); }), "validate rejects overlapping dot outputs");
        j = make_jobs(b, c, dot_ops(c, od));
        j.m[2].op.g = nullptr;
        check(throws([&] { validate(j, CTL64_PACK16); }), "validate rejects a null dot output");
        j = make_jobs(b, c, dot_ops(c, od));
        j.m[1].op.f = slot_at(j.m[1].g, PACK_OFFSET);
        check(throws([&] { validate(j, CTL64_ORIG); }), "ORIG rejects a dot output in a packed half");
    }
    // a Plan: made only by make_plan (which validates), read-only afterwards
    {
        using P = Plan<HostCtlOp>;
        static_assert(!std::is_default_constructible_v<P>, "a Plan comes only from make_plan");
        static_assert(!std::is_constructible_v<P, const JobsT<HostCtlOp> &, int>, "no public unvalidated constructor");
        static_assert(!PlanPokeable<P>, "no public jobs / arm / checked members to write");
        static_assert(std::is_same_v<decltype(std::declval<const P &>().jobs()), JobsT<HostCtlOp>>, "jobs() returns a copy");
        static_assert(std::is_same_v<decltype(std::declval<const P &>().arm()), int>, "arm() returns a copy");
        for (int arm : {CTL64_ORIG, CTL64_PACK16}) {
            const P p = make_plan(ok, arm);
            check(p.arm() == arm && p.jobs().nm == ok.nm && p.jobs().nt == ok.nt && p.jobs().m[2].g == ok.m[2].g,
                  std::string("make_plan keeps the validated jobs (") + arm_name(arm) + ")");
            JobsT<HostCtlOp> copy = p.jobs();
            copy.m[0].g = nullptr;
            copy.m[1].op.y = nullptr;
            check(copy.m[0].g == nullptr && p.jobs().m[0].g == ok.m[0].g && p.jobs().m[1].op.y == ok.m[1].op.y,
                  "changing a copy of jobs() leaves the plan validated");
            JobsT<HostCtlOp> bad = ok;
            bad.m[1].op.msg = nullptr;
            check(throws([&] { (void)make_plan(bad, arm); }), std::string("make_plan rejects what validate rejects (") + arm_name(arm) + ")");
            bad = ok;
            bad.m[0].op.y = slot_at(bad.m[0].f, PACK_OFFSET);
            check(throws([&] { (void)make_plan(bad, arm); }), std::string("make_plan rejects an output in a packed half (") + arm_name(arm) + ")");
        }
        check(throws([&] { (void)make_plan(ok, CTL64_INCUMBENT); }) && throws([&] { (void)make_plan(ok, 3); }), "make_plan rejects arms 0 and 3");
    }
}
size_t n_configs = 0, n_values = 0;
std::string diff_text(const Diff &d) {
    return std::to_string(d.words) + " words differ (" + std::to_string(d.nan_both) + " NaN vs NaN), " + std::to_string(d.visits) +
           " visit faults" + (d.first.empty() ? "" : "; " + d.first);
}
void equivalence(const Config &c, uint32_t seed) {
    Bufs b;
    make_bufs(b, c, seed);
    const size_t xn = (size_t)(c.nt - 1) * c.ldx + COLS, an = (size_t)c.nt * ROWS;
    auto snapshot = [&] {
        std::vector<float> v;
        for (const auto &x : b.x) v.insert(v.end(), x->p, x->p + xn);
        for (const auto *set : {&b.cur, &b.msg})
            for (const auto &a : *set) v.insert(v.end(), a->p, a->p + an);
        std::vector<uint32_t> w(v.size());
        for (size_t i = 0; i < v.size(); ++i) w[i] = bits(v[i]);
        return w;
    };
    const std::vector<uint32_t> inputs = snapshot();
    // the incumbent copy under both poisons: equal word for word, so it wrote every word, and its values are the reference
    Outs r0(c, POISON[0]), r1(c, POISON[1]);
    run_arm(0, b, c, r0);
    run_arm(0, b, c, r1);
    const Diff dr = diffs(c, r0, r1, true);
    check(dr.words == 0 && dr.visits == 0, "CtlRows<true> copy, poison 7fc0beef vs 7fc0cafe: " + cfg_name(c) + ": " + diff_text(dr));
    words_total += dr.words + dr.visits;
    nan_both_total += dr.nan_both;
    mix_outs(dig_arm[0], c, r0);
    for (int arm : {CTL64_ORIG, CTL64_PACK16})
        for (int p = 0; p < 2; ++p) {
            Outs o(c, POISON[p]);
            run_arm(arm, b, c, o, p == 1); // poison 0: run_host; poison 1: make_plan + run_plan_host (run()'s path)
            const Diff d = diffs(c, p ? r1 : r0, o, true);
            char pz[64];
            std::snprintf(pz, sizeof pz, " (poison %08x, %s)", POISON[p], p ? "plan" : "run_host");
            check(d.words == 0 && d.visits == 0, std::string(arm_name(arm)) + pz + " == CtlRows<true>: " + cfg_name(c) + ": " + diff_text(d));
            words_total += d.words + d.visits;
            nan_both_total += d.nan_both;
            if (p == 0) mix_outs(dig_arm[arm], c, o);
        }
    // the arms never wrote the inputs or the weights
    check(snapshot() == inputs, "x, cur and msg unchanged by every run: " + cfg_name(c));
    for (int k = 0; k < c.nm; ++k) {
        size_t moved = 0;
        for (size_t i = 0; i < PACK_WORDS; ++i)
            moved += b.g[k]->w[PACK_WORDS + i] != b.g[k]->w[pack_source(i)] || b.f[k]->w[PACK_WORDS + i] != b.f[k]->w[pack_source(i)];
        check(moved == 0, "packed copies still the rows' words after the runs");
    }
    ++n_configs;
    n_values += (size_t)c.nm * c.nt * ROWS;
}
void test_equivalence() {
    uint32_t seed = 1000;
    for (int data = 0; data < D_COUNT; ++data)
        for (int nm : {1, 3})
            for (int nt = 1; nt <= MAX_TOK; ++nt) {
                Config c;
                c.data = data; c.nm = nm; c.nt = nt;
                c.ldx = nt > 1 ? 64 : (nm == 1 ? 0 : 64); // control_multi: ldx = 64; control() (MLP, M = 1): ldx 0
                c.share_cur = nm == 3 && (nt % 2 == 0); // the swa layers' in[0] = in[1] = in[2]
                equivalence(c, seed++);
            }
    // pointer / stride / launch-shape variants
    for (int data : {D_RANDOM, D_EDGE, D_CANCEL})
        for (int nt : {1, 2, 8}) {
            Config c;
            c.data = data; c.nm = 2; c.nt = nt;
            equivalence(c, seed++);
            c.nm = 3; c.share_x = true; c.share_cur = true;
            equivalence(c, seed++);
            c.share_x = false; c.share_cur = false; c.ldx = 72; c.wg = 16;
            equivalence(c, seed++);
            c.ldx = 0; c.wg = 768;
            equivalence(c, seed++);
            c.nm = 1; c.ldx = 128; c.wg = 256;
            equivalence(c, seed++);
        }
}
void test_mutants() {
    // every mutant on one combined set: each data kind at nm = 3, M = 3, ldx 72 (the ldx mutant needs ldx != 64)
    std::vector<size_t> found(M_COUNT, 0), nan_only(M_COUNT, 0);
    uint32_t seed = 9000;
    for (int data = 0; data < D_COUNT; ++data) {
        Config c;
        c.data = data; c.nm = 3; c.nt = 3; c.ldx = 72;
        Bufs b;
        make_bufs(b, c, seed++);
        Outs r(c, POISON[0]);
        run_arm(0, b, c, r);
        for (int mu = 0; mu < M_COUNT; ++mu) {
            Outs m(c, POISON[1]); // (the other poison: M_NONE must also write every word)
            run_arm(10 + mu, b, c, m);
            const Diff d = diffs(c, r, m, false);
            found[mu] += d.words; // strict: a NaN payload difference is a detection
            nan_only[mu] += d.nan_both;
        }
    }
    check(found[M_NONE] == 0, "mutant framework without a mutation = CtlRows<true> word for word, every data set (" +
                                  std::to_string(found[M_NONE]) + " differ)");
    for (int mu = 1; mu < M_COUNT; ++mu) {
        if (mu == M_NO_ZERO_PAD && !FMA_BUILD) {
            // with a rounded product before each addition no chain from +0.0f can end at -0.0f, so 0.0f + c == c: the
            // padding is exactly the identity here (FMA builds: tiny negative products round to -0.0f; detected there)
            check(found[mu] == 0, std::string("mutant '") + mut_name(mu) + "' is an exact equivalence in INK_NO_FMA builds");
            std::printf("mutant %-48s equivalent in INK_NO_FMA (expected; detected in FMA builds)\n", mut_name(mu));
            continue;
        }
        check(found[mu] > 0, std::string("mutant '") + mut_name(mu) + "' detected");
        std::printf("mutant %-48s %8zu differing words (%zu of them NaN vs NaN)\n", mut_name(mu), found[mu], nan_only[mu]);
    }
}
} // namespace

int main() {
    try {
        std::printf("test_ctl_out_pack64 build=%s\n", BUILD);
        test_constants();
        test_primitives();
        test_layout();
        test_repack();
        test_validate();
        test_equivalence();
        test_mutants();
    } catch (const std::exception &e) {
        std::printf("FAIL: exception %s\n", e.what());
        ++failures;
    }
    check(dig_arm[1] == dig_arm[0] && dig_arm[2] == dig_arm[0], "ORIG and PACK16 digests = the incumbent's");
    std::printf("equivalence: %zu configurations (every data set, NaN payload sets included), %zu (token, row) values x 3 "
                "outputs (g, f, y) x 2 arms x 2 poisons vs CtlRows<true>, strict 32-bit words; default NaN %08x; differing words "
                "%zu, of them NaN vs NaN (payload) %zu\n",
                n_configs, n_values, default_nan(), words_total, nan_both_total);
    for (int a = 0; a < 3; ++a)
        std::printf("DIGEST build=%s fnv1a64(g, f, y; all data sets) %-13s = %016llx\n", BUILD, arm_name(a), (unsigned long long)dig_arm[a]);
    std::printf("test_ctl_out_pack64: %ld checks, %ld failures\n", checks, failures);
    return failures ? 1 : 0;
}
