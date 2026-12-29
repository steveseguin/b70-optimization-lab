// Wave-25G Track A: Card-5 test of the Q8 (per-head-row INT8 + FP32 scale) KV cache kernels of
// include/kernels/attention/xe2_swa_relpe_q8.hpp against the FP16 kernels of xe2_swa_relpe.hpp (Inkling-2-Mini geometry:
// HQ 24 / HKV 8 / HD 128, window 1024, rel extent 1024, nr 16, 4 taps).
//
// LOSSY experiment (compressed KV): the gate is relative L2 < 1.5e-2 vs FP16, no NaN / Inf, bitwise determinism, bitwise
// pack / unpack round trips, bitwise quantizer / dequantizer checks against a host model of the rule, and a double-precision
// CPU reference on the dequantized cache (kernel arithmetic only, no quantization error).
//
// Build (standalone, no build.sh):
//   source /opt/intel/oneapi/setvars.sh --force
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -fp-model=precise -ffp-contract=off \
//        -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//        -Iarcane/include -Iarcane/include/runtime -Iarcane/include/kernels/attention \
//        arcane/tests/test_w25g_swa_relpe_q8_gpu.cpp -o /tmp/test_w25g_swa_relpe_q8
// Run: ZE_AFFINITY_MASK=5 ZES_ENABLE_SYSMAN=1 timeout 180 /tmp/test_w25g_swa_relpe_q8 [--no-bench]
#include "../src/models/xe2_swa_relpe_q8.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
namespace sr = b70::swa_relpe;
namespace q8 = b70::swa_relpe_q8;
using sr::CacheMap;
using sr::CacheView;
using sr::Workspace;

constexpr int NH = 24, NKVH = 8, G = 3, HD = 128, KD = NKVH * HD, EXT = 1024, NR = 16, WIN = 1024, KT = 4;
constexpr int NSLOT = 32, VLD_FULL = 8960, STAGE = 2048, MAXB = 32, MAXM = 512;
constexpr size_t ST_SLOT = (size_t)2 * KD * (KT - 1);

int g_fail = 0;
void check(bool ok, const std::string &what) {
    if (!ok) { std::printf("FAIL %s\n", what.c_str()); ++g_fail; }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
    uint32_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return (uint32_t)(s >> 11); }
    float uni() { return (float)(next() & 0xFFFFFF) * (1.0f / 16777216.0f); }
    float nrm() { return (uni() + uni() + uni() + uni() - 2.0f) * 1.7320508f; }  // Irwin-Hall(4), variance 1
};

sycl::half to_half(float x) { return std::bit_cast<sycl::half>((_Float16)x); }  // host RTE (not host sycl::half(float))
float of_half(sycl::half h) { return (float)std::bit_cast<_Float16>(h); }

// host model of the Q8 rule
void hq_row(const float *x, size_t xs, int8_t *q, size_t qs, float *sc) {
    float am = 0.0f;
    for (int i = 0; i < HD; ++i) am = std::fmax(am, std::fabs(x[i * xs]));
    const bool nz = am > q8::Q8_TINY;
    const float s = nz ? am * (1.0f / 127.0f) : 0.0f, inv = nz ? 127.0f / am : 0.0f;
    for (int i = 0; i < HD; ++i) q[i * qs] = (int8_t)std::nearbyint(std::clamp(x[i * xs] * inv, -127.0f, 127.0f));
    *sc = s;
}

struct Dev {
    sycl::queue q;
    std::vector<void *> live;
    template <class T> T *alloc(size_t n) {
        T *p = sycl::malloc_device<T>(std::max<size_t>(n, 1), q);
        if (!p) throw std::runtime_error("device allocation");
        live.push_back(p);
        return p;
    }
    template <class T> T *up(const std::vector<T> &v) {
        T *p = alloc<T>(v.size());
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait();
        return p;
    }
    template <class T> void put(T *d, const std::vector<T> &v) { q.memcpy(d, v.data(), v.size() * sizeof(T)).wait(); }
    template <class T> std::vector<T> get(const T *d, size_t n) {
        std::vector<T> v(n);
        q.memcpy(v.data(), d, n * sizeof(T)).wait();
        return v;
    }
    ~Dev() {
        q.wait();
        for (void *p : live) sycl::free(p, q);
    }
};

std::vector<float> rnd(Rng &r, size_t n, float sd) {
    std::vector<float> v(n);
    for (auto &x : v) x = r.nrm() * sd;
    return v;
}
std::vector<float> uni(Rng &r, size_t n, float lo, float hi) {
    std::vector<float> v(n);
    for (auto &x : v) x = lo + (hi - lo) * r.uni();
    return v;
}

struct Err {
    double rel = 0.0, maxabs = 0.0;
    size_t bad = 0;
};
Err compare(const std::vector<float> &ref, const std::vector<float> &got) {
    double num = 0, den = 0;
    Err e;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) { ++e.bad; continue; }
        const double d = (double)got[i] - ref[i];
        num += d * d; den += (double)ref[i] * ref[i];
        e.maxabs = std::max(e.maxabs, std::fabs(d));
    }
    e.rel = std::sqrt(num / std::max(den, 1e-300));
    return e;
}
constexpr double GATE = 1.5e-2;

// ---- the FP16 and Q8 caches of the same values -------------------------------------------------------------------
struct Caches {
    bool ring9 = false;
    int vld = 0;
    size_t slot_halves = 0;
    sycl::half *K16 = nullptr, *V16 = nullptr;
    q8::WideCacheQ8 kv;
    sr::WideCache f16() const { return sr::WideCache{K16, V16, slot_halves, vld, ring9}; }
};
Caches make_caches(Dev &d, bool ring9, int vld, Rng &r, const std::vector<float> &kchan) {
    Caches c;
    c.ring9 = ring9; c.vld = vld; c.slot_halves = (size_t)vld * KD;
    c.K16 = d.alloc<sycl::half>(c.slot_halves * NSLOT);
    c.V16 = d.alloc<sycl::half>(c.slot_halves * NSLOT);
    c.kv.vld = vld; c.kv.ring9 = ring9;
    c.kv.slot_elems = c.slot_halves; c.kv.slot_scales = (size_t)vld * NKVH;
    c.kv.K_q8 = d.alloc<int8_t>(c.kv.slot_elems * NSLOT);
    c.kv.Vt_q8 = d.alloc<int8_t>(c.kv.slot_elems * NSLOT);
    c.kv.K_sc = d.alloc<float>(c.kv.slot_scales * NSLOT);
    c.kv.V_sc = d.alloc<float>(c.kv.slot_scales * NSLOT);
    const size_t n = (size_t)vld * KD;
    std::vector<float> xk(n), xv(n);
    std::vector<sycl::half> hk(n), hv(n);
    std::vector<int8_t> qk(n), qv(n);
    std::vector<float> sk((size_t)vld * NKVH), sv((size_t)vld * NKVH);
    for (int s = 0; s < NSLOT; ++s) {
        for (size_t i = 0; i < n; ++i) { xk[i] = r.nrm() * kchan[i % KD]; xv[i] = r.nrm(); }
        for (int p = 0; p < vld; ++p)
            for (int c2 = 0; c2 < KD; ++c2) {
                hk[(size_t)p * KD + c2] = to_half(xk[(size_t)p * KD + c2]);
                hv[(size_t)c2 * vld + p] = to_half(xv[(size_t)p * KD + c2]);
            }
        for (int p = 0; p < vld; ++p)
            for (int h = 0; h < NKVH; ++h) {
                hq_row(&xk[(size_t)p * KD + h * HD], 1, &qk[(size_t)p * KD + h * HD], 1, &sk[(size_t)p * NKVH + h]);
                hq_row(&xv[(size_t)p * KD + h * HD], 1, &qv[(size_t)h * HD * vld + p], (size_t)vld, &sv[(size_t)h * vld + p]);
            }
        d.q.memcpy(c.K16 + s * c.slot_halves, hk.data(), n * 2).wait();
        d.q.memcpy(c.V16 + s * c.slot_halves, hv.data(), n * 2).wait();
        d.q.memcpy(c.kv.K_q8 + s * c.kv.slot_elems, qk.data(), n).wait();
        d.q.memcpy(c.kv.Vt_q8 + s * c.kv.slot_elems, qv.data(), n).wait();
        d.q.memcpy(c.kv.K_sc + s * c.kv.slot_scales, sk.data(), sk.size() * 4).wait();
        d.q.memcpy(c.kv.V_sc + s * c.kv.slot_scales, sv.data(), sv.size() * 4).wait();
    }
    return c;
}

// one slot's Q8 cache on the host
struct SlotQ8 {
    std::vector<int8_t> K, V;
    std::vector<float> Ks, Vs;
};
SlotQ8 get_slot(Dev &d, const q8::WideCacheQ8 &kv, int s) {
    SlotQ8 h;
    const size_t n = (size_t)kv.vld * KD, ns = (size_t)kv.vld * NKVH;
    h.K = d.get(kv.K_q8 + s * kv.slot_elems, n);
    h.V = d.get(kv.Vt_q8 + s * kv.slot_elems, n);
    h.Ks = d.get(kv.K_sc + s * kv.slot_scales, ns);
    h.Vs = d.get(kv.V_sc + s * kv.slot_scales, ns);
    return h;
}
int cpos(const q8::WideCacheQ8 &kv, int p) { return kv.ring9 ? sr::ring9_slot(p) : p; }

// double-precision attention of one row on the dequantized Q8 cache (keys [lo, p], the sink, the bias, the gate)
std::vector<double> cpu_row(const SlotQ8 &c, const q8::WideCacheQ8 &kv, const float *Q, const float *Rc, const float *rb,
                            const float *sink, const float *gate, int p, int win, float scale) {
    std::vector<double> out((size_t)NH * HD, 0.0);
    const int lo = win > 0 ? std::max(0, p - win + 1) : 0, vld = kv.vld;
    std::vector<double> s(p - lo + 1);
    for (int h = 0; h < NH; ++h) {
        const int kvh = h / G;
        double M = sink[h];
        for (int j = lo; j <= p; ++j) {
            const int cp = cpos(kv, j);
            double dot = 0;
            for (int i = 0; i < HD; ++i) dot += (double)Q[h * HD + i] * c.K[(size_t)cp * KD + kvh * HD + i];
            double v = dot * c.Ks[(size_t)cp * NKVH + kvh] * scale;
            const int dist = p - j;
            if (dist < EXT)
                for (int i = 0; i < NR; ++i) v += (double)rb[(size_t)dist * NR + i] * Rc[h * NR + i];
            s[j - lo] = v;
            M = std::max(M, v);
        }
        double den = std::exp(sink[h] - M);
        for (auto &v : s) { v = std::exp(v - M); den += v; }
        for (int ch = 0; ch < HD; ++ch) {
            double acc = 0;
            for (int j = lo; j <= p; ++j) {
                const int cp = cpos(kv, j);
                acc += s[j - lo] * c.V[(size_t)(kvh * HD + ch) * vld + cp] * c.Vs[(size_t)kvh * vld + cp];
            }
            out[(size_t)h * HD + ch] = acc / den / (1.0 + std::exp(-(double)gate[h * HD + ch]));
        }
    }
    return out;
}
double rel_vs_cpu(const std::vector<double> &ref, const float *got) {
    double num = 0, den = 0;
    for (size_t i = 0; i < ref.size(); ++i) { const double dd = got[i] - ref[i]; num += dd * dd; den += ref[i] * ref[i]; }
    return std::sqrt(num / std::max(den, 1e-300));
}

// ---- shared model parameters ----------------------------------------------------------------------------------------
struct Params {
    float *q_clip, *k_conv, *v_conv, *rel_clip, *rel_bias, *tau;
    std::vector<float> rel_bias_h;
    float qk_clip = 8.0f, rel_thr = 4.0f, eps = 1e-6f, scale = 1.0f / std::sqrt((float)HD);
};

struct Report {
    std::vector<std::string> lines;
    void add(const char *fmt, double a, double b = 0, double c = 0) {
        char buf[256];
        std::snprintf(buf, sizeof(buf), fmt, a, b, c);
        lines.push_back(buf);
        std::printf("%s\n", buf);
    }
};

// ---- wide decode parity: prep (FP16 vs Q8) + attention on the same rows -----------------------------------------
void wide_decode(Dev &d, Rng &r, const Params &P, Caches &C, const Workspace &ws, int B, const std::vector<int> &pos,
                 const char *tag) {
    const bool full = !C.ring9;
    std::vector<sr::WideRow> rows(B);
    int max_pos = 0;
    for (int i = 0; i < B; ++i) { rows[i] = sr::WideRow{i, pos[i % pos.size()], 0, 0}; max_pos = std::max(max_pos, rows[i].pos); }
    auto *drows = d.up(rows);
    const auto Qraw = rnd(r, (size_t)B * NH * HD, 1.0f), Kr = rnd(r, (size_t)B * KD, 1.0f), Vr = rnd(r, (size_t)B * KD, 1.0f);
    const auto R = rnd(r, (size_t)B * NH * NR, 1.0f), dyn = rnd(r, (size_t)B * NKVH * KT, 0.3f);
    const auto st0 = rnd(r, (size_t)2 * NSLOT * ST_SLOT, 1.0f);
    const auto sink = rnd(r, (size_t)B * NH, 1.0f), gate = rnd(r, (size_t)B * NH * HD, 1.0f);
    float *dKr = d.up(Kr), *dVr = d.up(Vr), *dR = d.up(R), *dDK = d.up(dyn), *dDV = d.up(dyn), *dsink = d.up(sink), *dgate = d.up(gate);
    float *Q16 = d.up(Qraw), *Q8a = d.up(Qraw), *st16 = d.up(st0), *st8 = d.up(st0);
    float *Rc16 = d.alloc<float>((size_t)B * NH * NR), *Rc8 = d.alloc<float>((size_t)B * NH * NR);
    float *o16 = d.alloc<float>((size_t)B * NH * HD), *o8 = d.alloc<float>((size_t)B * NH * HD), *o8b = d.alloc<float>((size_t)B * NH * HD);

    sr::WidePrepArgs pa{};
    pa.nrows = B; pa.nh = NH; pa.nkvh = NKVH; pa.nr = NR; pa.slots = NSLOT; pa.full = full; pa.tau = P.tau;
    pa.q_clip = P.q_clip; pa.qk_clip = P.qk_clip; pa.Kr = dKr; pa.Vr = dVr; pa.dynK = dDK; pa.dynV = dDV;
    pa.k_conv = P.k_conv; pa.v_conv = P.v_conv; pa.ktaps = KT; pa.kv_scale = 1.0f / std::sqrt((full ? 2.0f : 1.0f) * KT + 1.0f);
    pa.eps = P.eps; pa.st_slot = ST_SLOT; pa.st_app = 0; pa.R = dR; pa.rel_clip = P.rel_clip; pa.rel_clip_thr = P.rel_thr;
    pa.rows = drows;
    sr::WidePrepArgs p16 = pa;
    p16.Q = Q16; p16.st = st16; p16.Rc = Rc16; p16.kv = C.f16();
    q8::WidePrepQ8Args p8{pa, C.kv};
    p8.p.Q = Q8a; p8.p.st = st8; p8.p.Rc = Rc8;

    sr::WideAttnArgs ha{};
    ha.nrows = B; ha.nh = NH; ha.nkvh = NKVH; ha.win = full ? 0 : WIN; ha.ext = EXT; ha.scale = P.scale;
    ha.rel_bias = P.rel_bias; ha.nr = NR; ha.sink = dsink; ha.gate = dgate; ha.rows = drows;
    sr::WideAttnArgs a16 = ha;
    a16.Q = Q16; a16.Rc = Rc16; a16.kv = C.f16(); a16.out = o16;
    q8::WideAttnQ8Args a8{ha, C.kv};
    a8.h.Q = Q8a; a8.h.Rc = Rc8; a8.h.out = o8;

    sr::launch_wide_prep(d.q, p16);
    q8::launch_wide_prep_q8(d.q, p8);
    if (full) {
        sr::launch_wide_attn_full<G>(d.q, a16, ws, max_pos);
        q8::launch_wide_attn_full_q8<G>(d.q, a8, ws, max_pos);
    } else {
        sr::launch_wide_attn_window<G>(d.q, a16, max_pos);
        q8::launch_wide_attn_window_q8<G>(d.q, a8, max_pos);
    }
    // determinism: the Q8 prep (inputs reset) and attention again
    const auto slot0 = get_slot(d, C.kv, 0);
    d.put(Q8a, Qraw); d.put(st8, st0);
    q8::launch_wide_prep_q8(d.q, p8);
    a8.h.out = o8b;
    if (full) q8::launch_wide_attn_full_q8<G>(d.q, a8, ws, max_pos);
    else q8::launch_wide_attn_window_q8<G>(d.q, a8, max_pos);
    d.q.wait_and_throw();
    const auto slot0b = get_slot(d, C.kv, 0);
    const size_t no = (size_t)B * NH * HD;
    const auto h16 = d.get(o16, no), h8 = d.get(o8, no), h8b = d.get(o8b, no);
    const auto q16h = d.get(Q16, Qraw.size()), q8h = d.get(Q8a, Qraw.size());
    const auto rc16 = d.get(Rc16, (size_t)B * NH * NR), rc8 = d.get(Rc8, (size_t)B * NH * NR);
    const auto s16 = d.get(st16, st0.size()), s8 = d.get(st8, st0.size());
    const Err e = compare(h16, h8);
    const bool det = std::memcmp(h8.data(), h8b.data(), no * 4) == 0 && slot0.K == slot0b.K && slot0.V == slot0b.V &&
                     slot0.Ks == slot0b.Ks && slot0.Vs == slot0b.Vs;
    const bool same = q16h == q8h && rc16 == rc8 && s16 == s8;
    // the row's new K / V entries: dequantized Q8 vs the FP16 entries of the same prep (quantization error only)
    double qn = 0, qd = 0;
    bool q127 = true;
    for (int i = 0; i < std::min(B, 4); ++i) {
        const int s = rows[i].slot, cp = cpos(C.kv, rows[i].pos);
        const auto sq = get_slot(d, C.kv, s);
        const auto k16 = d.get(C.K16 + s * C.slot_halves + (size_t)cp * KD, KD);
        for (int h = 0; h < NKVH; ++h) {
            int mx = 0;
            for (int c2 = 0; c2 < HD; ++c2) {
                const double deq = (double)sq.K[(size_t)cp * KD + h * HD + c2] * sq.Ks[(size_t)cp * NKVH + h];
                const double ref = of_half(k16[h * HD + c2]);
                qn += (deq - ref) * (deq - ref); qd += ref * ref;
                mx = std::max(mx, std::abs((int)sq.K[(size_t)cp * KD + h * HD + c2]));
            }
            q127 = q127 && (mx == 127 || sq.Ks[(size_t)cp * NKVH + h] == 0.0f);
            int mv = 0;
            for (int c2 = 0; c2 < HD; ++c2) mv = std::max(mv, std::abs((int)sq.V[(size_t)(h * HD + c2) * C.vld + cp]));
            q127 = q127 && (mv == 127 || sq.Vs[(size_t)h * C.vld + cp] == 0.0f);
        }
    }
    // the kernels' arithmetic: a double CPU reference on the dequantized cache (first, middle, last row)
    double cpu = 0;
    for (int i : {0, B / 2, B - 1}) {
        const auto sq = get_slot(d, C.kv, rows[i].slot);
        const auto ref = cpu_row(sq, C.kv, &q8h[(size_t)i * NH * HD], &rc8[(size_t)i * NH * NR], P.rel_bias_h.data(),
                                 &sink[(size_t)i * NH], &gate[(size_t)i * NH * HD], rows[i].pos, full ? 0 : WIN, P.scale);
        cpu = std::max(cpu, rel_vs_cpu(ref, &h8[(size_t)i * NH * HD]));
    }
    const double kq = std::sqrt(qn / std::max(qd, 1e-300));
    std::printf("%-6s B=%2d max_pos=%5d  relL2(Q8 vs FP16)=%.3e maxabs=%.3e nonfinite=%zu  det=%d prep-shared-bitwise=%d "
                "Krow-quant-relL2=%.3e |q|max127=%d  cpu-ref-relL2=%.2e\n",
                tag, B, max_pos, e.rel, e.maxabs, e.bad, (int)det, (int)same, kq, (int)q127, cpu);
    check(e.rel < GATE && e.bad == 0, std::string(tag) + " parity B=" + std::to_string(B));
    check(det, std::string(tag) + " determinism");
    check(same, std::string(tag) + " prep Q/Rc/state bitwise");
    check(q127, std::string(tag) + " quantizer uses the full range");
    check(cpu < 1e-4, std::string(tag) + " CPU reference");
}

// ---- prompt chunks: ring9 (gather -> FP16 prep / attention on a staging ring -> commit) and full (Q8 prep + attention)
struct PromptIn {
    std::vector<float> Q, Kr, Vr, R, dyn, st, sink, gate, tau;
};
PromptIn prompt_inputs(Rng &r, int M) {
    PromptIn in;
    in.Q = rnd(r, (size_t)M * NH * HD, 1.0f); in.Kr = rnd(r, (size_t)M * KD, 1.0f); in.Vr = rnd(r, (size_t)M * KD, 1.0f);
    in.R = rnd(r, (size_t)M * NH * NR, 1.0f); in.dyn = rnd(r, (size_t)M * NKVH * KT, 0.3f);
    in.st = rnd(r, ST_SLOT, 1.0f); in.sink = rnd(r, (size_t)M * NH, 1.0f); in.gate = rnd(r, (size_t)M * NH * HD, 1.0f);
    in.tau = uni(r, M, 0.9f, 1.3f);
    return in;
}

sr::PrepArgs prep_args(const Params &P, int M, int pos0, bool full) {
    sr::PrepArgs a{};
    a.ntok = M; a.pos0 = pos0; a.nh = NH; a.nkvh = NKVH; a.nr = NR; a.ext = EXT; a.full = full; a.q_clip = P.q_clip;
    a.qk_clip = P.qk_clip; a.k_conv = P.k_conv; a.v_conv = P.v_conv; a.ktaps = KT;
    a.kv_scale = 1.0f / std::sqrt((full ? 2.0f : 1.0f) * KT + 1.0f); a.eps = P.eps; a.rel_clip = P.rel_clip;
    a.rel_clip_thr = P.rel_thr; a.rel_bias = P.rel_bias;
    return a;
}

void decode_after(Dev &d, Rng &r, const Params &P, Caches &C, const Workspace &ws, int slot, int p, const char *tag) {
    std::vector<sr::WideRow> rows{sr::WideRow{slot, p, 0, 0}};
    auto *drows = d.up(rows);
    float *Q = d.up(rnd(r, NH * HD, 0.6f)), *Rc = d.up(rnd(r, NH * NR, 0.3f)), *sink = d.up(rnd(r, NH, 1.0f));
    float *gate = d.up(rnd(r, NH * HD, 1.0f)), *o16 = d.alloc<float>(NH * HD), *o8 = d.alloc<float>(NH * HD);
    sr::WideAttnArgs a{};
    a.nrows = 1; a.nh = NH; a.nkvh = NKVH; a.win = C.ring9 ? WIN : 0; a.ext = EXT; a.scale = P.scale; a.Q = Q; a.Rc = Rc;
    a.rel_bias = P.rel_bias; a.nr = NR; a.sink = sink; a.gate = gate; a.rows = drows;
    sr::WideAttnArgs a16 = a;
    a16.kv = C.f16(); a16.out = o16;
    q8::WideAttnQ8Args a8{a, C.kv};
    a8.h.out = o8;
    if (C.ring9) { sr::launch_wide_attn_window<G>(d.q, a16, p); q8::launch_wide_attn_window_q8<G>(d.q, a8, p); }
    else { sr::launch_wide_attn_full<G>(d.q, a16, ws, p); q8::launch_wide_attn_full_q8<G>(d.q, a8, ws, p); }
    const Err e = compare(d.get(o16, NH * HD), d.get(o8, NH * HD));
    std::printf("    %s decode after the chunk (pos %d): relL2=%.3e nonfinite=%zu\n", tag, p, e.rel, e.bad);
    check(e.rel < GATE && e.bad == 0, std::string(tag) + " decode after chunk");
}

void prompt_ring9(Dev &d, Rng &r, const Params &P, Caches &C, const Workspace &ws, int pos0, int M) {
    const int slot = 5, lo = std::max(0, pos0 - WIN + 1), hi = pos0;
    const PromptIn in = prompt_inputs(r, M);
    sycl::half *sK16 = d.alloc<sycl::half>((size_t)STAGE * KD), *sV16 = d.alloc<sycl::half>((size_t)STAGE * KD);
    sycl::half *sK8 = d.alloc<sycl::half>((size_t)STAGE * KD), *sV8 = d.alloc<sycl::half>((size_t)STAGE * KD);
    const CacheView ring16{C.K16 + slot * C.slot_halves, C.V16 + slot * C.slot_halves, sr::RING9, CacheMap::ring9};
    const CacheView st16{sK16, sV16, STAGE, CacheMap::mask}, st8{sK8, sV8, STAGE, CacheMap::mask};
    float *Q16 = d.up(in.Q), *Q8a = d.up(in.Q), *Kr = d.up(in.Kr), *Vr = d.up(in.Vr), *R = d.up(in.R), *sti = d.up(in.st);
    float *sto16 = d.alloc<float>(ST_SLOT), *sto8 = d.alloc<float>(ST_SLOT), *sink = d.up(in.sink), *gate = d.up(in.gate);
    float *Rc16 = d.alloc<float>((size_t)M * NH * NR), *Rc8 = d.alloc<float>((size_t)M * NH * NR);
    float *o16 = d.alloc<float>((size_t)M * NH * HD), *o8 = d.alloc<float>((size_t)M * NH * HD);
    sr::launch_cache_copy(d.q, ring16, st16, lo, hi, KD);
    q8::launch_cache_gather_q8_to_f16(d.q, C.kv, slot, NKVH, st8, lo, hi);
    d.q.wait_and_throw();
    // gather: bitwise = half(float(q) * scale) of the slot's Q8 entries
    bool gat = true;
    if (hi > lo) {
        const auto sq = get_slot(d, C.kv, slot);
        const auto gk = d.get(sK8, (size_t)STAGE * KD), gv = d.get(sV8, (size_t)STAGE * KD);
        for (int p = lo; p < hi && gat; ++p) {
            const int cp = sr::ring9_slot(p), sp = p & (STAGE - 1);
            for (int c2 = 0; c2 < KD; ++c2) {
                const int h = c2 / HD;
                const sycl::half ek = to_half((float)sq.K[(size_t)cp * KD + c2] * sq.Ks[(size_t)cp * NKVH + h]);
                const sycl::half ev = to_half((float)sq.V[(size_t)c2 * sr::RING9 + cp] * sq.Vs[(size_t)h * sr::RING9 + cp]);
                if (std::memcmp(&ek, &gk[(size_t)sp * KD + c2], 2) || std::memcmp(&ev, &gv[(size_t)c2 * STAGE + sp], 2)) { gat = false; break; }
            }
        }
    }
    auto prep = [&](float *Q, float *Rc, float *sto, sycl::half *sK, sycl::half *sV) {
        sr::PrepArgs a = prep_args(P, M, pos0, false);
        a.Q = Q; a.Kr = Kr; a.Vr = Vr; a.st_in = sti; a.st_out = sto; a.Kc = sK; a.Vc = sV; a.vld = STAGE; a.km = STAGE - 1;
        a.R = R; a.Rc = Rc;
        sr::launch_prep(d.q, a);
    };
    auto attn = [&](float *Q, float *Rc, sycl::half *sK, sycl::half *sV, float *o) {
        sr::AttnArgs a{};
        a.ntok = M; a.pos0 = pos0; a.nh = NH; a.nkvh = NKVH; a.win = WIN; a.ext = EXT; a.scale = P.scale; a.Q = Q;
        a.K = sK; a.Vt = sV; a.vld = STAGE; a.km = STAGE - 1; a.Rc = Rc; a.rel_bias = P.rel_bias; a.nr = NR;
        a.sink = sink; a.gate = gate; a.out = o;
        sr::launch_attn_window<G>(d.q, a, ws);
    };
    prep(Q16, Rc16, sto16, sK16, sV16);
    attn(Q16, Rc16, sK16, sV16, o16);
    prep(Q8a, Rc8, sto8, sK8, sV8);
    attn(Q8a, Rc8, sK8, sV8, o8);
    sr::launch_cache_copy(d.q, st16, ring16, pos0, pos0 + M, KD);
    q8::launch_cache_commit_f16_to_q8(d.q, st8, C.kv, slot, NKVH, pos0, pos0 + M);
    d.q.wait_and_throw();
    const Err e = compare(d.get(o16, (size_t)M * NH * HD), d.get(o8, (size_t)M * NH * HD));
    // commit: bitwise = the host rule on the staged FP16 values
    bool com = true;
    {
        const auto sq = get_slot(d, C.kv, slot);
        const auto gk = d.get(sK8, (size_t)STAGE * KD), gv = d.get(sV8, (size_t)STAGE * KD);
        std::vector<float> xk(HD), xv(HD);
        int8_t qk[HD], qv[HD];
        for (int p = pos0; p < pos0 + M && com; ++p) {
            const int cp = sr::ring9_slot(p), sp = p & (STAGE - 1);
            for (int h = 0; h < NKVH; ++h) {
                float sk, sv;
                for (int c2 = 0; c2 < HD; ++c2) {
                    xk[c2] = of_half(gk[(size_t)sp * KD + h * HD + c2]);
                    xv[c2] = of_half(gv[(size_t)(h * HD + c2) * STAGE + sp]);
                }
                hq_row(xk.data(), 1, qk, 1, &sk);
                hq_row(xv.data(), 1, qv, 1, &sv);
                bool ok = std::memcmp(qk, &sq.K[(size_t)cp * KD + h * HD], HD) == 0 &&
                          std::memcmp(&sk, &sq.Ks[(size_t)cp * NKVH + h], 4) == 0 &&
                          std::memcmp(&sv, &sq.Vs[(size_t)h * sr::RING9 + cp], 4) == 0;
                for (int c2 = 0; c2 < HD; ++c2) ok = ok && qv[c2] == sq.V[(size_t)(h * HD + c2) * sr::RING9 + cp];
                if (!ok) { com = false; break; }
            }
        }
    }
    const bool shared = d.get(Q16, in.Q.size()) == d.get(Q8a, in.Q.size()) && d.get(sto16, ST_SLOT) == d.get(sto8, ST_SLOT);
    std::printf("ring9  M=%3d pos0=%4d  prompt relL2(Q8 window vs FP16)=%.3e nonfinite=%zu  gather-bitwise=%d "
                "commit-bitwise=%d shared-prep=%d\n", M, pos0, e.rel, e.bad, (int)gat, (int)com, (int)shared);
    check(e.rel < GATE && e.bad == 0, "ring9 prompt parity M=" + std::to_string(M));
    check(gat && com && shared, "ring9 gather/commit bitwise M=" + std::to_string(M));
    decode_after(d, r, P, C, ws, slot, pos0 + M - 1, "ring9");
}

void prompt_full(Dev &d, Rng &r, const Params &P, Caches &C, const Workspace &ws, int pos0, int M) {
    const int slot = 3;
    const PromptIn in = prompt_inputs(r, M);
    float *Q16 = d.up(in.Q), *Q8a = d.up(in.Q), *Kr = d.up(in.Kr), *Vr = d.up(in.Vr), *R = d.up(in.R), *sti = d.up(in.st);
    float *dK = d.up(in.dyn), *dV = d.up(in.dyn), *tau = d.up(in.tau), *sink = d.up(in.sink), *gate = d.up(in.gate);
    float *sto16 = d.alloc<float>(ST_SLOT), *sto8 = d.alloc<float>(ST_SLOT);
    float *Rc16 = d.alloc<float>((size_t)M * NH * NR), *Rc8 = d.alloc<float>((size_t)M * NH * NR);
    float *Kx16 = d.alloc<float>((size_t)M * KD), *Vx16 = d.alloc<float>((size_t)M * KD);
    float *Kx8 = d.alloc<float>((size_t)M * KD), *Vx8 = d.alloc<float>((size_t)M * KD);
    const size_t no = (size_t)M * NH * HD;
    float *o16 = d.alloc<float>(no), *o8 = d.alloc<float>(no), *o8b = d.alloc<float>(no), *o8t = d.alloc<float>(no);
    sr::PrepArgs a = prep_args(P, M, pos0, true);
    a.Kr = Kr; a.Vr = Vr; a.st_in = sti; a.R = R; a.dynK = dK; a.dynV = dV; a.tau = tau;
    sr::PrepArgs a16 = a;
    a16.Q = Q16; a16.Rc = Rc16; a16.st_out = sto16; a16.Kx = Kx16; a16.Vx = Vx16;
    a16.Kc = C.K16 + slot * C.slot_halves; a16.Vc = C.V16 + slot * C.slot_halves; a16.vld = C.vld;
    q8::PrepFullQ8Args a8{a, C.kv, slot};
    a8.p.Q = Q8a; a8.p.Rc = Rc8; a8.p.st_out = sto8; a8.p.Kx = Kx8; a8.p.Vx = Vx8;
    sr::launch_prep(d.q, a16);
    q8::launch_prep_full_q8(d.q, a8);
    sr::AttnArgs h{};
    h.ntok = M; h.pos0 = pos0; h.nh = NH; h.nkvh = NKVH; h.win = 0; h.ext = EXT; h.scale = P.scale; h.rel_bias = P.rel_bias;
    h.nr = NR; h.sink = sink; h.gate = gate;
    sr::AttnArgs h16 = h;
    h16.Q = Q16; h16.Rc = Rc16; h16.K = C.K16 + slot * C.slot_halves; h16.Vt = C.V16 + slot * C.slot_halves; h16.vld = C.vld;
    h16.out = o16;
    sr::launch_attn_full<G>(d.q, h16, ws);
    q8::AttnQ8Args h8{h, C.kv, slot};
    h8.h.Q = Q8a; h8.h.Rc = Rc8; h8.h.out = o8;
    q8::launch_attn_full_q8<G>(d.q, h8, ws);
    h8.h.out = o8b;
    q8::launch_attn_full_q8<G>(d.q, h8, ws);
    h8.h.out = o8t;  // the tile for every step size (coverage of FlashTileQ8K below 128 tokens)
    q8::launch_attn_full_q8<G>(d.q, h8, ws, 1);
    d.q.wait_and_throw();
    const auto r16 = d.get(o16, no), r8 = d.get(o8, no), r8b = d.get(o8b, no), r8t = d.get(o8t, no);
    const Err e = compare(r16, r8), et = compare(r16, r8t);
    const bool det = std::memcmp(r8.data(), r8b.data(), no * 4) == 0;
    // prep: K / V dumps bitwise equal to FP16 prep's, Q8 entries bitwise = the host rule on them
    const auto kx16 = d.get(Kx16, (size_t)M * KD), kx8 = d.get(Kx8, (size_t)M * KD);
    const auto vx16 = d.get(Vx16, (size_t)M * KD), vx8 = d.get(Vx8, (size_t)M * KD);
    bool shared = kx16 == kx8 && vx16 == vx8 && d.get(Q16, in.Q.size()) == d.get(Q8a, in.Q.size()) &&
                  d.get(Rc16, (size_t)M * NH * NR) == d.get(Rc8, (size_t)M * NH * NR) && d.get(sto16, ST_SLOT) == d.get(sto8, ST_SLOT);
    bool qex = true;
    {
        const auto sq = get_slot(d, C.kv, slot);
        int8_t qk[HD], qv[HD];
        for (int t = 0; t < M && qex; ++t) {
            const int cp = pos0 + t;
            for (int hh = 0; hh < NKVH; ++hh) {
                float sk, sv;
                hq_row(&kx8[(size_t)t * KD + hh * HD], 1, qk, 1, &sk);
                hq_row(&vx8[(size_t)t * KD + hh * HD], 1, qv, 1, &sv);
                bool ok = std::memcmp(qk, &sq.K[(size_t)cp * KD + hh * HD], HD) == 0 &&
                          std::memcmp(&sk, &sq.Ks[(size_t)cp * NKVH + hh], 4) == 0 &&
                          std::memcmp(&sv, &sq.Vs[(size_t)hh * C.vld + cp], 4) == 0;
                for (int c2 = 0; c2 < HD; ++c2) ok = ok && qv[c2] == sq.V[(size_t)(hh * HD + c2) * C.vld + cp];
                if (!ok) { qex = false; break; }
            }
        }
    }
    std::printf("full   M=%3d pos0=%4d  prompt relL2(Q8 vs FP16)=%.3e nonfinite=%zu  tile-forced relL2=%.3e  det=%d "
                "prep-quant-bitwise=%d shared-prep=%d\n", M, pos0, e.rel, e.bad, et.rel, (int)det, (int)qex, (int)shared);
    check(e.rel < GATE && e.bad == 0 && et.rel < GATE && et.bad == 0, "full prompt parity M=" + std::to_string(M));
    check(det && qex && shared, "full prompt determinism / quantizer / shared prep M=" + std::to_string(M));
    decode_after(d, r, P, C, ws, slot, pos0 + M - 1, "full ");
}

// ---- pack / unpack round trips --------------------------------------------------------------------------------------
void pack_roundtrip(Dev &d, Caches &C, int src, int dst, int p0, int n, uint8_t *kbuf, uint8_t *vbuf) {
    const q8::PackLayout L = q8::pack_layout(n, NKVH);
    check(L.side_bytes <= (size_t)4 << 20, "pack scratch fits a 4 MiB stage buffer");
    const q8::PackQ8 pk = q8::pack_view(kbuf, vbuf, n, NKVH);
    d.q.memset(C.kv.K_q8 + dst * C.kv.slot_elems, 0, C.kv.slot_elems);
    d.q.memset(C.kv.Vt_q8 + dst * C.kv.slot_elems, 0, C.kv.slot_elems);
    d.q.memset(C.kv.K_sc + dst * C.kv.slot_scales, 0, C.kv.slot_scales * 4);
    d.q.memset(C.kv.V_sc + dst * C.kv.slot_scales, 0, C.kv.slot_scales * 4);
    q8::launch_pack_kv_q8(d.q, C.kv, src, NKVH, pk, p0, n);
    q8::launch_unpack_kv_q8(d.q, pk, C.kv, dst, NKVH, p0, n);
    d.q.wait_and_throw();
    const auto a = get_slot(d, C.kv, src), b = get_slot(d, C.kv, dst);
    const auto pK = d.get(pk.K_q8, (size_t)n * KD), pV = d.get(pk.Vt_q8, (size_t)n * KD);
    const auto pKs = d.get(pk.K_sc, (size_t)n * NKVH), pVs = d.get(pk.V_sc, (size_t)n * NKVH);
    // expected scratch and destination, from the source slot on the host
    std::vector<int8_t> eK((size_t)n * KD), eV((size_t)n * KD), xK(a.K.size(), 0), xV(a.V.size(), 0);
    std::vector<float> eKs((size_t)n * NKVH), eVs((size_t)n * NKVH), xKs(a.Ks.size(), 0.0f), xVs(a.Vs.size(), 0.0f);
    const int vld = C.vld;
    for (int i = 0; i < n; ++i) {
        const int cp = cpos(C.kv, p0 + i);
        std::memcpy(&eK[(size_t)i * KD], &a.K[(size_t)cp * KD], KD);
        std::memcpy(&xK[(size_t)cp * KD], &a.K[(size_t)cp * KD], KD);
        for (int h = 0; h < NKVH; ++h) {
            eKs[(size_t)i * NKVH + h] = xKs[(size_t)cp * NKVH + h] = a.Ks[(size_t)cp * NKVH + h];
            eVs[(size_t)i * NKVH + h] = xVs[(size_t)h * vld + cp] = a.Vs[(size_t)h * vld + cp];
        }
        for (int c2 = 0; c2 < KD; ++c2) eV[(size_t)i * KD + c2] = xV[(size_t)c2 * vld + cp] = a.V[(size_t)c2 * vld + cp];
    }
    const bool packed = std::memcmp(pK.data(), eK.data(), eK.size()) == 0 && std::memcmp(pV.data(), eV.data(), eV.size()) == 0 &&
                        std::memcmp(pKs.data(), eKs.data(), eKs.size() * 4) == 0 &&
                        std::memcmp(pVs.data(), eVs.data(), eVs.size() * 4) == 0;
    const bool round = std::memcmp(b.K.data(), xK.data(), xK.size()) == 0 && std::memcmp(b.V.data(), xV.data(), xV.size()) == 0 &&
                       std::memcmp(b.Ks.data(), xKs.data(), xKs.size() * 4) == 0 &&
                       std::memcmp(b.Vs.data(), xVs.data(), xVs.size() * 4) == 0;
    std::printf("pack   %-6s [%5d, %5d) n=%4d scratch %.2f MiB/side  packed-memcmp=%d roundtrip-memcmp(whole slot)=%d\n",
                C.ring9 ? "ring9" : "linear", p0, p0 + n, n, L.side_bytes / 1048576.0, (int)packed, (int)round);
    check(packed && round, "pack/unpack bitwise");
}

// ---- cold ABBA timing -----------------------------------------------------------------------------------------------
struct Bench {
    Dev &d;
    uint32_t *flush;
    size_t nflush;
    double one(const std::function<void()> &f) {
        uint32_t *fl = flush;
        d.q.parallel_for(sycl::range<1>(nflush), [=](sycl::id<1> i) { fl[i] = fl[i] * 1664525u + 1013904223u; });
        auto e0 = d.q.single_task([] {});
        f();
        auto e1 = d.q.single_task([] {});
        e1.wait();
        const auto t0 = e0.get_profiling_info<sycl::info::event_profiling::command_end>();
        const auto t1 = e1.get_profiling_info<sycl::info::event_profiling::command_start>();
        return (double)(t1 - t0) * 1e-6;
    }
    static double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
    }
    void abba(const char *label, const std::function<void()> &A, const std::function<void()> &B, int blocks = 10) {
        A(); B(); d.q.wait();  // first-launch JIT/caching out of the measurement
        std::vector<double> ta, tb;
        for (int i = 0; i < blocks; ++i) {
            ta.push_back(one(A)); tb.push_back(one(B)); tb.push_back(one(B)); ta.push_back(one(A));
        }
        const double ma = median(ta), mb = median(tb);
        std::printf("BENCH %-58s FP16 %8.4f ms  Q8 %8.4f ms  speedup %.3fx  (min %.4f / %.4f, n=%zu)\n", label, ma, mb, ma / mb,
                    *std::min_element(ta.begin(), ta.end()), *std::min_element(tb.begin(), tb.end()), ta.size());
    }
};

} // namespace

int main(int argc, char **argv) {
    const bool bench = !(argc > 1 && std::string(argv[1]) == "--no-bench");
    Dev d{sycl::queue{sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{},
                                                                 sycl::property::queue::enable_profiling{}}}, {}};
    std::printf("device: %s  in_order=%d\n", d.q.get_device().get_info<sycl::info::device::name>().c_str(), (int)d.q.is_in_order());
    if (!d.q.is_in_order()) return 2;
    Rng r(2025);
    Params P;
    P.q_clip = d.up(uni(r, (size_t)NH * HD, 0.5f, 1.5f));
    P.k_conv = d.up(uni(r, (size_t)KD * KT, -0.5f, 0.5f));
    P.v_conv = d.up(uni(r, (size_t)KD * KT, -0.5f, 0.5f));
    P.rel_clip = d.up(uni(r, (size_t)NH * NR, 0.5f, 1.5f));
    P.rel_bias_h = rnd(r, (size_t)EXT * NR, 0.3f);
    P.rel_bias = d.up(P.rel_bias_h);
    {
        std::vector<float> tau(VLD_FULL);
        for (int p = 0; p < VLD_FULL; ++p) tau[p] = 1.0f + 0.1f * std::log1p(p / 1024.0f);
        P.tau = d.up(tau);
    }
    const auto kchan = uni(r, KD, 0.25f, 0.65f);  // K rows of norm ~ 5, as the prep's clipped rows (qk_clip 8)
    std::vector<float> kchan_full(kchan);
    auto t0 = std::chrono::steady_clock::now();
    Caches C9 = make_caches(d, true, sr::RING9, r, kchan);
    Caches CL = make_caches(d, false, VLD_FULL, r, kchan_full);
    std::printf("caches filled in %.1f s (ring9 %d slots, linear vld %d)\n",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), NSLOT, VLD_FULL);
    Workspace ws = sr::alloc_workspace(d.q, (size_t)MAXB * NH * 80, (size_t)MAXB * NH, WIN, MAXM, NKVH, G);

    // wide decode: ring9 windowed (mixed positions, B = 1 per position) and full linear
    const std::vector<int> wpos{1, 512, 1024, 1152, 1600, 2048, 8192}, fpos{1, 512, 2048, 8192};
    for (int p : wpos) wide_decode(d, r, P, C9, ws, 1, {p}, "ring9");
    for (int B : {8, 16, 32}) wide_decode(d, r, P, C9, ws, B, wpos, "ring9");
    for (int p : fpos) wide_decode(d, r, P, CL, ws, 1, {p}, "full");
    for (int B : {8, 16, 32}) wide_decode(d, r, P, CL, ws, B, fpos, "full");
    // prompt chunks
    for (int pos0 : {0, 1600})
        for (int M : {1, 2, 4, 16, 256, 512}) prompt_ring9(d, r, P, C9, ws, pos0, M);
    for (int pos0 : {0, 2048})
        for (int M : {1, 2, 4, 16, 256, 512}) prompt_full(d, r, P, CL, ws, pos0, M);
    // snapshot pack / unpack (scratch carved from two 4 MiB buffers, as HostPrefixCache's FP16 stage_key / stage_value)
    uint8_t *kbuf = d.alloc<uint8_t>((size_t)4 << 20), *vbuf = d.alloc<uint8_t>((size_t)4 << 20);
    for (int pos : {1600, 2048, 4096}) {
        pack_roundtrip(d, C9, 10, 11, pos - sr::RING9 + 1, sr::RING9, kbuf, vbuf);
        pack_roundtrip(d, C9, 10, 11, pos - 700, 613, kbuf, vbuf);
    }
    pack_roundtrip(d, CL, 12, 13, 0, 2048, kbuf, vbuf);
    pack_roundtrip(d, CL, 12, 13, 2048, 1, kbuf, vbuf);
    pack_roundtrip(d, CL, 12, 13, 1, 2048, kbuf, vbuf);
    std::printf("PARITY %s (%d failures)\n", g_fail ? "FAIL" : "PASS", g_fail);

    if (bench) {
        const size_t nflush = ((size_t)64 << 20) / 4;
        Bench b{d, d.alloc<uint32_t>(nflush), nflush};
        d.q.memset(b.flush, 0, nflush * 4).wait();
        float *Q = d.up(rnd(r, (size_t)MAXM * NH * HD, 0.6f)), *Rc = d.up(rnd(r, (size_t)MAXM * NH * NR, 0.3f));
        float *sink = d.up(rnd(r, (size_t)MAXM * NH, 1.0f)), *gate = d.up(rnd(r, (size_t)MAXM * NH * HD, 1.0f));
        float *out = d.alloc<float>((size_t)MAXM * NH * HD);
        for (bool ring : {true, false}) {
            Caches &C = ring ? C9 : CL;
            for (int pos : ring ? std::vector<int>{2048} : std::vector<int>{2048, 8192})
                for (int B : {16, 32}) {
                    std::vector<sr::WideRow> rows(B);
                    for (int i = 0; i < B; ++i) rows[i] = sr::WideRow{i, pos, 0, 0};
                    auto *drows = d.up(rows);
                    sr::WideAttnArgs a{};
                    a.nrows = B; a.nh = NH; a.nkvh = NKVH; a.win = ring ? WIN : 0; a.ext = EXT; a.scale = P.scale; a.Q = Q;
                    a.Rc = Rc; a.rel_bias = P.rel_bias; a.nr = NR; a.sink = sink; a.gate = gate; a.out = out; a.rows = drows;
                    sr::WideAttnArgs a16 = a;
                    a16.kv = C.f16();
                    const q8::WideAttnQ8Args a8{a, C.kv};
                    char label[128];
                    if (ring) {
                        std::snprintf(label, sizeof(label), "wide window WideWin(Q8)K B=%d pos=%d (1024 keys)", B, pos);
                        b.abba(label, [&] { sr::launch_wide_attn_window<G>(d.q, a16, pos); },
                               [&] { q8::launch_wide_attn_window_q8<G>(d.q, a8, pos); });
                    } else {
                        std::snprintf(label, sizeof(label), "wide full WideFlashPart(Q8)K+Fold B=%d pos=%d", B, pos);
                        b.abba(label, [&] { sr::launch_wide_attn_full<G>(d.q, a16, ws, pos); },
                               [&] { q8::launch_wide_attn_full_q8<G>(d.q, a8, ws, pos); });
                    }
                }
        }
        for (int pos0 : {0, 2048, 8192}) {
            const int M = 512, slot = 3;
            sr::AttnArgs h{};
            h.ntok = M; h.pos0 = pos0; h.nh = NH; h.nkvh = NKVH; h.win = 0; h.ext = EXT; h.scale = P.scale; h.Q = Q; h.Rc = Rc;
            h.rel_bias = P.rel_bias; h.nr = NR; h.sink = sink; h.gate = gate; h.out = out;
            sr::AttnArgs h16 = h;
            h16.K = CL.K16 + slot * CL.slot_halves; h16.Vt = CL.V16 + slot * CL.slot_halves; h16.vld = CL.vld;
            const q8::AttnQ8Args h8{h, CL.kv, slot};
            char label[128];
            std::snprintf(label, sizeof(label), "prompt full launch_attn_full(_q8) M=512 pos0=%d", pos0);
            b.abba(label, [&] { sr::launch_attn_full<G>(d.q, h16, ws); }, [&] { q8::launch_attn_full_q8<G>(d.q, h8, ws); });
        }
        {   // the ring9 prompt chunk's cache traffic: window gather (1023) + commit (512), FP16 copies vs Q8 gather / commit
            const int slot = 7, pos0 = 4096, M = 512, lo = pos0 - WIN + 1;
            sycl::half *sK = d.alloc<sycl::half>((size_t)STAGE * KD), *sV = d.alloc<sycl::half>((size_t)STAGE * KD);
            const CacheView st{sK, sV, STAGE, CacheMap::mask};
            const CacheView ring16{C9.K16 + slot * C9.slot_halves, C9.V16 + slot * C9.slot_halves, sr::RING9, CacheMap::ring9};
            b.abba("ring9 chunk cache traffic: gather 1023 + commit 512",
                   [&] { sr::launch_cache_copy(d.q, ring16, st, lo, pos0, KD); sr::launch_cache_copy(d.q, st, ring16, pos0, pos0 + M, KD); },
                   [&] { q8::launch_cache_gather_q8_to_f16(d.q, C9.kv, slot, NKVH, st, lo, pos0);
                         q8::launch_cache_commit_f16_to_q8(d.q, st, C9.kv, slot, NKVH, pos0, pos0 + M); });
        }
    }
    sr::free_workspace(ws);
    std::printf("RESULT %s\n", g_fail ? "FAIL" : "PASS");
    return g_fail ? 1 : 0;
}
