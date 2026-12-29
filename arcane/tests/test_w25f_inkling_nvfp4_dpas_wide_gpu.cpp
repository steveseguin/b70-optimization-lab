// Wave-25F Track B: Card-5 standalone gate for b70::nvfp4_dpas_wide (1-plane FP16 XMX DPAS NVFP4 MoE, M = 2..512).
//
// Random NVFP4 experts (E = 2304, FF = 1152, 128 experts, Gaussian-shaped e2m1 codes, UE4M3 scales covering every
// compact width 0/4/5/6/8) are packed with nvfp4::pack_tiles_compact_host, exactly as the Inkling wide graph does.
//   --parity : rel-L2 / max-abs / NaN vs the lossless paths (inkling_ops::experts COMPACT for M <= 8,
//              inkling_ops::compact_prefill for M >= 9), FP64 CPU anchor rows, bit-exact repeat (memcmp), and
//              bit-identity between RC = 8 and RC = 16 grouping at the same K split (DPAS rows are independent).
//   --bench  : cold ABBA (64 MiB L2 flush before every timed call; device time between two marker kernels) of
//              lossless without raw scales, lossless with raw scales, nvfp4_dpas_m8 (M <= 8) and every wide variant.
// Build (G31 = Arc Pro B70; a G21 image has no kernels for this device):
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -O2 -std=c++20 -fp-model=precise -ffp-contract=off
//        -Wno-overriding-option -I arcane/include{,/runtime,/loaders,/kernels/{moe,quant,dpas,attention,ssm,norm_hc,sampling}}
//        arcane/tests/test_w25f_inkling_nvfp4_dpas_wide_gpu.cpp -o /tmp/test_w25f_nvfp4_wide
// Run: ZE_AFFINITY_MASK=5 ZES_ENABLE_SYSMAN=1 timeout 180 /tmp/test_w25f_nvfp4_wide [--parity] [--bench]
#include "../src/models/xe2_inkling_ops.hpp"
#include "xe2_nvfp4_moe_dpas_m8.hpp"
#include "xe2_nvfp4_moe_dpas_wide.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

namespace {

using namespace b70;
namespace wide = b70::nvfp4_dpas_wide;

constexpr int E = 2304, FF = 1152, NE = 128, TOPK = 8, MAXM = 512;
constexpr size_t GU_ROW_BYTES = size_t(E / 64) * 36, DN_ROW_BYTES = size_t(FF / 64) * 36;
constexpr size_t GU_RAW = size_t(2 * FF) * GU_ROW_BYTES, DN_RAW = size_t(E) * DN_ROW_BYTES;  // bytes per expert
const std::array<int, 12> kMs{2, 4, 8, 9, 12, 16, 24, 32, 64, 128, 256, 512};

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 0x1234567ull) {}
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    int uniform(int n) { return int(next() % uint64_t(n)); }
    double unit() { return double(next() >> 11) * (1.0 / 9007199254740992.0); }
    double normal() {
        const double u1 = std::max(unit(), 1e-300), u2 = unit();
        return std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2);
    }
};

constexpr float kE2M1[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
double ue4m3(uint8_t s) {
    if ((s & 0x7F) == 0x7F) return 0.0;
    const int e = (s >> 3) & 0xF, m = s & 7;
    return e ? std::ldexp(1.0 + m / 8.0, e - 7) : std::ldexp(m / 8.0, -6);
}

// 4096-entry nibble table: |N(0, 1.8)| rounded to the nearest e2m1 magnitude, random sign.
std::array<uint8_t, 4096> make_code_lut() {
    std::array<uint8_t, 4096> lut{};
    Rng r(77);
    for (auto& v : lut) {
        const double z = r.normal() * 1.8, a = std::fabs(z);
        int best = 0;
        for (int i = 1; i < 8; ++i) if (std::fabs(kE2M1[i] - a) < std::fabs(kE2M1[best] - a)) best = i;
        v = uint8_t(best | (z < 0 ? 8 : 0));
    }
    return lut;
}

// GGUF NVFP4 rows: per 64 inputs, 4 UE4M3 scale bytes then 32 code bytes (byte j of sub-block i: low nibble input j,
// high nibble input j + 8). Scales vary by (16-row block, 256-input segment) so every compact width occurs.
void gen_matrix(uint64_t seed, int rows, int K, uint8_t* raw, const std::array<uint8_t, 4096>& lut) {
    Rng r(seed);
    const int nb = K / 64, nseg = (K / 16 + 15) / 16;
    for (int b = 0; b < rows / 16; ++b)
        for (int g = 0; g < nseg; ++g) {
            const double p = r.unit();
            int base, spread;
            if (p < 0.02) { base = 0; spread = 12; }                     // subnormal scales
            else if (p < 0.12) { base = 0x30 + r.uniform(8); spread = 0; }  // width 0
            else if (p < 0.57) { base = 0x28 + r.uniform(16); spread = 12; }
            else if (p < 0.87) { base = 0x28 + r.uniform(16); spread = 28; }
            else if (p < 0.96) { base = 0x20 + r.uniform(8); spread = 60; }
            else { base = 0x10 + r.uniform(8); spread = 100; }
            for (int n = 0; n < 16; ++n) {
                uint8_t* row = raw + size_t(b * 16 + n) * nb * 36;
                for (int k = g * 16; k < std::min(K / 16, g * 16 + 16); ++k)
                    row[size_t(k / 4) * 36 + (k & 3)] = uint8_t(base + (spread ? r.uniform(spread + 1) : 0));
            }
        }
    for (int rr = 0; rr < rows; ++rr) {
        uint8_t* row = raw + size_t(rr) * nb * 36;
        for (int j = 0; j < nb; ++j) {
            uint8_t* q = row + size_t(j) * 36 + 4;
            for (int i = 0; i < 32; i += 2) {
                const uint64_t v = r.next();
                q[i] = uint8_t(lut[v & 4095] | (lut[(v >> 12) & 4095] << 4));
                q[i + 1] = uint8_t(lut[(v >> 24) & 4095] | (lut[(v >> 36) & 4095] << 4));
            }
        }
    }
}

double dequant(const uint8_t* row, int k) {
    const uint8_t* blk = row + size_t(k / 64) * 36;
    const int i = (k % 64) / 16, j = k % 16;
    const uint8_t byte = blk[4 + 8 * i + (j & 7)];
    const int code = j < 8 ? (byte & 15) : (byte >> 4);
    const double v = kE2M1[code & 7] * ue4m3(blk[i]);
    return (code & 8) ? -v : v;
}

// Raw-scale tile of one matrix: [(row / 16) * blocks + j] * 16 + row % 16 = the block's four scale bytes.
void pack_raw_scales(const uint8_t* raw, int rows, int K, uint32_t* tile) {
    const int nb = K / 64;
    for (int r = 0; r < rows; ++r)
        for (int j = 0; j < nb; ++j)
            std::memcpy(&tile[(size_t(r / 16) * nb + j) * 16 + r % 16], raw + (size_t(r) * nb + j) * 36, 4);
}

struct Device {
    sycl::queue q;
    std::vector<void*> owned;
    explicit Device(const sycl::device& d)
        : q(d, sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}) {
        if (!q.is_in_order()) throw std::runtime_error("in-order queue required");
    }
    ~Device() {
        q.wait();
        for (auto* p : owned) sycl::free(p, q);
    }
    template <class T> T* alloc(size_t n) {
        auto* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::runtime_error("device allocation failed");
        owned.push_back(p);
        return p;
    }
    template <class T> void put(T* d, const std::vector<T>& h) { q.memcpy(d, h.data(), h.size() * sizeof(T)).wait(); }
    template <class T> std::vector<T> get(const T* d, size_t n) {
        std::vector<T> h(n);
        q.memcpy(h.data(), d, n * sizeof(T)).wait();
        return h;
    }
};

struct Model {
    std::vector<uint8_t> gu_raw, dn_raw;  // [NE][...] GGUF bytes (CPU anchor)
    uint32_t *gu = nullptr, *dn = nullptr, *gu_rs = nullptr, *dn_rs = nullptr;
    float *gs = nullptr, *ds = nullptr;
    std::vector<float> h_gs, h_ds;
};

Model build_model(Device& dev) {
    Model m;
    const auto lut = make_code_lut();
    m.gu_raw.resize(GU_RAW * NE);
    m.dn_raw.resize(DN_RAW * NE);
    const auto t0 = std::chrono::steady_clock::now();
    {
        std::vector<std::thread> th;
        const int nth = std::max(1u, std::min(8u, std::thread::hardware_concurrency()));
        for (int t = 0; t < nth; ++t)
            th.emplace_back([&, t] {
                for (int e = t; e < NE; e += nth) {
                    gen_matrix(1000 + e, 2 * FF, E, m.gu_raw.data() + GU_RAW * e, lut);
                    gen_matrix(5000 + e, E, FF, m.dn_raw.data() + DN_RAW * e, lut);
                }
            });
        for (auto& t : th) t.join();
    }
    const size_t gw = wide::gu_stride, dw = wide::dn_stride;
    if (gw != nvfp4::tile_words(2 * FF, E) || dw != nvfp4::tile_words(E, FF)) throw std::logic_error("stride mismatch");
    m.gu = dev.alloc<uint32_t>(gw * NE);
    m.dn = dev.alloc<uint32_t>(dw * NE);
    const size_t gr = size_t(2 * FF) * (E / 64), dr = size_t(E) * (FF / 64);
    m.gu_rs = dev.alloc<uint32_t>(gr * NE);
    m.dn_rs = dev.alloc<uint32_t>(dr * NE);
    nvfp4::CompactStats st_gu{}, st_dn{};
    {
        // Pack in parallel per expert (pageable std::vector staging), upload with a blocking memcpy each.
        constexpr int nth = 8;
        std::vector<std::vector<uint32_t>> pg(nth, std::vector<uint32_t>(gw)), pd(nth, std::vector<uint32_t>(dw));
        std::vector<std::vector<uint32_t>> rg(nth, std::vector<uint32_t>(gr)), rd(nth, std::vector<uint32_t>(dr));
        std::vector<nvfp4::CompactStats> sg(nth), sd(nth);
        for (int e0 = 0; e0 < NE; e0 += nth) {
            std::vector<std::thread> th;
            for (int t = 0; t < nth; ++t)
                th.emplace_back([&, t] {
                    const int e = e0 + t;
                    nvfp4::CompactStats a{}, b{};
                    nvfp4::pack_tiles_compact_host(m.gu_raw.data() + GU_RAW * e, 2 * FF, E, pg[t].data(), &a);
                    nvfp4::pack_tiles_compact_host(m.dn_raw.data() + DN_RAW * e, E, FF, pd[t].data(), &b);
                    pack_raw_scales(m.gu_raw.data() + GU_RAW * e, 2 * FF, E, rg[t].data());
                    pack_raw_scales(m.dn_raw.data() + DN_RAW * e, E, FF, rd[t].data());
                    for (int i = 0; i < 5; ++i) { sg[t].groups[i] += a.groups[i]; sd[t].groups[i] += b.groups[i]; }
                });
            for (auto& t : th) t.join();
            for (int t = 0; t < nth; ++t) {
                const int e = e0 + t;
                dev.q.memcpy(m.gu + gw * e, pg[t].data(), gw * 4).wait();
                dev.q.memcpy(m.dn + dw * e, pd[t].data(), dw * 4).wait();
                dev.q.memcpy(m.gu_rs + gr * e, rg[t].data(), gr * 4).wait();
                dev.q.memcpy(m.dn_rs + dr * e, rd[t].data(), dr * 4).wait();
            }
        }
        for (int t = 0; t < nth; ++t)
            for (int i = 0; i < 5; ++i) { st_gu.groups[i] += sg[t].groups[i]; st_dn.groups[i] += sd[t].groups[i]; }
    }
    Rng r(4242);
    m.h_gs.resize(NE); m.h_ds.resize(NE);
    for (int e = 0; e < NE; ++e) { m.h_gs[e] = float(0.012 + 0.012 * r.unit()); m.h_ds[e] = float(0.006 + 0.006 * r.unit()); }
    m.gs = dev.alloc<float>(NE); m.ds = dev.alloc<float>(NE);
    dev.put(m.gs, m.h_gs); dev.put(m.ds, m.h_ds);
    const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("model: 128 experts packed in %.1f s; compact segment widths 0/4/5/6/8: gu %llu/%llu/%llu/%llu/%llu dn %llu/%llu/%llu/%llu/%llu\n",
                secs, (unsigned long long)st_gu.groups[0], (unsigned long long)st_gu.groups[1], (unsigned long long)st_gu.groups[2],
                (unsigned long long)st_gu.groups[3], (unsigned long long)st_gu.groups[4], (unsigned long long)st_dn.groups[0],
                (unsigned long long)st_dn.groups[1], (unsigned long long)st_dn.groups[2], (unsigned long long)st_dn.groups[3],
                (unsigned long long)st_dn.groups[4]);
    std::printf("device weights: gu %.1f MiB dn %.1f MiB (compact == NVT stride), raw scales %.1f MiB (lossless WITH raw only)\n",
                gw * NE * 4 / 1048576.0, dw * NE * 4 / 1048576.0, (gr + dr) * NE * 4 / 1048576.0);
    return m;
}

enum class Route { Uniform, Zipf, Edge, Hot };
const char* route_name(Route r) {
    return r == Route::Uniform ? "uniform" : r == Route::Zipf ? "zipf" : r == Route::Edge ? "edge" : "hot";
}

std::vector<int32_t> make_routes(Route kind, int M, Rng& r) {
    std::vector<int32_t> ids(size_t(M) * TOPK, -1);
    auto distinct_fill = [&](int t, auto draw) {
        for (int k = 0; k < TOPK; ++k) {
            if (ids[size_t(t) * TOPK + k] >= 0) continue;
            for (;;) {
                const int e = draw();
                bool dup = false;
                for (int j = 0; j < TOPK; ++j) dup |= ids[size_t(t) * TOPK + j] == e;
                if (!dup) { ids[size_t(t) * TOPK + k] = e; break; }
            }
        }
    };
    if (kind == Route::Uniform) {
        for (int t = 0; t < M; ++t) distinct_fill(t, [&] { return r.uniform(NE); });
    } else if (kind == Route::Zipf) {
        std::vector<int> perm(NE);
        std::iota(perm.begin(), perm.end(), 0);
        for (int i = NE - 1; i > 0; --i) std::swap(perm[i], perm[r.uniform(i + 1)]);
        std::vector<double> cdf(NE);
        double acc = 0;
        for (int i = 0; i < NE; ++i) cdf[i] = (acc += 1.0 / std::pow(i + 1.0, 1.1));
        auto draw = [&] {
            const double u = r.unit() * acc;
            return perm[int(std::lower_bound(cdf.begin(), cdf.end(), u) - cdf.begin())];
        };
        for (int t = 0; t < M; ++t) distinct_fill(t, draw);
    } else if (kind == Route::Hot) {
        for (int t = 0; t < M; ++t)
            for (int k = 0; k < TOPK; ++k) ids[size_t(t) * TOPK + k] = (t + k) % 8;
    } else {
        // Experts 0..6 receive exactly min(M, {all, 16, 9, 8, 4, 2, 1}) tokens; expert 7 receives 17 when M allows
        // (> 16 rows: two RC 8 groups plus one, one RC 16 group plus one). Everything else uniform over 8..127.
        const int want[8] = {M, 16, 9, 8, 4, 2, 1, 17};
        for (int e = 0; e < 8; ++e) {
            const int c = std::min(M, want[e]);
            int placed = 0;
            for (int tries = 0; placed < c && tries < 100000; ++tries) {
                const int t = (e == 0) ? placed : r.uniform(M);
                int* row = &ids[size_t(t) * TOPK];
                bool has = false, free_slot = false;
                for (int k = 0; k < TOPK; ++k) { has |= row[k] == e; free_slot |= row[k] < 0; }
                if (has || !free_slot) continue;
                int k = r.uniform(TOPK);
                while (row[k] >= 0) k = (k + 1) % TOPK;
                row[k] = e;
                ++placed;
            }
        }
        for (int t = 0; t < M; ++t) distinct_fill(t, [&] { return 8 + r.uniform(NE - 8); });
    }
    return ids;
}

struct Inputs {
    std::vector<float> x, wts;
    std::vector<int32_t> ids;
};
Inputs make_inputs(Route kind, int M, uint64_t seed) {
    Rng r(seed);
    Inputs in;
    in.x.resize(size_t(M) * E);
    for (size_t i = 0; i < in.x.size(); ++i) {
        float v = float(r.normal());
        if ((i % E) % 97 == 5) v *= 12.0f;  // outlier channels
        in.x[i] = v;
    }
    in.ids = make_routes(kind, M, r);
    in.wts.resize(size_t(M) * TOPK);
    for (int t = 0; t < M; ++t) {
        double z[TOPK], s = 0;
        for (int k = 0; k < TOPK; ++k) s += (z[k] = std::exp(r.normal()));
        for (int k = 0; k < TOPK; ++k) in.wts[size_t(t) * TOPK + k] = float(z[k] / s);
    }
    return in;
}

// FP64 reference of one token (lossless math: FP32 inputs, exact NVFP4 dequant, same SITU).
std::vector<double> cpu_token(const Model& m, const Inputs& in, int t) {
    std::vector<double> out(E, 0.0), act(FF);
    const float* x = &in.x[size_t(t) * E];
    for (int k = 0; k < TOPK; ++k) {
        const int e = in.ids[size_t(t) * TOPK + k];
        if (e < 0 || e >= NE) continue;
        const uint8_t* gu = m.gu_raw.data() + GU_RAW * e;
        const uint8_t* dn = m.dn_raw.data() + DN_RAW * e;
        for (int f = 0; f < FF; ++f) {
            double g = 0, u = 0;
            const uint8_t* rg = gu + size_t(f) * GU_ROW_BYTES;
            const uint8_t* ru = gu + size_t(FF + f) * GU_ROW_BYTES;
            for (int i = 0; i < E; ++i) { g += dequant(rg, i) * x[i]; u += dequant(ru, i) * x[i]; }
            g *= m.h_gs[e]; u *= m.h_gs[e];
            const double a = std::tanh(g / 4.0) * 4.0 / (1.0 + std::exp(-g));
            act[f] = a * (std::tanh(u / 25.0) * 25.0);
        }
        const double w = double(in.wts[size_t(t) * TOPK + k]) * m.h_ds[e];
        for (int o = 0; o < E; ++o) {
            const uint8_t* rd = dn + size_t(o) * DN_ROW_BYTES;
            double s = 0;
            for (int i = 0; i < FF; ++i) s += dequant(rd, i) * act[i];
            out[o] += s * w;
        }
    }
    return out;
}

struct Err {
    double rel = 0, maxabs = 0;
    size_t nonfinite = 0;
};
Err compare(const std::vector<float>& a, const std::vector<float>& ref) {
    Err r;
    double num = 0, den = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) { ++r.nonfinite; continue; }
        const double d = double(a[i]) - ref[i];
        num += d * d; den += double(ref[i]) * ref[i];
        r.maxabs = std::max(r.maxabs, std::fabs(d));
    }
    r.rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    return r;
}

struct WideVariant { const char* name; int grp, gu_wg, dn_wg, minr; };
constexpr WideVariant kVariants[] = {
    {"W8_3x5_r4", 8, 3, 5, 4},
    {"W8_3x5_r2", 8, 3, 5, 2},
    {"W8_1x1_r4", 8, 1, 1, 4},
    {"W16_1x1_r4", 16, 1, 1, 4},
    {"W16_3x5_r4", 16, 3, 5, 4},
};
constexpr int kNV = int(sizeof(kVariants) / sizeof(kVariants[0]));

struct Harness {
    Device& dev;
    Model& model;
    nvfp4::Workspace nv;
    uint16_t* grouped_hidden = nullptr;
    int32_t* offsets = nullptr;
    float *H = nullptr, *x = nullptr, *wts = nullptr, *out = nullptr;
    int32_t* ids = nullptr;
    nvfp4_dpas_m8::Workspace m8{};
    wide::Workspace ws;
    uint8_t* flush = nullptr;
    static constexpr size_t kFlush = size_t(64) << 20;

    Harness(Device& d, Model& m) : dev(d), model(m) {
        auto& q = dev.q;
        nv = nvfp4::alloc_workspace(q, MAXM, TOPK, NE, E, E);
        grouped_hidden = dev.alloc<uint16_t>(size_t(nv.max_tiles) * FF * 3 * nvfp4::TS);
        offsets = dev.alloc<int32_t>(size_t(MAXM * TOPK + 255) / 256 * 128);
        H = dev.alloc<float>(size_t(MAXM) * TOPK * FF);
        x = dev.alloc<float>(size_t(MAXM) * E);
        wts = dev.alloc<float>(size_t(MAXM) * TOPK);
        ids = dev.alloc<int32_t>(size_t(MAXM) * TOPK);
        out = dev.alloc<float>(size_t(MAXM) * E);
        m8.d_n_unique = dev.alloc<int32_t>(1);
        m8.d_u_exp = dev.alloc<int32_t>(64); m8.d_u_cnt = dev.alloc<int32_t>(64);
        m8.d_u_tok = dev.alloc<int32_t>(64 * 8); m8.d_u_slot = dev.alloc<int32_t>(64 * 8);
        m8.d_u_off = dev.alloc<int32_t>(64); m8.d_slot_pos = dev.alloc<int32_t>(64);
        m8.d_px_f16 = dev.alloc<sycl::half>(size_t(E / 16) * 8 * 16);
        m8.d_act_hf = dev.alloc<sycl::half>(size_t(64) * FF);
        ws = wide::alloc_workspace(q, MAXM);
        flush = dev.alloc<uint8_t>(kFlush);
        q.wait();
    }
    ~Harness() {
        wide::free_workspace(dev.q, ws);
        nvfp4::free_workspace(dev.q, nv);
    }

    void upload(const Inputs& in) {
        dev.q.memcpy(x, in.x.data(), in.x.size() * 4).wait();
        dev.q.memcpy(ids, in.ids.data(), in.ids.size() * 4).wait();
        dev.q.memcpy(wts, in.wts.data(), in.wts.size() * 4).wait();
    }
    const uint8_t* gu8() const { return reinterpret_cast<const uint8_t*>(model.gu); }
    const uint8_t* dn8() const { return reinterpret_cast<const uint8_t*>(model.dn); }

    void lossless(int M, bool raw) {
        if (M <= 8)
            inkling_ops::experts(dev.q, nv, gu8(), GGML_NVFP4, dn8(), GGML_NVFP4, model.gs, model.ds, x, ids, wts, H, out,
                                 M, E, FF, 4.0f, 25.0f, nvfp4::WeightFormat::COMPACT, offsets);
        else
            inkling_ops::compact_prefill(dev.q, nv, gu8(), dn8(), model.gs, model.ds, x, ids, wts, grouped_hidden, out, M,
                                         raw ? model.gu_rs : nullptr, raw ? model.dn_rs : nullptr, offsets);
    }
    void run_m8(int M) {
        nvfp4_dpas_m8::launch(dev.q, m8, model.gu, model.dn, model.gs, model.ds, x, ids, wts, nv.y, out, M, NE,
                              [](sycl::event) {}, true);
    }
    void run_wide(int v, int M) {
        auto go = [&]<int G, int GU, int DN, int R>() {
            wide::launch_cfg<G, GU, DN, R>(dev.q, ws, model.gu, model.dn, model.gs, model.ds, x, ids, wts, nv.y, out, M, NE,
                                           [](sycl::event) {});
        };
        switch (v) {
            case 0: go.template operator()<8, 3, 5, 4>(); break;
            case 1: go.template operator()<8, 3, 5, 2>(); break;
            case 2: go.template operator()<8, 1, 1, 4>(); break;
            case 3: go.template operator()<16, 1, 1, 4>(); break;
            case 4: go.template operator()<16, 3, 5, 4>(); break;
            case -1:
                wide::launch(dev.q, ws, model.gu, model.dn, model.gs, model.ds, x, ids, wts, nv.y, out, M, NE, [](sycl::event) {});
                break;
            default: throw std::logic_error("variant");
        }
    }
    std::vector<float> result(int M) { dev.q.wait_and_throw(); return dev.get(out, size_t(M) * E); }
    void poison(int M) { dev.q.memset(out, 0xFF, size_t(M) * E * 4).wait(); }  // NaN: a skipped row cannot pass

    // Device time from the end of one marker kernel to the start of the next, after a 64 MiB L2 flush.
    double timed(const std::function<void()>& call, int salt) {
        auto& q = dev.q;
        q.memset(flush, salt & 0xFF, kFlush);
        sycl::event a = q.single_task([] {});
        call();
        sycl::event b = q.single_task([] {});
        b.wait_and_throw();
        const uint64_t t0 = a.get_profiling_info<sycl::info::event_profiling::command_end>();
        const uint64_t t1 = b.get_profiling_info<sycl::info::event_profiling::command_start>();
        return double(t1 - t0) * 1e-6;  // ms
    }
};

int parity(Harness& h) {
    int failures = 0;
    std::printf("\n== parity (vs lossless; gate rel-L2 < 1e-2, 0 non-finite, repeat memcmp == 0) ==\n");
    std::printf("%-8s %4s | %-10s | %-9s %-9s | ", "route", "M", "ll_raw", "m8 rel", "m8 maxab");
    for (auto& v : kVariants) std::printf("%-11s ", v.name);
    std::printf("| max-abs(def) det rc8==rc16 m8==wide\n");
    double worst_rel = 0, worst_abs = 0;
    size_t total_nonfinite = 0, cases = 0, det_ok = 0, det_total = 0, rc_ok = 0, rc_total = 0, m8_ok = 0, m8_total = 0;
    for (Route kind : {Route::Uniform, Route::Zipf, Route::Edge, Route::Hot}) {
        for (int M : kMs) {
            if (kind == Route::Hot && M < 8) continue;
            const Inputs in = make_inputs(kind, M, 100 + M * 7 + int(kind) * 1000);
            h.upload(in);
            h.poison(M); h.lossless(M, false);
            const auto ref = h.result(M);
            char raw_col[32] = "-";
            if (M >= 9) {
                h.poison(M); h.lossless(M, true);
                const Err e = compare(h.result(M), ref);
                std::snprintf(raw_col, sizeof raw_col, "%.2e", e.rel);
            }
            char m8_rel[32] = "-", m8_abs[32] = "-";
            std::vector<float> m8out;
            if (M <= 8) {
                h.poison(M); h.run_m8(M);
                m8out = h.result(M);
                const Err e = compare(m8out, ref);
                std::snprintf(m8_rel, sizeof m8_rel, "%.2e", e.rel);
                std::snprintf(m8_abs, sizeof m8_abs, "%.2e", e.maxabs);
                total_nonfinite += e.nonfinite;
                if (e.rel >= 1e-2 || e.nonfinite) ++failures;
            }
            std::printf("%-8s %4d | %-10s | %-9s %-9s | ", route_name(kind), M, raw_col, m8_rel, m8_abs);
            std::vector<std::vector<float>> outs(kNV);
            for (int v = 0; v < kNV; ++v) {
                h.poison(M); h.run_wide(v, M);
                outs[v] = h.result(M);
                const Err e = compare(outs[v], ref);
                ++cases;
                worst_rel = std::max(worst_rel, e.rel);
                worst_abs = std::max(worst_abs, e.maxabs);
                total_nonfinite += e.nonfinite;
                const bool ok = e.rel < 1e-2 && !e.nonfinite;
                if (!ok) ++failures;
                std::printf("%-10.2e%s ", e.rel, ok ? " " : "!");
                h.poison(M); h.run_wide(v, M);
                const auto again = h.result(M);
                ++det_total;
                if (std::memcmp(again.data(), outs[v].data(), again.size() * 4) == 0) ++det_ok;
                else ++failures;
            }
            h.poison(M); h.run_wide(-1, M);
            const auto def = h.result(M);
            const Err ed = compare(def, ref);
            if (ed.rel >= 1e-2 || ed.nonfinite) ++failures;
            // Same K split, RC 8 vs RC 16 grouping: identical DPAS rows, identical bytes.
            const bool same11 = std::memcmp(outs[2].data(), outs[3].data(), outs[2].size() * 4) == 0;
            const bool same35 = std::memcmp(outs[0].data(), outs[4].data(), outs[0].size() * 4) == 0;
            const bool same_r = std::memcmp(outs[0].data(), outs[1].data(), outs[0].size() * 4) == 0;
            const bool same = same11 && same35 && same_r;
            rc_total += 3; rc_ok += same11 + same35 + same_r;
            if (!same) ++failures;
            const char* m8_same = "-";
            if (!m8out.empty()) {
                const bool s8 = std::memcmp(m8out.data(), outs[0].data(), m8out.size() * 4) == 0 &&
                                std::memcmp(m8out.data(), def.data(), m8out.size() * 4) == 0;
                ++m8_total; m8_ok += s8;
                m8_same = s8 ? "yes" : "no";
            }
            std::printf("| %.3e     %s  %-3s        %s\n", ed.maxabs, "ok", same ? "yes" : "NO", m8_same);
        }
    }
    // FP64 anchor: lossless and the wide default against exact math on a few token rows.
    std::printf("\n== FP64 CPU anchor (rows: lossless / wide default / m8 vs exact NVFP4 math) ==\n");
    for (auto [kind, M, rows] : {std::tuple{Route::Uniform, 2, 2}, std::tuple{Route::Edge, 32, 2}, std::tuple{Route::Zipf, 512, 2}}) {
        const Inputs in = make_inputs(kind, M, 100 + M * 7 + int(kind) * 1000);
        h.upload(in);
        h.poison(M); h.lossless(M, false);
        const auto ll = h.result(M);
        h.poison(M); h.run_wide(-1, M);
        const auto wd = h.result(M);
        std::vector<float> m8;
        if (M <= 8) { h.poison(M); h.run_m8(M); m8 = h.result(M); }
        // Anchor rows: the first tokens (edge M=32: token 0 is routed to expert 0, which holds all 32 tokens).
        for (int t = 0; t < rows; ++t) {
            const auto ref = cpu_token(h.model, in, t);
            std::vector<float> rf(ref.begin(), ref.end());
            auto row = [&](const std::vector<float>& a) { return std::vector<float>(a.begin() + size_t(t) * E, a.begin() + size_t(t + 1) * E); };
            const Err a = compare(row(ll), rf), b = compare(row(wd), rf);
            std::printf("%-8s M=%3d t=%d: lossless rel %.2e (max %.2e) | wide rel %.2e (max %.2e)", route_name(kind), M, t,
                        a.rel, a.maxabs, b.rel, b.maxabs);
            if (!m8.empty()) { const Err c = compare(row(m8), rf); std::printf(" | m8 rel %.2e", c.rel); }
            std::printf("\n");
            if (a.rel > 1e-4 || b.rel >= 1e-2) ++failures;
        }
    }
    std::printf("\nPARITY: cases=%zu worst_rel=%.3e worst_maxabs=%.3e nonfinite=%zu determinism=%zu/%zu rc8_vs_rc16_identity=%zu/%zu "
                "m8_vs_wide_bit_identical(M<=8, informational)=%zu/%zu failures=%d -> %s\n",
                cases, worst_rel, worst_abs, total_nonfinite, det_ok, det_total, rc_ok, rc_total, m8_ok, m8_total, failures,
                failures ? "FAIL" : "PASS");
    return failures;
}

double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

void bench(Harness& h, int rounds, const std::vector<int>& ms) {
    std::printf("\n== cold ABBA (Card 5; 64 MiB flush before each call; device ms between markers; median of %d) ==\n", 2 * rounds);
    for (Route kind : {Route::Uniform, Route::Zipf}) {
        std::printf("\n[%s routing]\n%4s | %8s %8s %8s | ", route_name(kind), "M", "LL", "LL+raw", "m8");
        for (auto& v : kVariants) std::printf("%10s ", v.name);
        std::printf("| best_wide      x_vs_LL x_vs_LLraw x_vs_m8  default x_def_LL\n");
        for (int M : ms) {
            const Inputs in = make_inputs(kind, M, 900 + M * 13 + int(kind) * 1000);
            h.upload(in);
            struct Arm { std::string name; std::function<void()> call; std::vector<double> t; };
            std::vector<Arm> arms;
            arms.push_back({"LL", [&, M] { h.lossless(M, false); }, {}});
            if (M >= 9) arms.push_back({"LL+raw", [&, M] { h.lossless(M, true); }, {}});
            if (M <= 8) arms.push_back({"m8", [&, M] { h.run_m8(M); }, {}});
            for (int v = 0; v < kNV; ++v) arms.push_back({kVariants[v].name, [&, v, M] { h.run_wide(v, M); }, {}});
            arms.push_back({"default", [&, M] { h.run_wide(-1, M); }, {}});
            for (auto& a : arms) { a.call(); }
            h.dev.q.wait_and_throw();
            int salt = 0;
            for (int r = 0; r < rounds; ++r) {
                for (size_t i = 0; i < arms.size(); ++i) arms[i].t.push_back(h.timed(arms[i].call, ++salt));
                for (size_t i = arms.size(); i-- > 0;) arms[i].t.push_back(h.timed(arms[i].call, ++salt));
            }
            auto med = [&](const std::string& n) {
                for (auto& a : arms) if (a.name == n) return median(a.t);
                return -1.0;
            };
            const double ll = med("LL"), llr = med("LL+raw"), m8 = med("m8");
            auto cell = [](double v) { if (v < 0) std::printf("%8s ", "-"); else std::printf("%8.4f ", v); };
            std::printf("%4d | ", M); cell(ll); cell(llr); cell(m8); std::printf("| ");
            double best = 1e30; const char* bn = "";
            for (auto& v : kVariants) { const double t = med(v.name); std::printf("%10.4f ", t); if (t < best) { best = t; bn = v.name; } }
            const double def = med("default");
            std::printf("| %-11s %8.3fx %8s %8s %8.4f %7.3fx\n", bn, ll / best,
                        llr > 0 ? (std::to_string(llr / best).substr(0, 5) + "x").c_str() : "-",
                        m8 > 0 ? (std::to_string(m8 / best).substr(0, 5) + "x").c_str() : "-", def, ll / def);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    bool do_parity = false, do_bench = false;
    int rounds = 5;
    std::vector<int> ms(kMs.begin(), kMs.end());
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--parity") do_parity = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--rounds" && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
        else if (a == "--ms" && i + 1 < argc) {
            ms.clear();
            for (const char* p = argv[++i]; *p;) {
                const int v = std::atoi(p);
                if (v < 1 || v > MAXM) { std::fprintf(stderr, "--ms values must be 1..512\n"); return 2; }
                ms.push_back(v);
                while (*p && *p != ',') ++p;
                if (*p == ',') ++p;
            }
        }
        else { std::fprintf(stderr, "usage: %s [--parity] [--bench] [--rounds N] [--ms 2,4,...]\n", argv[0]); return 2; }
    }
    if (!do_parity && !do_bench) do_parity = do_bench = true;
    try {
        sycl::device d{sycl::gpu_selector_v};
        Device dev(d);
        std::printf("device: %s | in_order=%d\n", d.get_info<sycl::info::device::name>().c_str(), int(dev.q.is_in_order()));
        for (int cap : {32, 512}) {
            const auto s = wide::workspace_sizes(cap);
            std::printf("wide workspace @ max_tokens=%d: %.3f MiB (x_f16 %.3f, act_hf %.3f, metadata %.3f KiB; max_groups rc8=%zu rc16=%zu)\n",
                        cap, s.total() / 1048576.0, s.x_f16 / 1048576.0, s.act_hf / 1048576.0,
                        (s.total() - s.x_f16 - s.act_hf) / 1024.0, wide::max_groups_for(cap, 8), wide::max_groups_for(cap, 16));
        }
        Model model = build_model(dev);
        Harness h(dev, model);
        int fails = 0;
        if (do_parity) fails += parity(h);
        if (do_bench) bench(h, rounds, ms);
        dev.q.wait_and_throw();
        std::printf("\nRESULT: %s\n", fails ? "FAIL" : "OK");
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 3;
    }
}
