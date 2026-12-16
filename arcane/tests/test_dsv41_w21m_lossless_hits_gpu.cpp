// Wave-21M Track B candidate 1. Exact routed-hit parity and cold-DRAM ABBA.
#ifdef B70_SHARED_HOST_ONLY
#include "gguf.hpp"
#else
#include "deepseek41_lossless_hits_mr.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
using Bytes = std::vector<uint8_t>;
using Floats = std::vector<float>;

void require(bool ok, const char* what) { if (!ok) throw std::runtime_error(what); }

#ifdef B70_SHARED_HOST_ONLY
constexpr std::array<uint32_t, 4> types{GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ1_S};
constexpr int M = 6, K = 512, FF = 32, E = 36, EXPERTS = 8;

uint16_t u16(const uint8_t* p) { return uint16_t(p[0] | (uint16_t(p[1]) << 8)); }
uint32_t u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}
float half(uint16_t h) { return f16_bits_to_f32(h); }

template<uint32_t T>
uint64_t grid4(unsigned i) {
    if constexpr (T == GGML_IQ1_M || T == GGML_IQ1_S) {
        constexpr std::array<uint64_t, 4> g{
            0xffffffffffffffffULL, 0xffffffffffffff01ULL, 0xffffffffffff0000ULL, 0xffffffffffff01ffULL};
        return g[i & 3];
    } else if constexpr (T == GGML_IQ2_XXS) {
        constexpr std::array<uint64_t, 4> g{
            0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL};
        return g[i & 3];
    } else {
        static_assert(T == GGML_IQ2_XS);
        constexpr std::array<uint64_t, 4> g{
            0x0808080808080808ULL, 0x080808080808082bULL, 0x0808080808081919ULL, 0x0808080808082b08ULL};
        return g[i & 3];
    }
}

uint8_t signs_iq2(uint32_t i) { return uint8_t(i | ((std::popcount(i) & 1u) << 7)); }

template<uint32_t T, bool Packed>
float weight(const uint8_t* blk, int r) {
    const int ib = r / 32, l = (r & 31) / 8, j = r & 7;
    if constexpr (T == GGML_IQ2_XXS) {
        const uint32_t qv = u32(blk + 2 + ib * 8), sv = u32(blk + 6 + ib * 8);
        const float d = half(u16(blk));
        const float db = d * (0.5f + float(sv >> 28)) * 0.25f;
        const uint64_t grid = grid4<T>((qv >> (8 * l)) & 255u);
        const uint8_t signs = signs_iq2((sv >> (7 * l)) & 127u);
        const float gv = float((grid >> (8 * j)) & 255u);
        return db * gv * ((signs & (1u << j)) ? -1.0f : 1.0f);
    } else if constexpr (T == GGML_IQ2_XS) {
        const float d = half(u16(blk));
        const uint16_t qv = u16(blk + 2 + (ib * 4 + l) * 2);
        const uint64_t grid = grid4<T>(qv & 511u);
        const uint8_t signs = signs_iq2(qv >> 9);
        const uint8_t sc = blk[66 + ib];
        const int sn = (l & 2) ? (sc >> 4) : (sc & 15);
        const float db = d * (0.5f + float(sn)) * 0.25f;
        const float gv = float((grid >> (8 * j)) & 255u);
        return db * gv * ((signs & (1u << j)) ? -1.0f : 1.0f);
    } else if constexpr (T == GGML_IQ1_S) {
        const uint16_t qh = u16(blk + 34 + 2 * ib);
        const float dl = half(u16(blk)) * float(2 * ((qh >> 12) & 7) + 1);
        const unsigned idx = blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
        const float delta = (qh & 0x8000u) ? -0.125f : 0.125f;
        float gv;
        if constexpr (Packed) {
            uint16_t packed = 0;
            const uint64_t grid = grid4<T>(idx);
            for (int n = 0; n < 8; ++n) {
                const int v = int(int8_t((grid >> (8 * n)) & 255u)) + 1;
                packed |= uint16_t(v) << (2 * n);
            }
            gv = float(int((packed >> (2 * j)) & 3u) - 1);
        } else {
            gv = float(int8_t((grid4<T>(idx) >> (8 * j)) & 255u));
        }
        return dl * (gv + delta);
    } else {
        static_assert(T == GGML_IQ1_M);
        const uint16_t sc0 = u16(blk + 48), sc1 = u16(blk + 50), sc2 = u16(blk + 52), sc3 = u16(blk + 54);
        const uint16_t dbits = uint16_t((sc0 >> 12) | ((sc1 >> 8) & 0xf0u) |
                                       ((sc2 >> 4) & 0xf00u) | (sc3 & 0xf000u));
        const float d = half(dbits);
        const uint16_t sc = ib < 2 ? sc0 : (ib < 4 ? sc1 : (ib < 6 ? sc2 : sc3));
        const int shift = 6 * (ib & 1);
        const float dl = d * float(2 * ((sc >> (shift + 3 * (l >> 1))) & 7) + 1);
        const uint8_t qh = blk[32 + ib * 2 + (l >> 1)];
        const uint8_t q = blk[ib * 4 + l];
        const uint32_t idx = uint32_t(q) | ((l & 1) ? ((uint32_t(qh) << 4) & 0x700u)
                                                   : ((uint32_t(qh) << 8) & 0x700u));
        const bool neg = (l & 1) ? (qh & 0x80u) : (qh & 0x08u);
        const float delta = neg ? -0.125f : 0.125f;
        float gv;
        if constexpr (Packed) {
            uint16_t packed = 0;
            const uint64_t grid = grid4<T>(idx);
            for (int n = 0; n < 8; ++n) {
                const int v = int(int8_t((grid >> (8 * n)) & 255u)) + 1;
                packed |= uint16_t(v) << (2 * n);
            }
            gv = float(int((packed >> (2 * j)) & 3u) - 1);
        } else {
            gv = float(int8_t((grid4<T>(idx) >> (8 * j)) & 255u));
        }
        return dl * (gv + delta);
    }
}

template<uint32_t T, bool Packed>
float dot(const uint8_t* w, const float* x, int cols) {
    std::array<float, 16> lanes{};
    for (int b = 0; b < cols / 256; ++b) {
        const uint8_t* blk = w + size_t(b) * (T == GGML_IQ1_M ? 56 : (T == GGML_IQ1_S ? 50 :
                                             (T == GGML_IQ2_XXS ? 66 : 74)));
        for (int lane = 0; lane < 16; ++lane) {
            for (int ll = 0; ll < 2; ++ll) {
                const int l = (lane & 1) * 2 + ll;
                for (int j = 0; j < 8; ++j) {
                    const int r = (lane >> 1) * 32 + l * 8 + j;
                    lanes[lane] = mac(lanes[lane], weight<T, Packed>(blk, r), x[b * 256 + r]);
                }
            }
        }
    }
    for (int d = 8; d; d >>= 1)
        for (int i = 0; i < 16; ++i) lanes[i] = lanes[i] + lanes[i ^ d];
    return lanes[0];
}

struct HostBank {
    size_t rb, stride;
    Bytes bytes;
    const uint8_t* row(int expert, int r) const { return bytes.data() + size_t(expert) * stride + size_t(r) * rb; }
};

HostBank host_bank(uint32_t type, int rows, int cols, uint32_t seed) {
    const size_t bb = type == GGML_IQ1_M ? 56 : (type == GGML_IQ1_S ? 50 : (type == GGML_IQ2_XXS ? 66 : 74));
    HostBank b{size_t(cols / 256) * bb, 0, {}};
    b.stride = b.rb * rows;
    b.bytes.resize(EXPERTS * b.stride);
    std::mt19937 rng(seed);
    for (auto& v : b.bytes) v = uint8_t(rng());
    for (size_t off = 0; off < b.stride; off += bb) {
        uint8_t* p = b.bytes.data() + off;
        if (type == GGML_IQ2_XXS) {
            for (int i = 0; i < 32; ++i) p[2 + i] &= 3;
            const uint16_t d = uint16_t(0x1800 + (rng() & 0x7ff));
            p[0] = uint8_t(d); p[1] = uint8_t(d >> 8);
        } else if (type == GGML_IQ2_XS) {
            for (int i = 0; i < 16; ++i) {
                const uint16_t q = uint16_t((u16(p + 2 + 2 * i) & 0xfe00u) | (rng() & 3));
                p[2 + 2 * i] = uint8_t(q); p[3 + 2 * i] = uint8_t(q >> 8);
            }
            const uint16_t d = uint16_t(0x1800 + (rng() & 0x7ff));
            p[0] = uint8_t(d); p[1] = uint8_t(d >> 8);
        } else if (type == GGML_IQ1_S) {
            for (int i = 0; i < 32; ++i) p[2 + i] &= 3;
            for (int i = 0; i < 8; ++i) {
                const uint16_t qh = u16(p + 34 + 2 * i) & 0x8000u;
                p[34 + 2 * i] = uint8_t(qh); p[35 + 2 * i] = uint8_t(qh >> 8);
            }
            const uint16_t d = uint16_t(0x2800 + (rng() & 0x7ff));
            p[0] = uint8_t(d); p[1] = uint8_t(d >> 8);
        } else {
            for (int i = 0; i < 32; ++i) p[i] &= 3;
            for (int i = 0; i < 16; ++i) p[32 + i] &= 0x88;
            const uint16_t scale = uint16_t(0x2800 + (rng() & 0x7ff));
            for (int s = 0; s < 4; ++s) {
                uint16_t v = u16(p + 48 + 2 * s);
                v = uint16_t((v & 0x0fffu) | (((scale >> (4 * s)) & 15u) << 12));
                p[48 + 2 * s] = uint8_t(v); p[49 + 2 * s] = uint8_t(v >> 8);
            }
        }
    }
    return b;
}

Floats host_inputs(int pattern) {
    Floats x(M * K);
    std::mt19937 rng(0x21b00 + pattern);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        if (pattern == 0) x[i] = dist(rng);
        else if (pattern == 1) x[i] = (i & 1) ? -0x1p20f : 0x1p20f;
        else if (pattern == 2) x[i] = std::bit_cast<float>(uint32_t(rng() & 0x807fffffu));
        else x[i] = std::array{0x1p24f, 1.0f, -0x1p24f, -1.0f}[i & 3];
    }
    return x;
}

template<uint32_t T>
size_t host_type(uint32_t type, int& comparisons) {
    auto gate = host_bank(T, FF, K, 0x7100 + type), up = host_bank(T, FF, K, 0x7200 + type);
    auto down = host_bank(T, E, FF, 0x7300 + type);
    size_t checked = 0;
    for (int pattern = 0; pattern < 4; ++pattern) {
        const auto x = host_inputs(pattern);
        for (int hits = 1; hits <= 6; ++hits) {
            Floats ag(hits * FF), bg(hits * FF), ad(hits * E), bd(hits * E);
            for (int h = 0; h < hits; ++h) {
                const int expert = (h * 3 + pattern) % EXPERTS, token = (h * 5 + h / 3) % M;
                const float wt = float(int(h % 7) - 3) * 0.03125f + 0.375f;
                for (int r = 0; r < FF; ++r) {
                    const auto* g = gate.row(expert, r);
                    const auto* u = up.row(expert, r);
                    const float* xv = x.data() + token * K;
                    const float rg = dot<T, false>(g, xv, K), cg = dot<T, true>(g, xv, K);
                    const float ru = dot<T, false>(u, xv, K), cu = dot<T, true>(u, xv, K);
                    const float gg0 = std::min(rg, 30.0f), gg1 = std::min(cg, 30.0f);
                    const float uu0 = std::max(-30.0f, std::min(ru, 30.0f));
                    const float uu1 = std::max(-30.0f, std::min(cu, 30.0f));
                    ag[h * FF + r] = (gg0 / (1.0f + std::exp(-gg0))) * uu0;
                    bg[h * FF + r] = (gg1 / (1.0f + std::exp(-gg1))) * uu1;
                }
                for (int r = 0; r < E; ++r) {
                    const auto* d = down.row(expert, r);
                    ad[h * E + r] = dot<T, false>(d, ag.data() + h * FF, FF) * wt;
                    bd[h * E + r] = dot<T, true>(d, bg.data() + h * FF, FF) * wt;
                }
            }
            require(std::memcmp(ag.data(), bg.data(), ag.size() * sizeof(float)) == 0, "CPU GateUp 0-ULP");
            ++comparisons; checked += ag.size();
            require(std::memcmp(ad.data(), bd.data(), ad.size() * sizeof(float)) == 0, "CPU Down 0-ULP");
            ++comparisons; checked += ad.size();
        }
    }
    std::printf("CPU_PARITY type=%s hits=1..6 passes=2 patterns=4 memcmp=0\n", ggml_type_name(type));
    return checked;
}

void cpu_tests() {
    int comparisons = 0;
    size_t checked = 0;
    for (uint32_t type : types) {
        if (type == GGML_IQ1_M) checked += host_type<GGML_IQ1_M>(type, comparisons);
        else if (type == GGML_IQ2_XXS) checked += host_type<GGML_IQ2_XXS>(type, comparisons);
        else if (type == GGML_IQ2_XS) checked += host_type<GGML_IQ2_XS>(type, comparisons);
        else checked += host_type<GGML_IQ1_S>(type, comparisons);
    }
    require(comparisons == 192, "CPU coverage count");
    std::printf("CPU 0-ULP memcmp==0: %d/%d floats=%zu failures=0\n", comparisons, comparisons, checked);
}
#else
namespace fast = b70::dsv41_lossless_hits_mr;
constexpr int E = 5120, FF = 2304, K = 5120, EXPERTS = 64;
constexpr std::array<uint32_t, 4> types{GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ1_S};
static_assert(fast::eligible(GGML_IQ1_M, fast::Pass::gate_up, 1.05));
static_assert(!fast::eligible(GGML_IQ1_M, fast::Pass::gate_up, 1.0499));
static_assert(!fast::eligible(GGML_Q2_K, fast::Pass::down, 2.0));

struct Bank { const uint8_t* p; size_t stride; };

Bank make_bank(DeviceContext& dev, uint32_t type, int rows, int cols, uint32_t seed, Bytes& host) {
    const size_t rb = iquant_detail::row_bytes(type, cols), stride = rows * rb;
    host.resize(EXPERTS * stride);
    std::mt19937 rng(seed);
    for (auto& v : host) v = uint8_t(rng());
    const size_t block = iquant_detail::block_bytes(type);
    for (size_t off = 0; off < stride; off += block) {
        if (type == GGML_IQ1_M) {
            const uint16_t scale = uint16_t(0x2800 + (rng() & 0x7ff));
            for (int s = 0; s < 4; ++s) {
                const size_t p = off + 48 + size_t(s) * 2;
                uint16_t v = uint16_t(host[p]) | (uint16_t(host[p + 1]) << 8);
                v = uint16_t((v & 0x0fffu) | (((scale >> (s * 4)) & 15u) << 12));
                host[p] = uint8_t(v); host[p + 1] = uint8_t(v >> 8);
            }
        } else {
            const uint16_t scale = uint16_t((type == GGML_IQ1_S ? 0x2800 : 0x1800) + (rng() & 0x7ff));
            host[off] = uint8_t(scale); host[off + 1] = uint8_t(scale >> 8);
        }
    }
    auto* p = dev.alloc_dev<uint8_t>(host.size());
    dev.q.memcpy(p, host.data(), host.size()).wait_and_throw();
    return {p, stride};
}

Dsv41HitPack36 make_pack(int n, int M, int mode, uint32_t seed) {
    Dsv41HitPack36 p{};
    std::mt19937 rng(seed);
    for (int h = 0; h < n; ++h) {
        p.token_idx[h] = uint16_t((h * 5 + h / 3) % M);
        p.local_expert[h] = uint16_t(rng() & 63u);
        p.weight[h] = float(int(h % 7) - 3) * 0.03125f + 0.375f;
    }
    if (mode >= 1 && mode <= 4) {
        for (int h = 0; h < n; ++h) p.local_expert[h] = p.local_expert[0];
    } else if (mode == 5) {
        for (int h = 0; h < n; ++h) p.local_expert[h] = uint16_t(h < (n + 1) / 2 ? 7 : 11);
    } else if (mode == 6) {
        for (int h = 0; h < n; ++h) p.local_expert[h] = uint16_t(h < 2 ? 13 : (h < 4 ? 17 : 19));
    }
    return p;
}

Floats input_pattern(int pattern) {
    Floats x(6 * K);
    std::mt19937 rng(0x21a00 + pattern);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    for (size_t i = 0; i < x.size(); ++i) {
        if (pattern == 0) x[i] = dist(rng);
        else if (pattern == 1) x[i] = (i & 1) ? -0x1p20f : 0x1p20f;
        else if (pattern == 2) x[i] = std::bit_cast<float>(uint32_t(rng() & 0x807fffffu));
        else x[i] = std::array{0x1p24f, 1.0f, -0x1p24f, -1.0f}[i & 3];
    }
    return x;
}

void exact(DeviceContext& dev, const char* label, const float* ref, const float* got, size_t n) {
    Floats a(n), b(n);
    dev.q.memcpy(a.data(), ref, n * sizeof(float));
    dev.q.memcpy(b.data(), got, n * sizeof(float)).wait_and_throw();
    if (std::memcmp(a.data(), b.data(), n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i) if (std::memcmp(&a[i], &b[i], sizeof(float))) {
            std::fprintf(stderr, "%s idx=%zu ref=%08x got=%08x ref_f=%a got_f=%a\n", label, i,
                std::bit_cast<uint32_t>(a[i]), std::bit_cast<uint32_t>(b[i]), a[i], b[i]);
            break;
        }
        throw std::runtime_error("0-ULP memcmp failed");
    }
}

struct Times { double base = 0, fast = 0; };

void launch(DeviceContext& dev, bool use_fast, fast::Pass pass, uint32_t type, Bank gate, Bank up, Bank down,
            const float* x, float* act, float* out, const Dsv41HitPack36& p, int hits, int M) {
    if (pass == fast::Pass::gate_up) {
        if (use_fast) {
            require(fast::try_launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, gate.p, gate.stride,
                up.p, up.stride, x, act, p, hits, M, EXPERTS, FF, K, 30.0f, true, true), "fast gate declined");
        } else {
            launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, gate.p, gate.stride, up.p, up.stride,
                x, act, p, hits, M, EXPERTS, FF, K, 30.0f, true, true);
        }
    } else {
        if (use_fast) {
            require(fast::try_launch_dsv41_routed_hits_down_scale(dev.q, type, down.p, down.stride,
                act, out, p, hits, EXPERTS, E, FF, true, true), "fast down declined");
        } else {
            launch_dsv41_routed_hits_down_scale(dev.q, type, down.p, down.stride, act, out, p, hits,
                EXPERTS, E, FF, true, true);
        }
    }
}

Times abba(DeviceContext& dev, fast::Pass pass, uint32_t type, Bank gate, Bank up, Bank down,
           const float* x, float* ref_act, float* got_act, float* ref_out, float* got_out,
           int hits, int M, uint32_t seed) {
    if (pass == fast::Pass::down)
        dev.q.memcpy(got_act, ref_act, 36 * FF * sizeof(float)).wait_and_throw();
    const auto probe = make_pack(hits, M, 0, seed);
    launch(dev, false, pass, type, gate, up, down, x, ref_act, ref_out, probe, hits, M);
    launch(dev, true, pass, type, gate, up, down, x, got_act, got_out, probe, hits, M);
    exact(dev, pass == fast::Pass::gate_up ? "ABBA gate" : "ABBA down",
          pass == fast::Pass::gate_up ? ref_act : ref_out, pass == fast::Pass::gate_up ? got_act : got_out,
          size_t(hits) * (pass == fast::Pass::gate_up ? FF : E));
    auto run = [&](bool use_fast, int segment) {
        constexpr int iterations = 8;
        dev.q.wait_and_throw();
        const auto begin = std::chrono::steady_clock::now();
        for (int i = 0; i < iterations; ++i) {
            auto p = make_pack(hits, M, 0, seed + uint32_t(segment * iterations + i + 1) * 97u);
            launch(dev, use_fast, pass, type, gate, up, down, x,
                   use_fast ? got_act : ref_act, use_fast ? got_out : ref_out, p, hits, M);
        }
        dev.q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / iterations;
    };
    const double a1 = run(false, 0), b1 = run(true, 1), b2 = run(true, 2), a2 = run(false, 3);
    Times t{(a1 + a2) / 2, (b1 + b2) / 2};
    std::printf("ABBA type=%s pass=%s hits=%d M=%d A1_us=%.3f B1_us=%.3f B2_us=%.3f A2_us=%.3f "
                "base_us=%.3f fast_us=%.3f speedup=%.4fx memcmp=0\n", ggml_type_name(type),
        pass == fast::Pass::gate_up ? "gate_up" : "down", hits, M, a1, b1, b2, a2,
        t.base, t.fast, t.base / t.fast);
    return t;
}

void gpu_tests() {
    const sycl::device device{sycl::gpu_selector_v};
    require(device.get_backend() == sycl::backend::ext_oneapi_level_zero &&
        device.get_info<sycl::ext::intel::info::device::pci_address>() == "0000:e3:00.0" &&
        device.get_info<sycl::info::device::name>().find("B70") != std::string::npos, "expected Card 5 B70");
    require(device.get_info<sycl::ext::intel::info::device::free_memory>() >= (3ull << 30), "low free VRAM");
    std::puts("Card 5 PCI 0000:e3:00.0 CANDIDATE=1");
    DeviceContext dev(device, 5);
    auto* x = dev.alloc_dev<float>(6 * K);
    auto* ref_act = dev.alloc_dev<float>(36 * FF);
    auto* got_act = dev.alloc_dev<float>(36 * FF);
    auto* ref_out = dev.alloc_dev<float>(40 * E);
    auto* got_out = dev.alloc_dev<float>(40 * E);
    int parity = 0;
    std::array<std::array<std::array<Times, 6>, 2>, 4> bench{};
    Bytes host;
    for (int ti = 0; ti < 4; ++ti) {
        const uint32_t type = types[ti];
        Bank gate = make_bank(dev, type, FF, K, 0x7100 + ti, host);
        Bank up = make_bank(dev, type, FF, K, 0x7200 + ti, host);
        Bank down = make_bank(dev, type, E, FF, 0x7300 + ti, host);
        for (int pattern = 0; pattern < 4; ++pattern) {
            const auto hx = input_pattern(pattern);
            dev.q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
            for (int hits = 1; hits <= 6; ++hits) {
                const int mode = pattern == 0 ? 0 : (pattern == 1 ? hits : (pattern == 2 ? 5 : 6));
                auto p = make_pack(hits, 6, mode, 0x2100 + pattern * 31 + hits);
                for (bool group : {false, true}) for (bool uniform : {false, true}) {
                    const bool scatter = (pattern & 1) != 0;
                    const int out_rows = scatter ? hits + 3 : hits;
                    std::vector<uint16_t> slots(hits);
                    for (int h = 0; h < hits; ++h) slots[h] = uint16_t(scatter ? hits - h : h);
                    const uint16_t* slotp = scatter ? slots.data() : nullptr;
                    dev.q.memset(ref_act, 0xff, 36 * FF * sizeof(float));
                    dev.q.memset(got_act, 0xff, 36 * FF * sizeof(float));
                    dev.q.memset(ref_out, 0xff, 40 * E * sizeof(float));
                    dev.q.memset(got_out, 0xff, 40 * E * sizeof(float));
                    launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, gate.p, gate.stride, up.p, up.stride,
                        x, ref_act, p, hits, 6, EXPERTS, FF, K, 30.0f, group, uniform);
                    require(fast::try_launch_dsv41_routed_hits_gate_up_clamp(dev.q, type, gate.p, gate.stride,
                        up.p, up.stride, x, got_act, p, hits, 6, EXPERTS, FF, K, 30.0f,
                        group, uniform), "fast gate declined");
                    exact(dev, "gate_up", ref_act, got_act, 36 * FF); ++parity;
                    launch_dsv41_routed_hits_down_scale(dev.q, type, down.p, down.stride, ref_act, ref_out,
                        p, hits, EXPERTS, E, FF, group, uniform, slotp, out_rows);
                    require(fast::try_launch_dsv41_routed_hits_down_scale(dev.q, type, down.p, down.stride,
                        got_act, got_out, p, hits, EXPERTS, E, FF, group, uniform, slotp, out_rows),
                        "fast down declined");
                    exact(dev, "down_scatter", ref_out, got_out, 40 * E); ++parity;
                }
            }
            std::printf("PARITY type=%s pattern=%d hits=1..6 memcmp=0\n", ggml_type_name(type), pattern);
        }
        const auto hx = input_pattern(0);
        dev.q.memcpy(x, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
        for (int pi = 0; pi < 2; ++pi) {
            const auto pass = pi == 0 ? fast::Pass::gate_up : fast::Pass::down;
            double a = 0, b = 0;
            for (int hits = 1; hits <= 6; ++hits) {
                const int M = hits < 4 ? hits : 4 + (hits & 1);
                bench[ti][pi][hits - 1] = abba(dev, pass, type, gate, up, down, x, ref_act, got_act,
                    ref_out, got_out, hits, M, 0x5100 + ti * 1000 + pi * 100 + hits * 10);
                a += bench[ti][pi][hits - 1].base; b += bench[ti][pi][hits - 1].fast;
            }
            const bool enabled = fast::eligible(type, pass, a / b);
            std::printf("ELIGIBILITY type=%s pass=%s base_sum_us=%.3f fast_sum_us=%.3f speedup=%.4fx enabled=%d\n",
                ggml_type_name(type), pi == 0 ? "gate_up" : "down", a, b, a / b, int(enabled));
        }
    }
    std::printf("GPU 0-ULP memcmp==0: %d/%d failures=0\n", parity, parity);
    require(parity == 768, "GPU coverage count");
    std::puts("CANDIDATE_1_MEASURED");
}
#endif
} // namespace

int main(int argc, char** argv) try {
#ifdef B70_SHARED_HOST_ONLY
    (void)argv;
    require(argc == 1, "CPU build takes no arguments");
    cpu_tests();
#else
    require(argc == 2 && std::strcmp(argv[1], "--gpu") == 0, "device execution requires --gpu");
    gpu_tests();
#endif
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
