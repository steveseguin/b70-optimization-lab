// Wave-31 Phase 1, Card 4 only: standalone exact-890 SoA FP4 KV gate.
// Modes: all (default) | host | exhaustive | accuracy | abba [rounds].
// GPU admission: ONEAPI_DEVICE_SELECTOR=level_zero:4 (PCI a3:00 is also checked here).
#include "xe2_dsv41_kv_fp4.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace kv = b70::dsv41_kv_fp4;
namespace {
uint64_t checks = 0, failures = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) { ++failures; std::printf("FAIL %s\n", what); }
}

void host_tests() {
    for (size_t rows : {size_t(1), size_t(3), size_t(8192), size_t(32768)}) {
        const kv::Fp4SlabLayout l(rows);
        check(l.comp_data_offset == 0 && l.comp_scale_offset % 64 == 0 && l.idx_data_offset % 64 == 0 &&
              l.idx_scale_offset % 64 == 0, "all four FP4 planes are 64-byte aligned");
        check(l.total_bytes == rows * size_t(kv::kFp4RowBytes) + l.padding_bytes && l.padding_bytes <= 192,
              "exact-890 SoA geometry and <=192 B cache padding");
    }
    check(kv::ue4m3_encode(0.0f) == 0 && kv::ue4m3_encode(-0.0f) == 0, "UE4M3 signed zero");
    check(kv::ue4m3_encode(std::numeric_limits<float>::denorm_min()) == 0, "UE4M3 float subnormal underflow");
    check(kv::ue4m3_encode(std::numeric_limits<float>::infinity()) == 126, "UE4M3 infinity saturation");
    check(kv::ue4m3_encode(std::numeric_limits<float>::quiet_NaN()) == 0, "UE4M3 NaN clean zero");
    check(kv::ue4m3_encode(448.0f) == 126 && kv::ue4m3_encode(10000.0f) == 126, "UE4M3 448 saturation");
    check(kv::ue4m3_to_float(0x7f) == 0.0f && kv::ue4m3_to_float(0xff) == 0.0f, "UE4M3 0x7F guard");
    bool finite = true;
    for (unsigned s = 0; s < 256; ++s) finite &= std::isfinite(kv::e8m0_to_float(s));
    check(finite, "all 256 E8M0 scales finite including 0xFF");
    check(kv::e8m0_encode_floor(std::numeric_limits<float>::infinity()) == 254, "E8M0 clamps to 254");
    check(std::signbit(kv::e2m1_value(8)) && kv::e2m1_value(8) == 0.0f, "E2M1 negative zero");
}
} // namespace

#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() {
    host_tests();
    std::printf("W31_HOST %s checks=%llu failures=%llu\n", failures ? "FAIL" : "PASS",
                (unsigned long long)checks, (unsigned long long)failures);
    return failures != 0;
}
#else

namespace {
using hf = sycl::half;
namespace es = sycl::ext::intel::esimd;
constexpr size_t kRowHalfs = kv::kCompDims + kv::kIdxDims;
constexpr auto kAlign16 = es::properties{es::alignment<16>};

uint16_t half_bits(float x) { return sycl::bit_cast<uint16_t>(hf(x)); }
double median(std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return x.size() & 1 ? x[x.size() / 2] : (x[x.size() / 2 - 1] + x[x.size() / 2]) * 0.5;
}

struct Rig {
    sycl::queue q;
    std::vector<void*> mem;
    Rig() : q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{},
                                                       sycl::property::queue::enable_profiling{}}) {
        const auto pci = q.get_device().get_info<sycl::ext::intel::info::device::pci_address>();
        if (pci.find("a3:00") == std::string::npos) throw std::runtime_error("Card 4 (PCI a3:00) only");
    }
    template<class T> T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q);
        if (!p) throw std::bad_alloc();
        mem.push_back(p);
        return p;
    }
    ~Rig() {
        q.wait();
        for (void* p : mem) sycl::free(p, q);
    }
};

struct Metrics {
    double cos = 0, rel_l2 = 0, max_abs = 0;
};
Metrics accuracy(const float* ref, const float* got, size_t n) {
    double dot = 0, nr = 0, ng = 0, ne = 0, mx = 0;
    for (size_t i = 0; i < n; ++i) {
        const double a = ref[i], b = got[i], e = a - b;
        dot += a * b; nr += a * a; ng += b * b; ne += e * e; mx = std::max(mx, std::abs(e));
    }
    return {dot / std::sqrt(nr * ng), std::sqrt(ne / nr), mx};
}

void exhaustive_tests() {
    Rig r;
    uint64_t diff_bits = 0, packed_diff = 0, saturation_values = 0;

    // Raw NVFP4: every UE4M3 code crossed with all 16 E2M1 codes, plus 0x7F/0xFF guards.
    {
        constexpr size_t rows = 5;
        const kv::Fp4SlabLayout l(rows);
        std::vector<uint8_t> host(l.total_bytes, 0);
        for (size_t row = 0; row < rows; ++row) for (int b = 0; b < 32; ++b) {
            const int block = int(row) * 32 + b;
            kv::comp_scales(host.data(), l, row)[b] = uint8_t(block < 128 ? block : (block == 128 ? 0x7f : (block == 129 ? 0xff : block)));
            auto* d = kv::comp_data(host.data(), l, row) + b * 8;
            for (int i = 0; i < 8; ++i) d[i] = uint8_t(((2 * i + block) & 15) | (((2 * i + 1 + block) & 15) << 4));
        }
        auto* slab = r.get<uint8_t>(l.total_bytes);
        auto* out = r.get<float>(rows * kv::kCompDims);
        r.q.memcpy(slab, host.data(), l.total_bytes).wait();
        r.q.parallel_for(sycl::range<1>(rows), kv::DequantFp4CompKernel<true>{slab, out, l}).wait();
        std::vector<float> gpu(rows * kv::kCompDims);
        r.q.memcpy(gpu.data(), out, gpu.size() * 4).wait();
        for (size_t row = 0; row < rows; ++row) {
            std::array<float, kv::kCompDims> cpu;
            for (int b = 0; b < 32; ++b)
                kv::dequant_comp_block_values(kv::comp_data(host.data(), l, row) + b * 8,
                                              kv::comp_scales(host.data(), l, row)[b], cpu.data() + b * 16);
            for (size_t i = 0; i < cpu.size(); ++i) {
                const uint32_t a = std::bit_cast<uint32_t>(cpu[i]), b = std::bit_cast<uint32_t>(gpu[row * 512 + i]);
                if (a != b && diff_bits == 0) std::printf("RAW_COMP_DIFF row=%zu i=%zu cpu=%08x gpu=%08x scale=%02x data=%02x\n",
                                                           row, i, a, b, kv::comp_scales(host.data(), l, row)[i / 16],
                                                           kv::comp_data(host.data(), l, row)[i / 2]);
                diff_bits += std::popcount(a ^ b);
            }
        }
        check(kv::ue4m3_to_float(0x7f) == 0.0f && std::isfinite(kv::ue4m3_to_float(0xff)), "raw UE4M3 guards");
    }

    // Raw MXFP4: all 256 E8M0 codes, including the finite 0xFF guard, crossed with every E2M1 code.
    {
        constexpr size_t rows = 64;
        const kv::Fp4SlabLayout l(rows);
        std::vector<uint8_t> host(l.total_bytes, 0);
        for (size_t row = 0; row < rows; ++row) {
            uint32_t sw = 0;
            for (int b = 0; b < 4; ++b) {
                const int block = int(row) * 4 + b;
                sw |= uint32_t(block) << (8 * b);
                auto* d = kv::idx_data(host.data(), l, row) + b * 16;
                for (int i = 0; i < 16; ++i) d[i] = uint8_t(((2 * i + block) & 15) | (((2 * i + 1 + block) & 15) << 4));
            }
            *kv::idx_scales(host.data(), l, row) = sw;
        }
        auto* slab = r.get<uint8_t>(l.total_bytes);
        auto* out = r.get<float>(rows * kv::kIdxDims);
        r.q.memcpy(slab, host.data(), l.total_bytes).wait();
        r.q.parallel_for(sycl::range<1>(rows), kv::DequantFp4IdxKernel<true>{slab, out, l}).wait();
        std::vector<float> gpu(rows * kv::kIdxDims);
        r.q.memcpy(gpu.data(), out, gpu.size() * 4).wait();
        bool no_nan = true;
        for (size_t row = 0; row < rows; ++row) {
            std::array<float, kv::kIdxDims> cpu;
            const uint32_t sw = *kv::idx_scales(host.data(), l, row);
            for (int b = 0; b < 4; ++b)
                kv::dequant_idx_block_values(kv::idx_data(host.data(), l, row) + b * 16, uint8_t(sw >> (8 * b)), cpu.data() + b * 32);
            for (size_t i = 0; i < cpu.size(); ++i) {
                const uint32_t a = std::bit_cast<uint32_t>(cpu[i]), b = std::bit_cast<uint32_t>(gpu[row * 128 + i]);
                if (a != b && diff_bits == 0) std::printf("RAW_IDX_DIFF row=%zu i=%zu cpu=%08x gpu=%08x scale=%02x data=%02x\n",
                                                           row, i, a, b, uint8_t(sw >> (8 * (i / 32))),
                                                           kv::idx_data(host.data(), l, row)[i / 2]);
                diff_bits += std::popcount(a ^ b);
                no_nan &= !std::isnan(gpu[row * 128 + i]);
            }
        }
        check(no_nan, "E8M0 0xFF dequant never creates NaN");
    }

    // GPU quant vs the host oracle. Blocks 0..126 request every usable UE4M3 scale;
    // later blocks cover +/-0, FP16 subnormals, Inf/NaN and |x| > 2688 saturation.
    {
        constexpr size_t rows = 5;
        const kv::Fp4SlabLayout l(rows);
        std::vector<uint16_t> src(rows * kRowHalfs, 0);
        for (int block = 0; block < 160; ++block) {
            const size_t row = size_t(block / 32), b = size_t(block % 32);
            const float scale = block < 127 ? kv::ue4m3_value(block) : 1.0f;
            for (int i = 0; i < 16; ++i) {
                float v = scale * 6.0f;
                if (block == 127) v = i == 0 ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
                if (block == 128) v = 5000.0f;
                if (block == 129) v = -5000.0f;
                if (block == 130) v = i & 1 ? -0.0f : 0.0f;
                if (block == 131) v = kv::half_to_float(i & 1 ? uint16_t(0x8001) : uint16_t(0x0001));
                if (block >= 132) v = float((i - 7) * (block - 120)) * 0.125f;
                src[row * kRowHalfs + b * 16 + i] = half_bits(v);
            }
        }
        for (size_t row = 0; row < rows; ++row) for (int i = 0; i < 128; ++i)
            src[row * kRowHalfs + 512 + i] = half_bits(float((i % 17) - 8) * 0.25f * float(row + 1));
        std::vector<uint8_t> cpu(l.total_bytes, 0);
        for (size_t row = 0; row < rows; ++row) kv::quant_row(src.data(), cpu.data(), l, row);
        auto* dsrc = r.get<hf>(src.size());
        auto* slab = r.get<uint8_t>(l.total_bytes);
        auto* comp = r.get<float>(rows * 512);
        auto* idx = r.get<float>(rows * 128);
        r.q.memcpy(dsrc, src.data(), src.size() * 2).wait();
        r.q.memset(slab, 0, l.total_bytes).wait();
        kv::quant_row(r.q, dsrc, slab, l);
        kv::dequant_row(r.q, slab, l, comp, idx);
        r.q.wait_and_throw();
        std::vector<uint8_t> gpu(l.total_bytes);
        std::vector<float> gc(rows * 512), gi(rows * 128);
        r.q.memcpy(gpu.data(), slab, gpu.size()).wait();
        r.q.memcpy(gc.data(), comp, gc.size() * 4).wait();
        r.q.memcpy(gi.data(), idx, gi.size() * 4).wait();
        for (size_t i = 0; i < gpu.size(); ++i) {
            if (gpu[i] != cpu[i]) {
                if (packed_diff < 24) std::printf("PACK_DIFF offset=%zu cpu=%02x gpu=%02x\n", i, cpu[i], gpu[i]);
                ++packed_diff;
            }
        }
        for (size_t row = 0; row < rows; ++row) {
            std::array<float, 512> cc;
            std::array<float, 128> ci;
            kv::dequant_row(cpu.data(), l, row, cc.data(), ci.data());
            for (size_t i = 0; i < 512; ++i) {
                diff_bits += std::popcount(std::bit_cast<uint32_t>(cc[i]) ^ std::bit_cast<uint32_t>(gc[row * 512 + i]));
                if (std::abs(gc[row * 512 + i]) == 2688.0f) ++saturation_values;
            }
            for (size_t i = 0; i < 128; ++i)
                diff_bits += std::popcount(std::bit_cast<uint32_t>(ci[i]) ^ std::bit_cast<uint32_t>(gi[row * 128 + i]));
        }
        bool scales_ok = true, no_reserved = true;
        for (int block = 0; block < 160; ++block) {
            const size_t row = size_t(block / 32), b = size_t(block % 32);
            const uint8_t sc = kv::comp_scales(gpu.data(), l, row)[b];
            if (block < 127 && sc != block) {
                if (scales_ok) std::printf("SCALE_DIFF block=%d expected=%02x got=%02x src=%04x decoded=%g\n",
                                           block, block, sc, src[row * kRowHalfs + b * 16], kv::ue4m3_value(block) * 6.0f);
                scales_ok = false;
            }
            no_reserved &= sc != 0x7f && sc != 0xff;
        }
        check(scales_ok, "GPU round-to-nearest emits all 127 usable UE4M3 scale codes");
        check(no_reserved, "quant never emits reserved UE4M3 0x7F");
        check(kv::comp_scales(gpu.data(), l, 3)[31] == 126 && kv::comp_scales(gpu.data(), l, 4)[0] == 126,
              "Inf and |x|>2688 saturate at scale 448");
        check(gc[3 * 512 + 31 * 16] == 0.0f, "NaN element dequantizes cleanly to zero");
        std::printf("SAT_PROBE scale128=%u value128=%g scale127=%u nan127=%g idx_scale_cpu=%08x gpu=%08x\n",
                    kv::comp_scales(gpu.data(), l, 4)[0], gc[4 * 512],
                    kv::comp_scales(gpu.data(), l, 3)[31], gc[3 * 512 + 31 * 16],
                    *kv::idx_scales(cpu.data(), l, 0), *kv::idx_scales(gpu.data(), l, 0));
    }
    check(diff_bits == 0, "CPU oracle vs GPU ESIMD diff_bits=0");
    check(packed_diff == 0, "CPU/GPU packed quant bytes identical");
    std::printf("W31_EXHAUSTIVE %s diff_bits=%llu packed_diff=%llu saturated_2688=%llu checks=%llu failures=%llu\n",
                failures ? "FAIL" : "PASS", (unsigned long long)diff_bits, (unsigned long long)packed_diff,
                (unsigned long long)saturation_values, (unsigned long long)checks, (unsigned long long)failures);
}

enum class Dist { gaussian, heavy50, heavy5000, rmsnorm };
const char* dist_name(Dist d) {
    switch (d) {
        case Dist::gaussian: return "gaussian";
        case Dist::heavy50: return "heavy50";
        case Dist::heavy5000: return "heavy5000";
        case Dist::rmsnorm: return "rmsnorm";
    }
    return "?";
}

std::vector<uint16_t> make_source(size_t rows, Dist dist, uint32_t seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::uniform_real_distribution<float> unit(0.0f, 1.0f);
    std::vector<uint16_t> src(rows * kRowHalfs);
    std::array<float, kRowHalfs> v;
    for (size_t row = 0; row < rows; ++row) {
        for (size_t i = 0; i < v.size(); ++i) {
            float x = normal(rng);
            if ((dist == Dist::heavy50 || dist == Dist::heavy5000) && rng() % 400 == 0) {
                const float cap = dist == Dist::heavy50 ? 50.0f : 5000.0f;
                x = (5.0f + unit(rng) * (cap - 5.0f)) * (rng() & 1 ? -1.0f : 1.0f);
            }
            v[i] = x;
        }
        if (dist == Dist::heavy50 || dist == Dist::heavy5000) {
            const float cap = dist == Dist::heavy50 ? 50.0f : 5000.0f;
            v[0] = cap; v[1] = -cap;
        }
        if (dist == Dist::rmsnorm) {
            for (int part = 0; part < 2; ++part) {
                const int n = part ? 128 : 512, off = part ? 512 : 0;
                double ss = 0;
                for (int i = 0; i < n; ++i) ss += double(v[off + i]) * v[off + i];
                const float s = float(1.0 / std::sqrt(ss / n + 1e-12));
                for (int i = 0; i < n; ++i) v[off + i] *= s;
            }
        }
        for (size_t i = 0; i < v.size(); ++i) src[row * kRowHalfs + i] = half_bits(v[i]);
    }
    return src;
}

std::vector<float> lightning_scores(const std::vector<float>& keys, const std::array<float, 32 * 128>& query,
                                    const std::array<float, 32>& weights) {
    std::vector<float> scores(keys.size() / 128, 0.0f);
    for (size_t row = 0; row < scores.size(); ++row) {
        const float* k = keys.data() + row * 128;
        float score = 0.0f;
        for (int h = 0; h < 32; ++h) {
            float dot = 0.0f;
            for (int d = 0; d < 128; ++d) dot += query[h * 128 + d] * k[d];
            score += std::max(dot, 0.0f) * weights[h]; // ReLU precedes the signed index weight.
        }
        scores[row] = score;
    }
    return scores;
}

std::vector<int32_t> top512(const std::vector<float>& scores) {
    std::vector<int32_t> ids(scores.size());
    std::iota(ids.begin(), ids.end(), 0);
    std::partial_sort(ids.begin(), ids.begin() + 512, ids.end(), [&](int32_t a, int32_t b) {
        return scores[a] != scores[b] ? scores[a] > scores[b] : a < b;
    });
    ids.resize(512);
    return ids;
}

double recall512(const std::vector<float>& ref, const std::vector<float>& got) {
    const auto a = top512(ref), b = top512(got);
    std::vector<uint8_t> selected(ref.size(), 0);
    for (int32_t i : a) selected[i] = 1;
    int hits = 0;
    for (int32_t i : b) hits += selected[i];
    return hits / 512.0;
}

void accuracy_tests() {
    Rig r;
    uint64_t total_diff_bits = 0, total_packed_diff = 0;
    for (size_t rows : {size_t(8192), size_t(16384), size_t(32768)}) {
        for (Dist dist : {Dist::gaussian, Dist::heavy50, Dist::heavy5000, Dist::rmsnorm}) {
            const uint64_t before = failures;
            auto src = make_source(rows, dist, uint32_t(rows + int(dist) * 7919));
            const kv::Fp4SlabLayout l(rows);
            std::vector<uint8_t> cpu(l.total_bytes, 0);
            for (size_t row = 0; row < rows; ++row) kv::quant_row(src.data(), cpu.data(), l, row);
            auto* dsrc = r.get<hf>(src.size());
            auto* slab = r.get<uint8_t>(l.total_bytes);
            auto* dc = r.get<float>(rows * 512);
            auto* di = r.get<float>(rows * 128);
            r.q.memcpy(dsrc, src.data(), src.size() * 2).wait();
            r.q.memset(slab, 0, l.total_bytes).wait();
            kv::quant_row(r.q, dsrc, slab, l);
            kv::dequant_row(r.q, slab, l, dc, di);
            r.q.wait_and_throw();
            std::vector<uint8_t> gpu(l.total_bytes);
            std::vector<float> gc(rows * 512), gi(rows * 128);
            r.q.memcpy(gpu.data(), slab, gpu.size()).wait();
            r.q.memcpy(gc.data(), dc, gc.size() * 4).wait();
            r.q.memcpy(gi.data(), di, gi.size() * 4).wait();
            uint64_t pdiff = 0, dbits = 0, over = 0, saturated = 0;
            for (size_t i = 0; i < gpu.size(); ++i) pdiff += gpu[i] != cpu[i];
            std::vector<float> rc(rows * 512), ri(rows * 128);
            for (size_t row = 0; row < rows; ++row) {
                std::array<float, 512> cc;
                std::array<float, 128> ci;
                kv::dequant_row(cpu.data(), l, row, cc.data(), ci.data());
                for (int i = 0; i < 512; ++i) {
                    const size_t at = row * 512 + i;
                    rc[at] = kv::half_to_float(src[row * kRowHalfs + i]);
                    dbits += std::popcount(std::bit_cast<uint32_t>(cc[i]) ^ std::bit_cast<uint32_t>(gc[at]));
                    over += std::abs(rc[at]) > 2688.0f;
                    saturated += std::abs(gc[at]) == 2688.0f;
                }
                for (int i = 0; i < 128; ++i) {
                    const size_t at = row * 128 + i;
                    ri[at] = kv::half_to_float(src[row * kRowHalfs + 512 + i]);
                    dbits += std::popcount(std::bit_cast<uint32_t>(ci[i]) ^ std::bit_cast<uint32_t>(gi[at]));
                }
            }
            const Metrics cm = accuracy(rc.data(), gc.data(), rc.size());
            const Metrics im = accuracy(ri.data(), gi.data(), ri.size());
            double recalls[2] = {};
            for (int query_id = 0; query_id < 2; ++query_id) {
                std::mt19937 qr(uint32_t(rows * 13 + int(dist) * 101 + query_id));
                std::normal_distribution<float> qn(0.0f, 1.0f);
                std::array<float, 32 * 128> query;
                std::array<float, 32> weights;
                for (float& x : query) x = qn(qr);
                for (int h = 0; h < 32; ++h) weights[h] = (0.25f + float(qr() % 1000) / 1000.0f) * (h % 7 == 0 ? -1.0f : 1.0f);
                recalls[query_id] = recall512(lightning_scores(ri, query, weights), lightning_scores(gi, query, weights));
            }
            total_diff_bits += dbits; total_packed_diff += pdiff;
            check(pdiff == 0 && dbits == 0, "accuracy case is byte/bit exact vs CPU oracle");
            check(std::isfinite(cm.cos) && std::isfinite(im.cos), "accuracy metrics finite");
            std::printf("ACC rows=%zu dist=%-9s comp_cos=%.8f comp_relL2=%.6f comp_max=%.6f "
                        "idx_cos=%.8f idx_relL2=%.6f idx_max=%.6f recall=%.5f/%.5f over2688=%llu sat2688=%llu diff_bits=%llu packed_diff=%llu %s\n",
                        rows, dist_name(dist), cm.cos, cm.rel_l2, cm.max_abs, im.cos, im.rel_l2, im.max_abs,
                        recalls[0], recalls[1], (unsigned long long)over, (unsigned long long)saturated,
                        (unsigned long long)dbits, (unsigned long long)pdiff, failures == before ? "PASS" : "FAIL");
            std::fflush(stdout);
        }
    }
    check(total_diff_bits == 0 && total_packed_diff == 0, "all accuracy cases CPU/GPU exact");
    std::printf("W31_ACCURACY %s total_diff_bits=%llu total_packed_diff=%llu checks=%llu failures=%llu\n",
                failures ? "FAIL" : "PASS", (unsigned long long)total_diff_bits, (unsigned long long)total_packed_diff,
                (unsigned long long)checks, (unsigned long long)failures);
}

// FP16 comparison kernels deliberately have the same dequant/reduction structure as FP4.
template<bool Idx, bool Materialize>
struct DequantFp16Kernel {
    const hf* src;
    float* out;
    size_t rows, idx_offset;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kv::grf128(); }
    void operator()(sycl::item<1> it) const SYCL_ESIMD_KERNEL {
        if constexpr (!Idx) {
            const size_t row = it.get_id(0);
            float total = 0.0f;
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                const auto h = es::block_load<hf, 64>(src + row * 512 + b * 64, kAlign16);
                const es::simd<float, 64> x(h);
                if constexpr (Materialize) es::block_store<float, 64>(out + row * 512 + b * 64, x);
                else total += es::reduce<float>(x, std::plus<>{});
            }
            if constexpr (!Materialize) out[row] = total;
        } else {
            const size_t row = it.get_id(0);
            const hf* base = reinterpret_cast<const hf*>(reinterpret_cast<const uint8_t*>(src) + idx_offset);
            float total = 0.0f;
#pragma unroll
            for (int b = 0; b < 2; ++b) {
                const auto h = es::block_load<hf, 64>(base + row * 128 + b * 64, kAlign16);
                const es::simd<float, 64> x(h);
                if constexpr (Materialize) es::block_store<float, 64>(out + row * 128 + b * 64, x);
                else total += es::reduce<float>(x, std::plus<>{});
            }
            if constexpr (!Materialize) out[row] = total;
        }
    }
};

struct CommitFp16Kernel {
    const hf* src;
    uint8_t* dst;
    size_t idx_offset;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return kv::grf128(); }
    void operator()(sycl::item<1> it) const SYCL_ESIMD_KERNEL {
        const size_t row = it.get_id(0);
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const auto x = es::block_load<hf, 64>(src + row * kRowHalfs + b * 64, kAlign16);
            es::block_store<hf, 64>(reinterpret_cast<hf*>(dst) + row * 512 + b * 64, x, kAlign16);
        }
#pragma unroll
        for (int b = 0; b < 2; ++b) {
            const auto x = es::block_load<hf, 64>(src + row * kRowHalfs + 512 + b * 64, kAlign16);
            es::block_store<hf, 64>(reinterpret_cast<hf*>(dst + idx_offset) + row * 128 + b * 64, x, kAlign16);
        }
    }
};

struct FlushReadKernel {
    const uint32_t* data;
    uint32_t* sink;
    size_t words;
    void operator()(sycl::item<1> it) const SYCL_ESIMD_KERNEL {
        uint32_t sum = 0;
        for (size_t j = it.get_id(0); j < words / 16; j += 4096) sum += data[j * 16];
        if (sum == 0x12345678u) *sink = sum;
    }
};

void bandwidth_tests(int rounds) {
    Rig r;
    constexpr size_t rows = 32768;
    constexpr size_t flush_bytes = size_t(96) << 20, flush_words = flush_bytes / 4;
    auto src = make_source(rows, Dist::gaussian, 0x31415926u);
    const kv::Fp4SlabLayout l(rows);
    const size_t f16_idx_offset = kv::align64(rows * 1024), f16_bytes = f16_idx_offset + rows * 256;
    auto* dsrc = r.get<hf>(src.size());
    auto* slab = r.get<uint8_t>(l.total_bytes);
    auto* f16 = r.get<uint8_t>(f16_bytes);
    auto* rc = r.get<float>(rows * 32);
    auto* ri = r.get<float>(rows * 4);
    auto* flush = r.get<uint32_t>(flush_words);
    auto* sink = r.get<uint32_t>(16);
    r.q.memcpy(dsrc, src.data(), src.size() * 2).wait();
    r.q.memset(flush, 0, flush_bytes).wait();
    kv::quant_row(r.q, dsrc, slab, l);
    r.q.parallel_for(sycl::range<1>(rows), CommitFp16Kernel{dsrc, f16, f16_idx_offset}).wait();
    const auto timed = [&](const auto& fn) {
        r.q.parallel_for(sycl::range<1>(4096), FlushReadKernel{flush, sink, flush_words}).wait();
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        r.q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    };
    const auto fp4_idx = [&] { r.q.parallel_for(sycl::range<1>(rows), kv::DequantFp4IdxKernel<false>{slab, ri, l}); };
    const auto f16_idx = [&] { r.q.parallel_for(sycl::range<1>(rows), DequantFp16Kernel<true, false>{reinterpret_cast<hf*>(f16), ri, rows, f16_idx_offset}); };
    const auto fp4_comp = [&] { r.q.parallel_for(sycl::range<1>(rows), kv::DequantFp4CompKernel<false>{slab, rc, l}); };
    const auto f16_comp = [&] { r.q.parallel_for(sycl::range<1>(rows), DequantFp16Kernel<false, false>{reinterpret_cast<hf*>(f16), rc, rows, f16_idx_offset}); };
    const auto fp4_commit = [&] { kv::quant_row(r.q, dsrc, slab, l); };
    const auto f16_commit = [&] { r.q.parallel_for(sycl::range<1>(rows), CommitFp16Kernel{dsrc, f16, f16_idx_offset}); };
    struct Case { const char* name; double bytes16, bytes4; };
    const std::array<Case, 3> cases{{{"index_k read+dequant", 256.0, 68.0},
                                    {"compress_kv read+dequant", 1024.0, 288.0},
                                    {"commit_source quant+write", 1280.0, 356.0}}};
    for (int c = 0; c < 3; ++c) {
        std::vector<double> a, b;
        std::function<void()> run16, run4;
        if (c == 0) { run16 = f16_idx; run4 = fp4_idx; }
        else if (c == 1) { run16 = f16_comp; run4 = fp4_comp; }
        else { run16 = f16_commit; run4 = fp4_commit; }
        for (int k = 0; k < 2; ++k) { timed(run16); timed(run4); timed(run4); timed(run16); }
        for (int k = 0; k < rounds; ++k) {
            a.push_back(timed(run16)); b.push_back(timed(run4));
            b.push_back(timed(run4)); a.push_back(timed(run16));
        }
        const double ma = median(a), mb = median(b);
        std::printf("ABBA %-27s fp16_us=%9.3f fp4_us=%9.3f speedup=%7.3fx fp16_GBs=%8.2f fp4_GBs=%8.2f payload_cut=%.3fx samples=%zu/%zu\n",
                    cases[c].name, ma, mb, ma / mb, rows * cases[c].bytes16 / (ma * 1000.0),
                    rows * cases[c].bytes4 / (mb * 1000.0), cases[c].bytes16 / cases[c].bytes4, a.size(), b.size());
        check(ma > 0 && mb > 0, "ABBA timing positive");
        const double required = c == 0 ? 2.0 : (c == 1 ? 1.8 : 1.2);
        check(ma / mb >= required, "ABBA FP4 speedup meets its required roof");
        std::fflush(stdout);
    }
    std::printf("W31_ABBA DONE rows=%zu flush_MiB=%zu rounds=%d\n", rows, flush_bytes >> 20, rounds);
}
} // namespace

int main(int argc, char** argv) try {
    const std::string mode = argc > 1 ? argv[1] : "all";
    const int rounds = argc > 2 ? std::max(1, std::atoi(argv[2])) : 7;
    if (mode != "all" && mode != "host" && mode != "exhaustive" && mode != "accuracy" && mode != "abba")
        throw std::invalid_argument("mode must be all/host/exhaustive/accuracy/abba");
    host_tests();
    if (mode == "all" || mode == "exhaustive") exhaustive_tests();
    if (mode == "all" || mode == "accuracy") accuracy_tests();
    if (mode == "all" || mode == "abba") bandwidth_tests(rounds);
    std::printf("GPU_W31_DSV41_KV_FP4 %s checks=%llu failures=%llu\n", failures ? "FAIL" : "PASS",
                (unsigned long long)checks, (unsigned long long)failures);
    return failures != 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "EXC %s\n", e.what());
    return 2;
}
#endif
