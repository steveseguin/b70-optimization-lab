// Wave-31 KV FP4 readers / commit / tree / wide / H64 standalone GPU gate.
// Card 4 ONLY (PCI a3:00 is checked inside the queue constructor).
//
// NO deepseek41_graph.hpp umbrella include. Direct kernel headers only.
//
// Build (from repo root; target: < 45 s compile, single TU, no umbrella header):
//   icpx -std=c++20 -O2 -fsycl -fp-model=precise -ffp-contract=off \
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//     -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders \
//     -Iarcane/include/kernels/attention -Iarcane/include/kernels/quant \
//     -Iarcane/include/kernels/dpas -Iarcane/include/kernels/moe \
//     -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/sampling \
//     -Iarcane/src/models \
//     arcane/tests/test_w31_dsv41_kv_fp4_attn_gpu.cpp -o /tmp/test_w31_dsv41_kv_fp4_attn_gpu
//
// Run:
//   ONEAPI_DEVICE_SELECTOR=level_zero:4 /tmp/test_w31_dsv41_kv_fp4_attn_gpu
//
// Prints W31_KV_FP4_ATTN_GPU PASS ... on success and exits 0; FAIL / non-zero otherwise.

#include "xe2_dsv41_kv_fp4.hpp"
#include "xe2_dsv41_attn.hpp"
#include "xe2_dsv41_tree_attn.hpp"
#include "xe2_dsv41_mla_dpas.hpp"
#include "xe2_dsv41_wide_attn.hpp"
#include "deepseek41_mla_int8_fast.hpp"

#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
#include <cstdio>
int main() {
    std::puts("SKIPPED: W31_KV_FP4_ATTN_GPU needs an Xe2 (BMG) SYCL GPU build");
    return 0;
}
#else

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <initializer_list>
#include <limits>
#include <new>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace at = b70::dsv41_attn;
namespace kv = b70::dsv41_kv_fp4;
namespace mf = b70::dsv41_mla_fast;
using hf = sycl::half;

static_assert(sizeof(hf) == 2, "sycl::half must be 2 bytes");

namespace {

size_t g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::printf("FAIL %s\n", what.c_str());
        std::fflush(stdout);
    }
}

uint16_t hbits(hf h) {
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

hf hfrom(float x) { return hf(x); }

uint16_t f2hbits(float x) { return hbits(hfrom(x)); }

struct Rig {
    sycl::queue q;
    std::vector<void*> mem;
    Rig()
        : q(sycl::gpu_selector_v, sycl::property_list{sycl::property::queue::in_order{}}) {
        const auto pci = q.get_device().get_info<sycl::ext::intel::info::device::pci_address>();
        if (pci.find("a3:00") == std::string::npos) throw std::runtime_error("Card 4 (PCI a3:00) only, got PCI " + pci);
        std::printf("W31_KV_FP4_ATTN_GPU device: %s PCI %s\n",
                    q.get_device().get_info<sycl::info::device::name>().c_str(), pci.c_str());
    }
    template <class T>
    T* get(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(256, n, q);
        if (!p) throw std::bad_alloc();
        mem.push_back(static_cast<void*>(p));
        return p;
    }
    ~Rig() {
        try {
            q.wait();
            for (void* p : mem) sycl::free(p, q);
        } catch (...) {
        }
    }
};

struct CompCache {
    at::CompressedSourceCache c;
    sycl::queue* q = nullptr;
    CompCache(sycl::queue& q_, int ratio, int max_ctx, bool fp4) : q(&q_) { c.init(q_, ratio, max_ctx, fp4); }
    ~CompCache() { c.free(*q); }
    CompCache(const CompCache&) = delete;
    CompCache& operator=(const CompCache&) = delete;
};

struct WinCache {
    at::RawWindowCache w;
    sycl::queue* q = nullptr;
    explicit WinCache(sycl::queue& q_) : q(&q_) { w.init(q_); }
    ~WinCache() { w.free(*q); }
    WinCache(const WinCache&) = delete;
    WinCache& operator=(const WinCache&) = delete;
};

struct SplitKBuf {
    at::MlaSplitKScratch s;
    sycl::queue* q = nullptr;
    explicit SplitKBuf(sycl::queue& q_) : q(&q_) { s.allocate(q_); }
    ~SplitKBuf() { s.free(*q); }
};

// Deterministic, row-invariant index-key projection for commit / tree stage.
struct IdxKProj {
    sycl::queue* q = nullptr;
    void operator()(const float* x, float* y, int n) const {
        q->parallel_for(sycl::range<2>(static_cast<size_t>(n), 128), [=](sycl::id<2> id) {
            const size_t r = id[0], k = id[1];
            float acc = 0.0f;
            for (int d = 0; d < 512; ++d) {
                const float w = static_cast<float>(int((d * 131 + static_cast<int>(k) * 977) & 255) - 128) * 0.00390625f;
                acc += x[r * 512 + d] * w;
            }
            y[r * 128 + k] = acc;
        });
    }
};

std::vector<float> rand_floats(size_t n, uint32_t seed, float stddev, float mean = 0.0f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(mean, stddev);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<hf> rand_halfs(size_t n, uint32_t seed, float stddev = 1.0f) {
    auto f = rand_floats(n, seed, stddev);
    std::vector<hf> out(n);
    for (size_t i = 0; i < n; ++i) out[i] = hfrom(f[i]);
    return out;
}

std::vector<float> to_floats(const std::vector<hf>& v) {
    std::vector<float> o(v.size());
    for (size_t i = 0; i < v.size(); ++i) o[i] = static_cast<float>(v[i]);
    return o;
}

double rel_l2(const std::vector<float>& a, const std::vector<float>& b) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double d = static_cast<double>(a[i]) - static_cast<double>(b[i]);
        num += d * d;
        den += static_cast<double>(a[i]) * static_cast<double>(a[i]);
    }
    return std::sqrt(num / std::max(den, 1e-30));
}

double cos_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na += static_cast<double>(a[i]) * a[i];
        nb += static_cast<double>(b[i]) * b[i];
    }
    if (na <= 0.0 || nb <= 0.0) return 0.0;
    return dot / std::sqrt(na * nb);
}

uint64_t bit_diffs_f32(const std::vector<float>& a, const std::vector<float>& b) {
    uint64_t n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (std::bit_cast<uint32_t>(a[i]) != std::bit_cast<uint32_t>(b[i])) ++n;
    return n;
}

uint64_t bit_diffs_hf(const std::vector<hf>& a, const std::vector<hf>& b) {
    uint64_t n = 0;
    for (size_t i = 0; i < a.size(); ++i)
        if (hbits(a[i]) != hbits(b[i])) ++n;
    return n;
}

bool all_finite(const std::vector<float>& v) {
    for (float x : v)
        if (!std::isfinite(x)) return false;
    return true;
}

template <class T>
std::vector<T> read_dev(sycl::queue& q, const T* p, size_t n) {
    std::vector<T> h(n);
    q.memcpy(h.data(), p, n * sizeof(T)).wait();
    return h;
}

template <class T>
void write_dev(sycl::queue& q, T* dst, const std::vector<T>& src) {
    q.memcpy(dst, src.data(), src.size() * sizeof(T)).wait();
}

// Dequantize FP4 slab rows on CPU into exact FP16 values (what the DPAS readers produce in registers).
std::vector<hf> slab_to_hf_rows(const uint8_t* slab, size_t slab_rows, size_t rows) {
    const kv::Fp4SlabLayout l(slab_rows);
    std::vector<hf> out(rows * at::kCompRowHalfs);
    std::array<float, 512> comp{};
    std::array<float, 128> idx{};
    for (size_t r = 0; r < rows; ++r) {
        kv::dequant_row(slab, l, r, comp.data(), idx.data());
        for (int d = 0; d < 512; ++d) out[r * at::kCompRowHalfs + d] = hfrom(comp[d]);
        for (int d = 0; d < 128; ++d) out[r * at::kCompRowHalfs + 512 + d] = hfrom(idx[d]);
    }
    return out;
}

std::vector<uint16_t> f16_rows_as_u16(const std::vector<hf>& rows) {
    std::vector<uint16_t> u(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) u[i] = hbits(rows[i]);
    return u;
}

// Sorted top-K (descending score, ascending id on ties) and set overlap.
std::vector<int> topk_ids(const float* scores, const int* row_id, int count, int k, int n_comp_id) {
    std::vector<std::pair<float, int>> v;
    v.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) {
        if (!std::isfinite(scores[i])) continue;
        const int id = row_id ? row_id[i] : i;
        if (id == n_comp_id) continue;
        v.emplace_back(scores[i], id);
    }
    const size_t want = std::min(static_cast<size_t>(k), v.size());
    std::partial_sort(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(want), v.end(),
                      [](const auto& a, const auto& b) { return a.first != b.first ? a.first > b.first : a.second < b.second; });
    std::vector<int> out(want);
    for (size_t i = 0; i < want; ++i) out[i] = v[i].second;
    std::sort(out.begin(), out.end());
    return out;
}

size_t set_overlap(const std::vector<int>& a, const std::vector<int>& b) {
    size_t i = 0, j = 0, hit = 0;
    while (i < a.size() && j < b.size()) {
        if (a[i] == b[j]) { ++i; ++j; ++hit; }
        else if (a[i] < b[j]) ++i;
        else ++j;
    }
    return hit;
}

// Compare FP4 slab plane bytes for rows [r0, r1) against a CPU reference slab of the same layout.
uint64_t slab_plane_byte_diffs(const uint8_t* got, const uint8_t* ref, size_t slab_rows, size_t r0, size_t r1) {
    const kv::Fp4SlabLayout l(slab_rows);
    const std::array<std::pair<size_t, size_t>, 4> planes{{
        {l.comp_data_offset, kv::kCompDataBytes},
        {l.comp_scale_offset, kv::kCompScaleBytes},
        {l.idx_data_offset, kv::kIdxDataBytes},
        {l.idx_scale_offset, kv::kIdxScaleBytes},
    }};
    uint64_t diff = 0;
    for (const auto& p : planes) {
        const size_t begin = p.first + r0 * p.second;
        const size_t bytes = (r1 - r0) * p.second;
        for (size_t b = 0; b < bytes; ++b)
            if (got[begin + b] != ref[begin + b]) ++diff;
    }
    return diff;
}

// ---------------------------------------------------------------------------------------------
// 1. FP4 commit_compressed_source vs CPU quant_row oracle (diff_bits=0)
// 8. Default FP16 regression (is_fp4 == false, diff_bits=0)
// 7. clear_rows_from (clear_restore_tail plane clear) 4-plane bounds & sentinels
// ---------------------------------------------------------------------------------------------
void test_commit_and_fp16_and_bounds(Rig& r) {
    sycl::queue& q = r.q;
    IdxKProj proj{&q};
    const float eps = 1e-6f;
    auto* comp_norm = r.get<float>(512);
    auto* ik_norm = r.get<float>(128);
    write_dev(q, comp_norm, rand_floats(512, 101, 0.15f, 1.0f));
    write_dev(q, ik_norm, rand_floats(128, 102, 0.15f, 1.0f));

    for (int ratio : {1, 2}) {
        const int max_ctx = ratio == 2 ? 8192 : 4096;
        const int max_rows = max_ctx / ratio;
        CompCache c4(q, ratio, max_ctx, true), c16(q, ratio, max_ctx, false);
        check(c4.c.is_fp4 && c4.c.fp4_slab != nullptr && c4.c.rows_f16 == nullptr,
              "FP4 CompressedSourceCache uses fp4_slab and null rows_f16");
        check(!c16.c.is_fp4 && c16.c.rows_f16 != nullptr && c16.c.fp4_slab == nullptr,
              "default CompressedSourceCache keeps FP16 rows_f16 and is_fp4=false");
        check(c4.c.vram_bytes < c16.c.vram_bytes, "FP4 slab smaller than FP16 cache");

        auto* sc4 = r.get<float>(256 * 512);
        auto* sik4 = r.get<float>(256 * 128);
        auto* sp4 = r.get<int32_t>(256);
        auto* sc16 = r.get<float>(256 * 512);
        auto* sik16 = r.get<float>(256 * 128);
        auto* sp16 = r.get<int32_t>(256);

        const int pos_list[3] = {0, 65, 95};
        const int m_list[3] = {65, 30, 34};   // consecutive tokens 0..128 (odd end -> live pending pair for ratio 2)
        for (int step = 0; step < 3; ++step) {
            const int p0 = pos_list[step];
            const int m = m_list[step];
            auto skv = rand_floats(static_cast<size_t>(m) * 512, 1000u + static_cast<uint32_t>(p0) * 7u + static_cast<uint32_t>(ratio), 1.0f);
            auto sgate = rand_floats(static_cast<size_t>(m) * 512, 2000u + static_cast<uint32_t>(p0) * 11u + static_cast<uint32_t>(ratio), 1.0f);
            auto* dskv = r.get<float>(skv.size());
            auto* dsg = r.get<float>(sgate.size());
            write_dev(q, dskv, skv);
            write_dev(q, dsg, sgate);
            const auto r4 = at::commit_compressed_source(q, c4.c, dskv, dsg, comp_norm, ik_norm, p0, m, eps,
                                                         sc4, sik4, sp4, proj);
            const auto r16 = at::commit_compressed_source(q, c16.c, dskv, dsg, comp_norm, ik_norm, p0, m, eps,
                                                          sc16, sik16, sp16, proj);
            check(r4.first_row == r16.first_row && r4.num_rows == r16.num_rows,
                  "FP4 and FP16 commit_compressed_source return identical CommitRange");
        }
        q.wait();

        const int end_tok = 129;
        const size_t live_rows = static_cast<size_t>(end_tok / ratio);
        auto gpu4 = read_dev(q, c4.c.fp4_slab, c4.c.fp4_layout.total_bytes);
        auto gpu16 = read_dev(q, c16.c.rows_f16, static_cast<size_t>(max_rows) * at::kCompRowHalfs);

        // FP16 default path: host re-pack of GPU FP16 result is the baseline; also run single-chunk fresh caches
        // to check host-built sycl::half rows vs rows_f16 with diff_bits = 0.
        {
            CompCache s4(q, ratio, max_ctx, true), s16(q, ratio, max_ctx, false);
            const int m = ratio == 2 ? 128 : 96;
            auto skv = rand_floats(static_cast<size_t>(m) * 512, 3001u + static_cast<uint32_t>(ratio), 1.0f);
            auto sgate = rand_floats(static_cast<size_t>(m) * 512, 4001u + static_cast<uint32_t>(ratio), 1.0f);
            auto* dskv = r.get<float>(skv.size());
            auto* dsg = r.get<float>(sgate.size());
            auto* hsc = r.get<float>(static_cast<size_t>(m / ratio) * 512);
            auto* hsik = r.get<float>(static_cast<size_t>(m / ratio) * 128);
            auto* hsp = r.get<int32_t>(static_cast<size_t>(m / ratio));
            write_dev(q, dskv, skv);
            write_dev(q, dsg, sgate);
            const auto rr16 = at::commit_compressed_source(q, s16.c, dskv, dsg, comp_norm, ik_norm, 0, m, eps,
                                                           hsc, hsik, hsp, proj);
            const auto rr4 = at::commit_compressed_source(q, s4.c, dskv, dsg, comp_norm, ik_norm, 0, m, eps,
                                                          sc4, sik4, sp4, proj);
            q.wait();
            check(rr16.num_rows == rr4.num_rows && rr16.num_rows > 0, "single-chunk commit produced rows");
            const size_t nr = static_cast<size_t>(rr16.num_rows);
            auto h_comp = read_dev(q, hsc, nr * 512);
            auto h_ik = read_dev(q, hsik, nr * 128);
            auto h_sc4 = read_dev(q, sc4, nr * 512);
            auto h_sik4 = read_dev(q, sik4, nr * 128);
            check(bit_diffs_f32(h_comp, h_sc4) == 0 && bit_diffs_f32(h_ik, h_sik4) == 0,
                  "FP16 vs FP4 commit scratch FP32 rows bit-identical");

            std::vector<uint16_t> src_u16(nr * at::kCompRowHalfs);
            std::vector<hf> host_f16_rows(nr * at::kCompRowHalfs);
            for (size_t b = 0; b < nr; ++b) {
                for (int d = 0; d < 512; ++d) {
                    host_f16_rows[b * 640 + d] = hfrom(h_comp[b * 512 + d]);
                    src_u16[b * 640 + d] = f2hbits(h_comp[b * 512 + d]);
                }
                for (int d = 0; d < 128; ++d) {
                    host_f16_rows[b * 640 + 512 + d] = hfrom(h_ik[b * 128 + d]);
                    src_u16[b * 640 + 512 + d] = f2hbits(h_ik[b * 128 + d]);
                }
            }
            auto dev_f16_rows = read_dev(q, s16.c.rows_f16, nr * 640);
            const uint64_t fp16_diff_bits = bit_diffs_hf(host_f16_rows, dev_f16_rows);
            float fp16_max_abs = 0.0f;
            for (size_t i = 0; i < host_f16_rows.size(); ++i)
                fp16_max_abs = std::max(fp16_max_abs, std::fabs(float(host_f16_rows[i]) - float(dev_f16_rows[i])));
            check(fp16_max_abs <= 1e-3f, "FP16 baseline rows_f16 max_abs <= 1e-3 vs host FP16 row oracle");

            // CPU quant_row oracle on the exact FP16 row bits.
            std::vector<uint8_t> cpu_slab(kv::Fp4SlabLayout(static_cast<size_t>(max_rows)).total_bytes, 0);
            for (size_t row = 0; row < nr; ++row)
                kv::quant_row(src_u16.data(), cpu_slab.data(), s4.c.fp4_layout, row);
            auto slab_gpu = read_dev(q, s4.c.fp4_slab, s4.c.fp4_layout.total_bytes);
            const uint64_t packed_diff = slab_plane_byte_diffs(slab_gpu.data(), cpu_slab.data(), static_cast<size_t>(max_rows), 0, nr);
            check(packed_diff == 0, "FP4 commit 4 planes byte-identical to CPU quant_row");

            uint64_t deq_diff_bits = 0;
            for (size_t row = 0; row < nr; ++row) {
                std::array<float, 512> cc{}, gc{};
                std::array<float, 128> ci{}, gi{};
                kv::dequant_row(cpu_slab.data(), s4.c.fp4_layout, row, cc.data(), ci.data());
                kv::dequant_row(slab_gpu.data(), s4.c.fp4_layout, row, gc.data(), gi.data());
                for (int i = 0; i < 512; ++i)
                    deq_diff_bits += std::popcount(std::bit_cast<uint32_t>(cc[i]) ^ std::bit_cast<uint32_t>(gc[i]));
                for (int i = 0; i < 128; ++i)
                    deq_diff_bits += std::popcount(std::bit_cast<uint32_t>(ci[i]) ^ std::bit_cast<uint32_t>(gi[i]));
            }
            check(deq_diff_bits == 0, "FP4 commit dequant diff_bits=0 vs CPU quant_row oracle");

            // FP4 GPU dequant->FP16 matches CPU quant_row dequant->FP16 bit-for-bit, and agrees with FP16 rows.
            auto deq_hf = slab_to_hf_rows(slab_gpu.data(), static_cast<size_t>(max_rows), nr);
            auto cpu_deq_hf = slab_to_hf_rows(cpu_slab.data(), static_cast<size_t>(max_rows), nr);
            const double deq_cos = cos_sim(to_floats(deq_hf), to_floats(dev_f16_rows));
            check(bit_diffs_hf(deq_hf, cpu_deq_hf) == 0 && deq_cos >= 0.99,
                  "FP4 slab dequant->FP16 matches CPU oracle and cos >= 0.99 vs FP16 rows");
            std::printf("[w31] commit ratio=%d live_rows=%zu fp16_diff_bits=%llu packed_diff=%llu deq_diff_bits=%llu\n",
                        ratio, nr, static_cast<unsigned long long>(fp16_diff_bits),
                        static_cast<unsigned long long>(packed_diff), static_cast<unsigned long long>(deq_diff_bits));
        }

        // Multi-chunk live slab matches CPU quant_row of FP16 cache rows and has cos >= 0.99 vs FP16; pending pair identical.
        {
            std::vector<hf> m16(gpu16.begin(), gpu16.begin() + static_cast<std::ptrdiff_t>(live_rows * 640));
            std::vector<uint16_t> m16_u16 = f16_rows_as_u16(m16);
            std::vector<uint8_t> cpu_multi(c4.c.fp4_layout.total_bytes, 0);
            for (size_t row = 0; row < live_rows; ++row)
                kv::quant_row(m16_u16.data(), cpu_multi.data(), c4.c.fp4_layout, row);
            auto multi_deq_hf = slab_to_hf_rows(gpu4.data(), static_cast<size_t>(max_rows), live_rows);
            auto cpu_multi_deq_hf = slab_to_hf_rows(cpu_multi.data(), static_cast<size_t>(max_rows), live_rows);
            const double multi_cos = cos_sim(to_floats(multi_deq_hf), to_floats(m16));
            check(bit_diffs_hf(multi_deq_hf, cpu_multi_deq_hf) == 0 && multi_cos >= 0.99,
                  "multi-chunk FP4 slab dequant->FP16 matches CPU quant_row oracle and cos >= 0.99 vs FP16 cache");
            if (ratio == 2) {
                auto pk4 = read_dev(q, c4.c.pending_kv, 512);
                auto pk16 = read_dev(q, c16.c.pending_kv, 512);
                auto pg4 = read_dev(q, c4.c.pending_gate, 512);
                auto pg16 = read_dev(q, c16.c.pending_gate, 512);
                check(bit_diffs_f32(pk4, pk16) == 0 && bit_diffs_f32(pg4, pg16) == 0,
                      "multi-chunk odd-end pending_kv / pending_gate bit-identical");
            }
        }

        // 7. clear_rows_from (the plane body of clear_restore_tail) with 0xA5 sentinels everywhere.
        {
            const size_t guard = 512;
            const size_t rows_sz = static_cast<size_t>(max_rows);
            const size_t total = c4.c.fp4_layout.total_bytes;
            std::vector<uint8_t> raw(total + guard, 0xA5u);
            // Build a full reference slab of random live rows in rows [0, live_rows).
            auto rnd = rand_halfs(rows_sz * at::kCompRowHalfs, 7777u + static_cast<uint32_t>(ratio), 1.5f);
            std::vector<uint16_t> src = f16_rows_as_u16(rnd);
            std::vector<uint8_t> cpu_full(total, 0);
            for (size_t row = 0; row < live_rows; ++row)
                kv::quant_row(src.data(), cpu_full.data(), c4.c.fp4_layout, row);

            uint8_t* dbuf = r.get<uint8_t>(total + guard);
            write_dev(q, dbuf, raw);
            const kv::Fp4SlabLayout& l = c4.c.fp4_layout;
            q.memcpy(dbuf + l.comp_data_offset, cpu_full.data() + l.comp_data_offset, live_rows * kv::kCompDataBytes);
            q.memcpy(dbuf + l.comp_scale_offset, cpu_full.data() + l.comp_scale_offset, live_rows * kv::kCompScaleBytes);
            q.memcpy(dbuf + l.idx_data_offset, cpu_full.data() + l.idx_data_offset, live_rows * kv::kIdxDataBytes);
            q.memcpy(dbuf + l.idx_scale_offset, cpu_full.data() + l.idx_scale_offset, live_rows * kv::kIdxScaleBytes).wait();

            at::CompressedSourceCache manual;
            manual.ratio = ratio;
            manual.max_rows = max_rows;
            manual.is_fp4 = true;
            manual.fp4_slab = dbuf;
            manual.fp4_layout = l;

            // Zero bytes cleared and exact range.
            const size_t cleared = manual.clear_rows_from(q, live_rows);
            q.wait();
            check(cleared == (rows_sz - live_rows) * size_t(kv::kFp4RowBytes),
                  "clear_rows_from returns sum of 4 plane tail byte counts");

            std::vector<uint8_t> after(total + guard, 0);
            q.memcpy(after.data(), dbuf, total + guard).wait();

            bool live_kept = true, tail_zero = true, pads_kept = true, guard_kept = true;
            auto in_live = [&](size_t off) {
                return (off >= l.comp_data_offset && off < l.comp_data_offset + live_rows * kv::kCompDataBytes) ||
                       (off >= l.comp_scale_offset && off < l.comp_scale_offset + live_rows * kv::kCompScaleBytes) ||
                       (off >= l.idx_data_offset && off < l.idx_data_offset + live_rows * kv::kIdxDataBytes) ||
                       (off >= l.idx_scale_offset && off < l.idx_scale_offset + live_rows * kv::kIdxScaleBytes);
            };
            auto in_plane = [&](size_t off) {
                return (off >= l.comp_data_offset && off < l.comp_data_offset + rows_sz * kv::kCompDataBytes) ||
                       (off >= l.comp_scale_offset && off < l.comp_scale_offset + rows_sz * kv::kCompScaleBytes) ||
                       (off >= l.idx_data_offset && off < l.idx_data_offset + rows_sz * kv::kIdxDataBytes) ||
                       (off >= l.idx_scale_offset && off < l.idx_scale_offset + rows_sz * kv::kIdxScaleBytes);
            };
            for (size_t b = 0; b < total + guard; ++b) {
                if (b >= total) {
                    if (after[b] != 0xA5u) guard_kept = false;
                } else if (in_live(b)) {
                    if (after[b] != cpu_full[b]) live_kept = false;
                } else if (in_plane(b)) {
                    if (after[b] != 0) tail_zero = false;
                } else if (after[b] != 0xA5u) {
                    pads_kept = false;
                }
            }
            check(live_kept, "clear_rows_from leaves live rows [0, live_rows) untouched in all 4 planes");
            check(tail_zero, "clear_rows_from zeroes unwritten tail of all 4 planes");
            check(pads_kept, "clear_rows_from never overwrites inter-plane or tail padding sentinels");
            check(guard_kept, "clear_rows_from never writes past slab total_bytes guard");

            // clear_restore_tail semantics on ratio 2 with even pos (pending zeroed) and live_rows = 0 clear-all.
            const size_t cleared_all = manual.clear_rows_from(q, 0);
            q.wait();
            check(cleared_all == rows_sz * size_t(kv::kFp4RowBytes), "clear_rows_from(0) clears every plane row");
            std::printf("[w31] bounds ratio=%d live_rows=%zu cleared_bytes=%zu sentinels_ok=%d\n",
                        ratio, live_rows, cleared, (live_kept && tail_zero && pads_kept && guard_kept) ? 1 : 0);
        }

        // Non-64-multiple row count (rows = 123) has real inter-plane padding gaps between planes.
        {
            const kv::Fp4SlabLayout pl(123);
            const size_t guard = 256;
            std::vector<uint8_t> raw(pl.total_bytes + guard, 0x5Au);
            auto* dbuf = r.get<uint8_t>(pl.total_bytes + guard);
            write_dev(q, dbuf, raw);
            at::CompressedSourceCache m;
            m.ratio = ratio;
            m.max_rows = 123;
            m.is_fp4 = true;
            m.fp4_slab = dbuf;
            m.fp4_layout = pl;
            const size_t cleared123 = m.clear_rows_from(q, 50);
            q.wait();
            auto after123 = read_dev(q, dbuf, pl.total_bytes + guard);
            bool pad_gap_kept = true, plane_tail_ok = true, live123_kept = true;
            auto in_p = [&](size_t off, size_t plane_off, size_t stride, size_t first_row, size_t n) {
                return off >= plane_off + first_row * stride && off < plane_off + (first_row + n) * stride;
            };
            for (size_t b = 0; b < after123.size(); ++b) {
                if (b >= pl.total_bytes) { if (after123[b] != 0x5A) pad_gap_kept = false; }
                else if (in_p(b, pl.comp_data_offset, kv::kCompDataBytes, 0, 50) ||
                         in_p(b, pl.comp_scale_offset, kv::kCompScaleBytes, 0, 50) ||
                         in_p(b, pl.idx_data_offset, kv::kIdxDataBytes, 0, 50) ||
                         in_p(b, pl.idx_scale_offset, kv::kIdxScaleBytes, 0, 50)) {
                    if (after123[b] != 0x5A) live123_kept = false;
                } else if (in_p(b, pl.comp_data_offset, kv::kCompDataBytes, 50, 73) ||
                           in_p(b, pl.comp_scale_offset, kv::kCompScaleBytes, 50, 73) ||
                           in_p(b, pl.idx_data_offset, kv::kIdxDataBytes, 50, 73) ||
                           in_p(b, pl.idx_scale_offset, kv::kIdxScaleBytes, 50, 73)) {
                    if (after123[b] != 0) plane_tail_ok = false;
                } else if (after123[b] != 0x5A) pad_gap_kept = false;
            }
            check(cleared123 == 73u * size_t(kv::kFp4RowBytes) && pad_gap_kept && plane_tail_ok && live123_kept,
                  "clear_rows_from preserves non-aligned inter-plane padding gaps (rows=123)");
        }
    }
}

// ---------------------------------------------------------------------------------------------
// 2. TopkDpasBatchScorer (plain + W30E restricted bitmap) on FP4 index_k (64+4 B) vs FP4-dequant FP16 oracle
// ---------------------------------------------------------------------------------------------
void test_topk_fp4(Rig& r) {
    sycl::queue& q = r.q;
    constexpr int N = 2048, BATCH = 16, STRIDE = 4096, COUNT = N;
    const kv::Fp4SlabLayout l(N);
    auto comp_src = rand_floats(size_t(N) * 512, 6101, 1.5f);
    auto idx_src = rand_floats(size_t(N) * 128, 6201, 1.0f);
    std::vector<uint16_t> src_u16(size_t(N) * 640);
    for (size_t row = 0; row < size_t(N); ++row) {
        for (int d = 0; d < 512; ++d) src_u16[row * 640 + d] = f2hbits(comp_src[row * 512 + d]);
        for (int d = 0; d < 128; ++d) src_u16[row * 640 + 512 + d] = f2hbits(idx_src[row * 128 + d]);
    }
    std::vector<uint8_t> cpu_slab(l.total_bytes, 0);
    for (size_t row = 0; row < size_t(N); ++row) kv::quant_row(src_u16.data(), cpu_slab.data(), l, row);
    auto oracle_hf = slab_to_hf_rows(cpu_slab.data(), size_t(N), size_t(N));

    auto* d_slab = r.get<uint8_t>(l.total_bytes);
    auto* d_oracle = r.get<hf>(oracle_hf.size());
    write_dev(q, d_slab, cpu_slab);
    write_dev(q, d_oracle, oracle_hf);

    const at::CompRows c4(d_slab, N), c16(d_oracle);
    auto keys4 = at::detail::idx_src<true>(c4);
    auto keys16 = at::detail::idx_src<false>(c16);

    auto iq = rand_floats(size_t(BATCH) * at::kIdxHeads * at::kIdxDim, 6301, 0.5f);
    auto iw = rand_floats(size_t(BATCH) * at::kIdxHeads, 6401, 0.02f, 0.03f);
    auto* d_iq = r.get<float>(iq.size());
    auto* d_iw = r.get<float>(iw.size());
    write_dev(q, d_iq, iq);
    write_dev(q, d_iw, iw);
    auto* d_sc4 = r.get<float>(size_t(BATCH) * STRIDE);
    auto* d_sc16 = r.get<float>(size_t(BATCH) * STRIDE);
    auto* d_id4 = r.get<int32_t>(size_t(BATCH) * STRIDE);
    auto* d_id16 = r.get<int32_t>(size_t(BATCH) * STRIDE);
    const int wgs = at::detail::topk_batch_wgs(BATCH);

    // (a) Plain path, with pos0 = 3000 ratio = 2 -> per-query visible < n_comp tail masking also exercised.
    // TopkDpasBatchScorer handles one 512-row tile (kTile32=2 bitmap words) per launch, matching select_lightning_topk.
    constexpr int TILE = 512;
    const int pos0 = 3000, ratio = 2;

    for (int plain_case = 1; plain_case >= 0; --plain_case) {
        std::vector<int32_t> bitmap_ids(size_t(BATCH) * STRIDE, 0);
        std::vector<uint32_t> bits_host(size_t(BATCH) * 8, 0u);   // 8 words per query = 256 blocks of 8 rows
        constexpr int MASK_OFF = TILE;
        if (!plain_case) {
            std::mt19937 rng(6501);
            for (int t = 0; t < BATCH; ++t) {
                for (int b = 0; b < 256; ++b) {
                    const bool set = (t != 0) && ((rng() % 100u) < 55u);   // query 0 all-missing stress case
                    if (set) bits_host[size_t(t) * 8 + size_t(b / 32)] |= (1u << (b % 32));
                }
                for (int w = 0; w < 8; ++w)
                    bitmap_ids[size_t(t) * STRIDE + MASK_OFF + size_t(w)] = static_cast<int32_t>(bits_host[size_t(t) * 8 + size_t(w)]);
            }
            write_dev(q, d_id4, bitmap_ids);
            write_dev(q, d_id16, bitmap_ids);
        }

        std::vector<float> sc4(size_t(BATCH) * COUNT), sc16(size_t(BATCH) * COUNT);
        std::vector<int32_t> id4(size_t(BATCH) * COUNT), id16(size_t(BATCH) * COUNT);
        for (int base = 0; base < COUNT; base += TILE) {
            const int tc = std::min(TILE, COUNT - base);
            if (plain_case) {
                at::detail::submit_topk_batch<8, 4, false, true>(q, keys4, d_iq, d_iw, d_sc4, d_id4,
                                                                pos0, 0, ratio, N, base, tc, STRIDE, BATCH, wgs, 0);
                at::detail::submit_topk_batch<8, 4, false, false>(q, keys16, d_iq, d_iw, d_sc16, d_id16,
                                                                 pos0, 0, ratio, N, base, tc, STRIDE, BATCH, wgs, 0);
            } else {
                at::detail::submit_topk_batch<8, 4, true, true>(q, keys4, d_iq, d_iw, d_sc4, d_id4,
                                                               pos0, 0, ratio, N, base, tc, STRIDE, BATCH, wgs, MASK_OFF);
                at::detail::submit_topk_batch<8, 4, true, false>(q, keys16, d_iq, d_iw, d_sc16, d_id16,
                                                                pos0, 0, ratio, N, base, tc, STRIDE, BATCH, wgs, MASK_OFF);
            }
            q.wait();
            const auto ts4 = read_dev(q, d_sc4, size_t(BATCH) * STRIDE);
            const auto ts16 = read_dev(q, d_sc16, size_t(BATCH) * STRIDE);
            const auto ti4 = read_dev(q, d_id4, size_t(BATCH) * STRIDE);
            const auto ti16 = read_dev(q, d_id16, size_t(BATCH) * STRIDE);
            for (int t = 0; t < BATCH; ++t) {
                for (int i = 0; i < tc; ++i) {
                    sc4[size_t(t) * COUNT + base + i] = ts4[size_t(t) * STRIDE + i];
                    sc16[size_t(t) * COUNT + base + i] = ts16[size_t(t) * STRIDE + i];
                    id4[size_t(t) * COUNT + base + i] = ti4[size_t(t) * STRIDE + i];
                    id16[size_t(t) * COUNT + base + i] = ti16[size_t(t) * STRIDE + i];
                }
            }
        }

        bool mask_ok = true, finite_ok = true, ids_fp16_ok = true;
        double worst_rel = 0.0;
        size_t min_top32_dpas = 32, min_top32_cpu = 32;
        for (int t = 0; t < BATCH; ++t) {
            const int vis = (pos0 + t + 1) / ratio;
            std::vector<float> cpu_sc(COUNT, -std::numeric_limits<float>::infinity());
            std::vector<float> pair4, pair16;
            pair4.reserve(COUNT);
            pair16.reserve(COUNT);
            for (int i = 0; i < COUNT; ++i) {
                const int row = i;
                bool allowed = row < vis && row < N;
                bool in_mask = true;
                if (!plain_case) {
                    in_mask = ((bits_host[size_t(t) * 8 + size_t(row / 8 / 32)] >> ((row / 8) % 32)) & 1u) != 0u;
                    allowed = allowed && in_mask;
                }
                const float s4 = sc4[size_t(t) * COUNT + i];
                const float s16 = sc16[size_t(t) * COUNT + i];
                if (!allowed) {
                    if (plain_case) {
                        if (!std::isinf(s4) || s4 >= 0.0f || !std::isinf(s16)) mask_ok = false;
                    } else {
                        const int expected_id = in_mask ? row : N;
                        if (id4[size_t(t) * COUNT + i] != expected_id || !std::isinf(s4) || s4 >= 0.0f) mask_ok = false;
                    }
                } else {
                    if (!std::isfinite(s4) || !std::isfinite(s16)) { finite_ok = false; continue; }
                    pair4.push_back(s4);
                    pair16.push_back(s16);
                }
                const int expected_id16 = plain_case ? row : (in_mask ? row : N);
                if (id16[size_t(t) * COUNT + i] != expected_id16) ids_fp16_ok = false;

                // CPU FP32 oracle score on FP4-dequantized FP16 index_k.
                if (allowed) {
                    double sc = 0.0;
                    for (int h = 0; h < at::kIdxHeads; ++h) {
                        double dot = 0.0;
                        for (int d = 0; d < at::kIdxDim; ++d) {
                            const float qv = iq[size_t(t) * at::kIdxHeads * at::kIdxDim + size_t(h) * at::kIdxDim + size_t(d)];
                            const float kv_f = static_cast<float>(oracle_hf[size_t(row) * 640 + 512 + size_t(d)]);
                            dot += double(qv) * double(kv_f);
                        }
                        sc += std::max(0.0, dot) * double(iw[size_t(t) * at::kIdxHeads + size_t(h)]);
                    }
                    cpu_sc[size_t(i)] = static_cast<float>(sc);
                }
            }
            if (!pair4.empty()) {
                const double r_dp = rel_l2(pair4, pair16);
                worst_rel = std::max(worst_rel, r_dp);

                const auto t4 = topk_ids(&sc4[size_t(t) * COUNT], &id4[size_t(t) * COUNT], COUNT, 32, N);
                const auto t16 = topk_ids(&sc16[size_t(t) * COUNT], &id16[size_t(t) * COUNT], COUNT, 32, N);
                // CPU top-K over allowed rows only.
                std::vector<std::pair<float, int>> cp;
                for (int i = 0; i < COUNT; ++i)
                    if (std::isfinite(cpu_sc[i])) cp.emplace_back(cpu_sc[i], i);
                std::partial_sort(cp.begin(), cp.begin() + std::min<size_t>(32, cp.size()), cp.end(),
                                  [](const auto& a, const auto& b) { return a.first > b.first; });
                std::vector<int> tc;
                for (size_t j = 0; j < std::min<size_t>(32, cp.size()); ++j) tc.push_back(cp[j].second);
                std::sort(tc.begin(), tc.end());
                min_top32_dpas = std::min(min_top32_dpas, set_overlap(t4, t16));
                min_top32_cpu = std::min(min_top32_cpu, set_overlap(t4, tc));
            }
        }
        std::string tag = plain_case ? "TopkDpasBatchScorer plain" : "TopkDpasBatchScorer W30E masked";
        check(mask_ok, tag + " masked/visibility rows produce expected ids and -inf scores");
        check(finite_ok && ids_fp16_ok, tag + " visible rows have finite scores and expected FP16 ids");
        check(worst_rel <= 1e-3, tag + " FP4 scores relL2 vs FP16-dequant DPAS <= 1e-3");
        check(min_top32_dpas >= 31, tag + " top-32 agreement with FP16-dequant DPAS >= 31/32");
        check(min_top32_cpu >= 26, tag + " top-32 agreement with CPU FP32 oracle >= 26/32");
        std::printf("[w31] topk masked=%d worst_rel_l2=%.3e min_top32_dpas=%zu min_top32_cpu=%zu\n",
                    plain_case ? 0 : 1, worst_rel, min_top32_dpas, min_top32_cpu);
    }
}

// Helper to generate permuted topk indices < limit for M rows with stride S (S >= k_sel).
std::vector<int32_t> make_topk(size_t M, int stride, int k_sel, int limit, uint32_t seed) {
    std::mt19937 rng(seed);
    std::vector<int32_t> t(M * size_t(stride), 0);
    for (size_t m = 0; m < M; ++m) {
        std::vector<int32_t> pool(static_cast<size_t>(limit));
        std::iota(pool.begin(), pool.end(), 0);
        std::shuffle(pool.begin(), pool.end(), rng);
        for (int j = 0; j < k_sel; ++j) t[m * size_t(stride) + size_t(j)] = pool[static_cast<size_t>(j)];
    }
    return t;
}

// ---------------------------------------------------------------------------------------------
// 3. GroupedMlaDpasKernel via attend_and_update_window_dpas on FP4 comp_kv (256+32 B)
// ---------------------------------------------------------------------------------------------
void test_grouped_mla_dpas_fp4(Rig& r) {
    sycl::queue& q = r.q;
    constexpr int RATIO = 2, SLAB_ROWS = 2048, MAX_CTX = SLAB_ROWS * RATIO;
    CompCache c4(q, RATIO, MAX_CTX, true), c16(q, RATIO, MAX_CTX, false);
    auto* cn = r.get<float>(512);
    auto* kn = r.get<float>(128);
    write_dev(q, cn, rand_floats(512, 7101, 0.1f, 1.0f));
    write_dev(q, kn, rand_floats(128, 7102, 0.1f, 1.0f));

    // Commit 1024 compressed rows (2048 tokens) in chunks of 512 tokens (256 rows).
    for (int p0 = 0; p0 < 2048; p0 += 512) {
        auto skv = rand_floats(size_t(512) * 512, 7200u + static_cast<uint32_t>(p0), 1.0f);
        auto sg = rand_floats(size_t(512) * 512, 7300u + static_cast<uint32_t>(p0), 1.0f);
        auto* dskv = r.get<float>(skv.size());
        auto* dsg = r.get<float>(sg.size());
        auto* sc = r.get<float>(size_t(256) * 512);
        auto* sik = r.get<float>(size_t(256) * 128);
        auto* sp = r.get<int32_t>(256);
        write_dev(q, dskv, skv);
        write_dev(q, dsg, sg);
        at::commit_compressed_source(q, c4.c, dskv, dsg, cn, kn, p0, 512, 1e-6f, sc, sik, sp, IdxKProj{&q});
        at::commit_compressed_source(q, c16.c, dskv, dsg, cn, kn, p0, 512, 1e-6f, sc, sik, sp, IdxKProj{&q});
    }
    q.wait();

    auto slab_h = read_dev(q, c4.c.fp4_slab, c4.c.fp4_layout.total_bytes);
    auto oracle_hf = slab_to_hf_rows(slab_h.data(), SLAB_ROWS, SLAB_ROWS);
    auto* d_oracle = r.get<hf>(oracle_hf.size());
    write_dev(q, d_oracle, oracle_hf);

    const at::CompRows comp4 = c4.c.view();
    const at::CompRows comp16d(d_oracle), comp16o(c16.c.rows_f16);
    check(comp4.is_fp4() && !comp16d.is_fp4() && !comp16o.is_fp4(), "CompRows FP4 view vs FP16 views");

    WinCache w4(q), w16d(q), w16o(q);
    auto init_ring = rand_halfs(size_t(at::kSwa) * at::kHeadDim, 7401, 1.0f);
    write_dev(q, w4.w.ring_f16, init_ring);
    write_dev(q, w16d.w.ring_f16, init_ring);
    write_dev(q, w16o.w.ring_f16, init_ring);

    const int M = 4, KS = at::kTopK, POS0 = 2048;
    auto topk = make_topk(size_t(M), at::kTopK, KS, 1000, 7501);
    auto q_rot = rand_floats(size_t(M) * at::kHeads * at::kHeadDim, 7601, 1.0f);
    auto kv_rot = rand_floats(size_t(M) * at::kHeadDim, 7701, 1.0f);
    auto sinks = rand_floats(at::kHeads, 7801, 1.0f, -2.0f);
    auto* d_top = r.get<int32_t>(topk.size());
    auto* d_q = r.get<float>(q_rot.size());
    auto* d_kv = r.get<float>(kv_rot.size());
    auto* d_sinks = r.get<float>(sinks.size());
    auto* scratch = r.get<hf>(size_t(M + at::kSwa) * at::kHeadDim);
    write_dev(q, d_top, topk);
    write_dev(q, d_q, q_rot);
    write_dev(q, d_kv, kv_rot);
    write_dev(q, d_sinks, sinks);

    auto* out4 = r.get<float>(size_t(M) * at::kHeads * at::kHeadDim);
    auto* out16d = r.get<float>(size_t(M) * at::kHeads * at::kHeadDim);
    auto* out16d2 = r.get<float>(size_t(M) * at::kHeads * at::kHeadDim);
    auto* out16o = r.get<float>(size_t(M) * at::kHeads * at::kHeadDim);
    const size_t on = size_t(M) * at::kHeads * at::kHeadDim;

    // FP4 forces H32_SPLIT_SLM even if asked for H16_SHARED_SLM.
    at::attend_and_update_window_dpas(q, w4.w, d_q, d_kv, d_sinks, comp4, d_top, KS, POS0, M, RATIO, scratch, out4,
                                      at::MlaDpasVariant::H16_SHARED_SLM);
    write_dev(q, w16d.w.ring_f16, init_ring);
    at::attend_and_update_window_dpas(q, w16d.w, d_q, d_kv, d_sinks, comp16d, d_top, KS, POS0, M, RATIO, scratch, out16d,
                                      at::MlaDpasVariant::H32_SPLIT_SLM);
    // FP16 untouched baseline repeatability (diff_bits = 0).
    write_dev(q, w16d.w.ring_f16, init_ring);
    at::attend_and_update_window_dpas(q, w16d.w, d_q, d_kv, d_sinks, comp16d, d_top, KS, POS0, M, RATIO, scratch, out16d2,
                                      at::MlaDpasVariant::H32_SPLIT_SLM);
    write_dev(q, w16o.w.ring_f16, init_ring);
    at::attend_and_update_window_dpas(q, w16o.w, d_q, d_kv, d_sinks, comp16o, d_top, KS, POS0, M, RATIO, scratch, out16o,
                                      at::MlaDpasVariant::H32_SPLIT_SLM);
    q.wait();

    auto h4 = read_dev(q, out4, on), h16d = read_dev(q, out16d, on);
    auto h16d2 = read_dev(q, out16d2, on), h16o = read_dev(q, out16o, on);
    check(all_finite(h4) && all_finite(h16d), "GroupedMlaDpasKernel FP4 and FP16-dequant outputs finite");
    check(bit_diffs_f32(h16d, h16d2) == 0, "GroupedMlaDpasKernel FP16 default (is_fp4=false) repeat diff_bits=0");
    const double r_deq = rel_l2(h4, h16d);
    const double c_orig = cos_sim(h4, h16o);
    check(r_deq <= 1e-5, "GroupedMlaDpasKernel FP4 matches FP16-dequant oracle (relL2 <= 1e-5)");
    check(c_orig >= 0.95, "GroupedMlaDpasKernel FP4 close to original FP16 cache output (cos >= 0.95)");

    // Packed output (needed by H64 comparison) on FP4 vs FP16-dequant.
    auto* ph4 = r.get<hf>(on);
    auto* ps4 = r.get<float>(on / 32);
    auto* ph16 = r.get<hf>(on);
    auto* ps16 = r.get<float>(on / 32);
    write_dev(q, w4.w.ring_f16, init_ring);
    write_dev(q, w16d.w.ring_f16, init_ring);
    at::attend_and_update_window_dpas(q, w4.w, d_q, d_kv, d_sinks, comp4, d_top, KS, POS0, M, RATIO, scratch, nullptr,
                                      at::MlaDpasVariant::H32_SPLIT_SLM, ph4, ps4);
    at::attend_and_update_window_dpas(q, w16d.w, d_q, d_kv, d_sinks, comp16d, d_top, KS, POS0, M, RATIO, scratch, nullptr,
                                      at::MlaDpasVariant::H32_SPLIT_SLM, ph16, ps16);
    q.wait();
    auto ph4h = read_dev(q, ph4, on), ph16h = read_dev(q, ph16, on);
    check(rel_l2(to_floats(ph4h), to_floats(ph16h)) <= 1e-5, "GroupedMlaDpasKernel FP4 packed FP16 matches oracle");

    // Split-K path on FP4 vs FP16-dequant (exercises MlaSplitKPartialKernelT<FP4> + merge).
    SplitKBuf sk4(q), sk16(q);
    auto* sk_out4 = r.get<float>(on);
    auto* sk_out16 = r.get<float>(on);
    write_dev(q, w4.w.ring_f16, init_ring);
    write_dev(q, w16d.w.ring_f16, init_ring);
    at::attend_and_update_window_dpas(q, w4.w, d_q, d_kv, d_sinks, comp4, d_top, KS, POS0, M, RATIO, scratch, sk_out4,
                                      at::MlaDpasVariant::H32_SPLIT_SLM, nullptr, nullptr, &sk4.s, true);
    at::attend_and_update_window_dpas(q, w16d.w, d_q, d_kv, d_sinks, comp16d, d_top, KS, POS0, M, RATIO, scratch, sk_out16,
                                      at::MlaDpasVariant::H32_SPLIT_SLM, nullptr, nullptr, &sk16.s, true);
    q.wait();
    auto skh4 = read_dev(q, sk_out4, on), skh16 = read_dev(q, sk_out16, on);
    const double sk_rel = rel_l2(skh4, skh16);
    check(all_finite(skh4) && sk_rel <= 1e-4, "GroupedMlaDpasKernel FP4 split-K matches FP16-dequant split-K");

    std::printf("[w31] mla_dpas FP4 rel_l2_deq=%.3e cos_vs_orig_fp16=%.6f splitk_rel_l2=%.3e diff_bits_oracle=%llu\n",
                r_deq, c_orig, sk_rel, static_cast<unsigned long long>(bit_diffs_f32(h4, h16d)));
}

// ---------------------------------------------------------------------------------------------
// 4a. RaggedH64Kernel FP4 via dsv41_mla_fast::try_attend_and_update_window
// ---------------------------------------------------------------------------------------------
void test_ragged_h64_fp4(Rig& r) {
    sycl::queue& q = r.q;
    if (q.get_device().get_info<sycl::info::device::local_mem_size>() < mf::RaggedH64Kernel<true>::SLM) {
        std::printf("[w31] SKIPPED ragged H64: insufficient SLM\n");
        return;
    }
    constexpr int RATIO = 1, SLAB_ROWS = 2048, MAX_CTX = SLAB_ROWS;
    CompCache c4(q, RATIO, MAX_CTX, true), c16(q, RATIO, MAX_CTX, false);
    auto* cn = r.get<float>(512);
    auto* kn = r.get<float>(128);
    write_dev(q, cn, rand_floats(512, 8101, 0.1f, 1.0f));
    write_dev(q, kn, rand_floats(128, 8102, 0.1f, 1.0f));
    for (int p0 = 0; p0 < 1536; p0 += 512) {
        auto skv = rand_floats(size_t(512) * 512, 8200u + static_cast<uint32_t>(p0), 1.0f);
        auto* dskv = r.get<float>(skv.size());
        auto* sc = r.get<float>(size_t(512) * 512);
        auto* sik = r.get<float>(size_t(512) * 128);
        auto* sp = r.get<int32_t>(512);
        write_dev(q, dskv, skv);
        at::commit_compressed_source(q, c4.c, dskv, nullptr, cn, kn, p0, 512, 1e-6f, sc, sik, sp, IdxKProj{&q});
        at::commit_compressed_source(q, c16.c, dskv, nullptr, cn, kn, p0, 512, 1e-6f, sc, sik, sp, IdxKProj{&q});
    }
    q.wait();
    auto slab_h = read_dev(q, c4.c.fp4_slab, c4.c.fp4_layout.total_bytes);
    auto oracle_hf = slab_to_hf_rows(slab_h.data(), SLAB_ROWS, SLAB_ROWS);
    auto* d_oracle = r.get<hf>(oracle_hf.size());
    write_dev(q, d_oracle, oracle_hf);

    WinCache w4(q), w16d(q), w16q2(q);
    auto init_ring = rand_halfs(size_t(at::kSwa) * at::kHeadDim, 8301, 1.0f);
    const int M = 32, KS = 512, POS0 = 1024;
    auto topk = make_topk(size_t(M), at::kTopK, KS, 1000, 8401);
    auto q_rot = rand_floats(size_t(M) * at::kHeads * at::kHeadDim, 8501, 1.0f);
    auto kv_rot = rand_floats(size_t(M) * at::kHeadDim, 8601, 1.0f);
    auto sinks = rand_floats(at::kHeads, 8701, 1.0f, -2.0f);
    auto* d_top = r.get<int32_t>(topk.size());
    auto* d_q = r.get<float>(q_rot.size());
    auto* d_kv = r.get<float>(kv_rot.size());
    auto* d_sinks = r.get<float>(sinks.size());
    auto* scratch = r.get<hf>(size_t(M + at::kSwa) * at::kHeadDim);
    write_dev(q, d_top, topk);
    write_dev(q, d_q, q_rot);
    write_dev(q, d_kv, kv_rot);
    write_dev(q, d_sinks, sinks);

    auto* hfo4 = r.get<hf>(size_t(M) * at::kHeads * at::kHeadDim);
    auto* hfo16 = r.get<hf>(size_t(M) * at::kHeads * at::kHeadDim);
    auto* hfoq2 = r.get<hf>(size_t(M) * at::kHeads * at::kHeadDim);
    auto* sx4 = r.get<float>(size_t(M) * at::kHeads * at::kHeadDim / 32);
    auto* sx16 = r.get<float>(size_t(M) * at::kHeads * at::kHeadDim / 32);
    auto* sxq2 = r.get<float>(size_t(M) * at::kHeads * at::kHeadDim / 32);
    const size_t on = size_t(M) * at::kHeads * at::kHeadDim;

    write_dev(q, w4.w.ring_f16, init_ring);
    const bool ok4 = mf::try_attend_and_update_window(q, w4.w, d_q, d_kv, d_sinks, c4.c.view(), d_top, KS, POS0, M, RATIO,
                                                      scratch, hfo4, sx4, 8, true, true, true);
    write_dev(q, w16d.w.ring_f16, init_ring);
    const bool ok16 = mf::try_attend_and_update_window(q, w16d.w, d_q, d_kv, d_sinks, at::CompRows(d_oracle), d_top, KS,
                                                       POS0, M, RATIO, scratch, hfo16, sx16, 8, true, true, true);
    write_dev(q, w16q2.w.ring_f16, init_ring);
    const bool okq2 = mf::try_attend_and_update_window(q, w16q2.w, d_q, d_kv, d_sinks, at::CompRows(d_oracle), d_top, KS,
                                                       POS0, M, RATIO, scratch, hfoq2, sxq2, 8, true, false, false);
    check(ok4 && ok16 && okq2, "RaggedH64Kernel launchers accepted FP4 and FP16 single-Q/P and Q2P2 requests");
    q.wait();

    auto hf4 = read_dev(q, hfo4, on), hf16 = read_dev(q, hfo16, on), hfq2 = read_dev(q, hfoq2, on);
    auto s4 = read_dev(q, sx4, on / 32), s16 = read_dev(q, sx16, on / 32);
    const double rel_h = rel_l2(to_floats(hf4), to_floats(hf16));
    const double rel_s = rel_l2(s4, s16);
    const double rel_q2 = rel_l2(to_floats(hf4), to_floats(hfq2));
    check(all_finite(to_floats(hf4)) && all_finite(s4), "RaggedH64Kernel FP4 outputs finite");
    check(rel_h <= 1e-5 && rel_s <= 1e-5, "RaggedH64Kernel FP4 vs FP16-dequant single-Q/P twin (relL2 <= 1e-5)");
    check(rel_q2 <= 5e-3, "RaggedH64Kernel FP4 single-Q/P vs Q2P2 on FP4-dequant rows (relL2 <= 5e-3)");

    // Also exercise the SX=false FP4 specialization (out_sx = nullptr); q_hf_ragged_ok requires M >= 256.
    constexpr int M2 = 256;
    const size_t on2 = size_t(M2) * at::kHeads * at::kHeadDim;
    auto topk2 = make_topk(size_t(M2), at::kTopK, KS, 1000, 8402);
    auto q_rot2 = rand_floats(size_t(M2) * at::kHeads * at::kHeadDim, 8502, 1.0f);
    auto kv_rot2 = rand_floats(size_t(M2) * at::kHeadDim, 8602, 1.0f);
    auto* d_top2 = r.get<int32_t>(topk2.size());
    auto* d_q2 = r.get<float>(q_rot2.size());
    auto* d_kv2 = r.get<float>(kv_rot2.size());
    auto* scratch2 = r.get<hf>(size_t(M2 + at::kSwa) * at::kHeadDim);
    auto* hfo4_ns = r.get<hf>(on2);
    auto* hfo16_ns = r.get<hf>(on2);
    write_dev(q, d_top2, topk2);
    write_dev(q, d_q2, q_rot2);
    write_dev(q, d_kv2, kv_rot2);
    write_dev(q, w4.w.ring_f16, init_ring);
    write_dev(q, w16d.w.ring_f16, init_ring);
    const bool ok4ns = mf::try_attend_and_update_window(q, w4.w, d_q2, d_kv2, d_sinks, c4.c.view(), d_top2, KS, POS0, M2, RATIO,
                                                        scratch2, hfo4_ns, nullptr, 0, true, true, true);
    const bool ok16ns = mf::try_attend_and_update_window(q, w16d.w, d_q2, d_kv2, d_sinks, at::CompRows(d_oracle), d_top2, KS,
                                                         POS0, M2, RATIO, scratch2, hfo16_ns, nullptr, 0, true, true, true);
    check(ok4ns && ok16ns, "RaggedH64Kernel SX=false launchers returned true");
    q.wait();
    auto h4ns = read_dev(q, hfo4_ns, on2), h16ns = read_dev(q, hfo16_ns, on2);
    const double rel_ns = rel_l2(to_floats(h4ns), to_floats(h16ns));
    check(rel_ns <= 1e-5, "RaggedH64Kernel FP4 SX=false matches FP16-dequant twin");
    std::printf("[w31] ragged_h64 rel_hf=%.3e rel_sx=%.3e rel_vs_q2p2=%.3e rel_sx0=%.3e\n", rel_h, rel_s, rel_q2, rel_ns);
}

// Build one standalone FP4 slab on device from host CPU quant_row, plus its FP16-dequant oracle rows.
struct SlabBundle {
    uint8_t* d_slab = nullptr;
    hf* d_deq_hf = nullptr;
    hf* d_orig_hf = nullptr;
    int rows = 0;
};

SlabBundle make_slab_bundle(Rig& r, int slab_rows, uint32_t seed) {
    sycl::queue& q = r.q;
    const kv::Fp4SlabLayout l(static_cast<size_t>(slab_rows));
    auto comp = rand_floats(size_t(slab_rows) * 512, seed, 1.5f);
    auto idx = rand_floats(size_t(slab_rows) * 128, seed + 1, 1.0f);
    std::vector<uint16_t> src_u16(size_t(slab_rows) * 640);
    std::vector<hf> orig_hf(size_t(slab_rows) * 640);
    for (size_t row = 0; row < size_t(slab_rows); ++row) {
        for (int d = 0; d < 512; ++d) {
            src_u16[row * 640 + d] = f2hbits(comp[row * 512 + d]);
            orig_hf[row * 640 + d] = hfrom(comp[row * 512 + d]);
        }
        for (int d = 0; d < 128; ++d) {
            src_u16[row * 640 + 512 + d] = f2hbits(idx[row * 128 + d]);
            orig_hf[row * 640 + 512 + d] = hfrom(idx[row * 128 + d]);
        }
    }
    std::vector<uint8_t> cpu_slab(l.total_bytes, 0);
    for (size_t row = 0; row < size_t(slab_rows); ++row) kv::quant_row(src_u16.data(), cpu_slab.data(), l, row);
    auto deq_hf = slab_to_hf_rows(cpu_slab.data(), size_t(slab_rows), size_t(slab_rows));

    SlabBundle b;
    b.rows = slab_rows;
    b.d_slab = r.get<uint8_t>(l.total_bytes);
    b.d_deq_hf = r.get<hf>(deq_hf.size());
    b.d_orig_hf = r.get<hf>(orig_hf.size());
    write_dev(q, b.d_slab, cpu_slab);
    write_dev(q, b.d_deq_hf, deq_hf);
    write_dev(q, b.d_orig_hf, orig_hf);
    return b;
}

// ---------------------------------------------------------------------------------------------
// 4b. WideDirectH64Kernel FP4 via dsv41_mla_fast::try_attend_wide (17 slots)
// ---------------------------------------------------------------------------------------------
void test_wide_direct_h64_fp4(Rig& r) {
    sycl::queue& q = r.q;
    if (q.get_device().get_info<sycl::info::device::local_mem_size>() < mf::RaggedH64Kernel<true>::SLM) {
        std::printf("[w31] SKIPPED wide direct H64: insufficient SLM\n");
        return;
    }
    constexpr int MS = 20, W_ROWS = 1024, RATIO = 2;
    static_assert(MS >= 17 && MS <= at::kMaxWideSlots, "WideDirectH64 FP4 slot range");
    std::vector<SlabBundle> slabs;
    for (int m = 0; m < MS; ++m) slabs.push_back(make_slab_bundle(r, W_ROWS, 9100u + static_cast<uint32_t>(m) * 17u));

    std::vector<std::vector<hf>> init_rings;
    at::WideAttnSlots s4{}, s16d{}, s16o{};
    for (int m = 0; m < MS; ++m) {
        auto* ring = r.get<hf>(size_t(at::kSwa) * at::kHeadDim);
        auto rh = rand_halfs(size_t(at::kSwa) * at::kHeadDim, 9500u + static_cast<uint32_t>(m), 1.0f);
        write_dev(q, ring, rh);
        init_rings.push_back(rh);
        const int pos = 1024 + 2 * m;
        const int nc = (pos + 1) / RATIO;

        s4.ring_f16[m] = ring;
        s4.comp_rows_f16[m] = nullptr;
        s4.fp4.slab[m] = slabs[size_t(m)].d_slab;
        s4.pos[m] = s16d.pos[m] = s16o.pos[m] = pos;
        s4.prev[m] = s16d.prev[m] = s16o.prev[m] = std::min(pos, at::kSwa - 1);
        s4.k_sel[m] = s16d.k_sel[m] = s16o.k_sel[m] = 256;
        s4.n_comp[m] = s16d.n_comp[m] = s16o.n_comp[m] = nc;

        s16d.ring_f16[m] = ring;   // rings restored from init_rings before every run
        s16d.comp_rows_f16[m] = slabs[size_t(m)].d_deq_hf;
        s16o.ring_f16[m] = ring;
        s16o.comp_rows_f16[m] = slabs[size_t(m)].d_orig_hf;
    }
    s4.fp4.rows = W_ROWS;
    s16d.fp4.rows = 0;
    s16o.fp4.rows = 0;

    auto topk = make_topk(size_t(MS), at::kTopK, 256, 256, 9601);
    auto q_rot = rand_floats(size_t(MS) * at::kHeads * at::kHeadDim, 9701, 1.0f);
    auto kv_rot = rand_floats(size_t(MS) * at::kHeadDim, 9801, 1.0f);
    auto sinks = rand_floats(at::kHeads, 9901, 1.0f, -2.0f);
    auto* d_top = r.get<int32_t>(topk.size());
    auto* d_q = r.get<float>(q_rot.size());
    auto* d_kv = r.get<float>(kv_rot.size());
    auto* d_sinks = r.get<float>(sinks.size());
    auto* scratch = r.get<hf>(size_t(at::kMaxWideSlots) * at::kSwa * at::kHeadDim);
    auto* out_hf = r.get<hf>(size_t(MS) * at::kHeads * at::kHeadDim);
    auto* out_sx = r.get<float>(size_t(MS) * at::kHeads * at::kHeadDim / 32);
    write_dev(q, d_top, topk);
    write_dev(q, d_q, q_rot);
    write_dev(q, d_kv, kv_rot);
    write_dev(q, d_sinks, sinks);

    const auto restore_rings = [&]() {
        for (int m = 0; m < MS; ++m) write_dev(q, s4.ring_f16[m], init_rings[size_t(m)]);
    };

    const int row_elems = at::kHeads * at::kHeadDim;
    const int mp = (MS + 31) / 32 * 32;
    const size_t x_bytes = size_t(MS) * size_t(row_elems);
    const size_t woa_bytes = x_bytes + size_t(8) * size_t(mp) * sizeof(float);
    const size_t buf_bytes = x_bytes * sizeof(hf);   // full size of out_hf allocation

    auto run_one = [&](at::WideAttnSlots& s, const char* tag) {
        restore_rings();
        q.memset(out_hf, 0, buf_bytes).wait();
        const bool ok = mf::try_attend_wide(q, s, d_q, d_kv, d_sinks, d_top, MS, RATIO, scratch, out_hf, out_sx,
                                            mf::kWideWholeMinM, /*woa_int8=*/true, /*direct=*/true, /*h64=*/true,
                                            /*fuse_ring=*/true, /*single_p=*/true, /*single_q=*/true, nullptr);
        check(ok, std::string("try_attend_wide FP4/FP16 H64 returned true (") + tag + ")");
        return read_dev(q, reinterpret_cast<uint8_t*>(out_hf), woa_bytes);
    };

    const auto raw4 = run_one(s4, "fp4");
    const auto raw16d = run_one(s16d, "fp16-deq");
    const auto raw16o = run_one(s16o, "fp16-orig");

    auto deq_woa = [&](const std::vector<uint8_t>& raw) {
        const auto* xp = reinterpret_cast<const int8_t*>(raw.data());
        std::vector<float> out(size_t(MS) * size_t(row_elems));
        for (int m = 0; m < MS; ++m) {
            for (int i = 0; i < row_elems; ++i) {
                const int g = i / (8 * 512);
                float sc = 0.0f;
                std::memcpy(&sc, raw.data() + x_bytes + (size_t(g) * size_t(mp) + size_t(m)) * sizeof(float), 4);
                const size_t idx = size_t(m) * size_t(row_elems) + size_t(i);
                out[idx] = static_cast<float>(xp[idx]) * sc;
            }
        }
        return out;
    };
    const auto w4 = deq_woa(raw4), w16d = deq_woa(raw16d), w16o = deq_woa(raw16o);
    const double r_deq = rel_l2(w4, w16d);
    const double c_orig = cos_sim(w4, w16o);
    check(all_finite(w4) && all_finite(w16d), "WideDirectH64Kernel dequantized INT8 wo_a outputs finite");
    check(r_deq <= 3e-2, "WideDirectH64Kernel FP4 matches FP16-dequant twin (relL2 <= 3e-2)");
    check(c_orig >= 0.95, "WideDirectH64Kernel FP4 close to original FP16 cache output (cos >= 0.95)");

    // Ring check: fused write touched slot pos % kSwa and nothing else.
    restore_rings();
    check(mf::try_attend_wide(q, s4, d_q, d_kv, d_sinks, d_top, MS, RATIO, scratch, out_hf, out_sx,
                              mf::kWideWholeMinM, true, true, true, true, true, true, nullptr),
          "try_attend_wide FP4 ring check run returned true");
    q.wait();
    bool ring_ok = true;
    for (int m = 0; m < MS; ++m) {
        auto rr = read_dev(q, s4.ring_f16[m], size_t(at::kSwa) * at::kHeadDim);
        const int slot = s4.pos[m] % at::kSwa;
        for (int p = 0; p < at::kSwa; ++p)
            if (p != slot)
                for (int d = 0; d < at::kHeadDim; ++d)
                    if (hbits(rr[size_t(p) * at::kHeadDim + d]) != hbits(init_rings[size_t(m)][size_t(p) * at::kHeadDim + d]))
                        ring_ok = false;
    }
    check(ring_ok, "WideDirectH64Kernel fused ring write touched only pos % kSwa slot");
    std::printf("[w31] wide_direct_h64 M=%d rel_l2_deq=%.3e cos_orig_fp16=%.6f ring_ok=%d\n",
                MS, r_deq, c_orig, ring_ok ? 1 : 0);
}

// ---------------------------------------------------------------------------------------------
// 5. tree_attn FP4 stage + commit + verify (spec = 5 / tree path)
// ---------------------------------------------------------------------------------------------
void run_tree_case(Rig& r, int ratio, at::Dsv41TreeMask tree, int n_keep, const int* accepted) {
    sycl::queue& q = r.q;
    const int pos0 = 1024;
    const int max_ctx = 8192;
    const int max_rows = max_ctx / ratio;
    const size_t mnodes = static_cast<size_t>(tree.M);   // 5 (spec = 5)
    const float eps = 1e-6f;
    const int TREE_ROWS = 16;

    CompCache hist4(q, ratio, max_ctx, true), hist16(q, ratio, max_ctx, false);
    CompCache lin4(q, ratio, max_ctx, true), lin16(q, ratio, max_ctx, false);
    auto* cn = r.get<float>(512);
    auto* kn = r.get<float>(128);
    write_dev(q, cn, rand_floats(512, 10101, 0.1f, 1.0f));
    write_dev(q, kn, rand_floats(128, 10102, 0.1f, 1.0f));

    // Identical linear history [0, pos0) into all four caches.
    for (int p0 = 0; p0 < pos0; p0 += 512) {
        auto skv = rand_floats(size_t(512) * 512, 10200u + static_cast<uint32_t>(p0), 1.0f);
        auto sg = rand_floats(size_t(512) * 512, 10300u + static_cast<uint32_t>(p0), 1.0f);
        auto* dskv = r.get<float>(skv.size());
        auto* dsg = r.get<float>(sg.size());
        auto* sc = r.get<float>(size_t(512) * 512);
        auto* sik = r.get<float>(size_t(512) * 128);
        auto* sp = r.get<int32_t>(512);
        write_dev(q, dskv, skv);
        write_dev(q, dsg, sg);
        at::commit_compressed_source(q, hist4.c, dskv, dsg, cn, kn, p0, 512, eps, sc, sik, sp, IdxKProj{&q});
        at::commit_compressed_source(q, hist16.c, dskv, dsg, cn, kn, p0, 512, eps, sc, sik, sp, IdxKProj{&q});
        at::commit_compressed_source(q, lin4.c, dskv, dsg, cn, kn, p0, 512, eps, sc, sik, sp, IdxKProj{&q});
        at::commit_compressed_source(q, lin16.c, dskv, dsg, cn, kn, p0, 512, eps, sc, sik, sp, IdxKProj{&q});
    }
    q.wait();

    auto hskv = rand_floats(mnodes * 512, 10401, 1.0f);
    auto hsg = rand_floats(mnodes * 512, 10402, 1.0f);
    auto* d_tskv = r.get<float>(hskv.size());
    auto* d_tsg = r.get<float>(hsg.size());
    write_dev(q, d_tskv, hskv);
    write_dev(q, d_tsg, hsg);

    const kv::Fp4SlabLayout tl(static_cast<size_t>(TREE_ROWS));
    auto* d_tc4 = r.get<uint8_t>(tl.total_bytes);
    auto* d_tc16 = r.get<hf>(size_t(TREE_ROWS) * at::kCompRowHalfs);
    q.memset(d_tc4, 0xFF, tl.total_bytes);
    q.memset(d_tc16, 0x3C, size_t(TREE_ROWS) * at::kCompRowHalfs * sizeof(hf)).wait();

    auto* sc = r.get<float>(size_t(512) * 512);
    auto* sik = r.get<float>(size_t(512) * 128);
    auto* sp = r.get<int32_t>(512);
    const at::CompRowsOut tc_out4(d_tc4, TREE_ROWS), tc_out16(d_tc16);
    at::stage_compressed_tree_source(q, hist4.c, d_tskv, d_tsg, cn, kn, pos0, tree, eps, sc, sik, sp, IdxKProj{&q}, tc_out4);
    at::stage_compressed_tree_source(q, hist16.c, d_tskv, d_tsg, cn, kn, pos0, tree, eps, sc, sik, sp, IdxKProj{&q}, tc_out16);
    q.wait();

    // 5a. Staged FP4 tree rows vs CPU quant_row of staged FP16 tree rows: diff_bits = 0.
    {
        auto gpu_tc4 = read_dev(q, d_tc4, tl.total_bytes);
        auto gpu_tc16 = read_dev(q, d_tc16, size_t(TREE_ROWS) * at::kCompRowHalfs);
        std::vector<uint16_t> tc_u16(mnodes * 640);
        for (size_t b = 0; b < mnodes; ++b)
            for (int d = 0; d < 640; ++d) tc_u16[b * 640 + size_t(d)] = hbits(gpu_tc16[b * 640 + size_t(d)]);
        std::vector<uint8_t> cpu_tc(tl.total_bytes, 0);
        for (size_t row = 0; row < mnodes; ++row) kv::quant_row(tc_u16.data(), cpu_tc.data(), tl, row);
        const uint64_t pdiff = slab_plane_byte_diffs(gpu_tc4.data(), cpu_tc.data(), size_t(TREE_ROWS), 0, mnodes);
        check(pdiff == 0, "tree stage FP4 slab rows equal CPU quant_row of FP16 staged rows");
        std::printf("[w31] tree ratio=%d stage packed_diff=%llu\n", ratio, static_cast<unsigned long long>(pdiff));
    }

    auto gpu_hist4 = read_dev(q, hist4.c.fp4_slab, hist4.c.fp4_layout.total_bytes);
    auto gpu_tc4_full = read_dev(q, d_tc4, tl.total_bytes);
    const size_t hist_deq_rows = size_t(pos0 / ratio) + 32;
    auto hist_deq = slab_to_hf_rows(gpu_hist4.data(), size_t(max_rows), hist_deq_rows);
    auto tc_deq = slab_to_hf_rows(gpu_tc4_full.data(), size_t(TREE_ROWS), mnodes);
    auto* d_hist_deq = r.get<hf>(hist_deq.size());
    auto* d_tc_deq = r.get<hf>(tc_deq.size());
    write_dev(q, d_hist_deq, hist_deq);
    write_dev(q, d_tc_deq, tc_deq);

    WinCache w4(q), w16(q);
    auto init_ring = rand_halfs(size_t(at::kSwa) * at::kHeadDim, 10501, 1.0f);
    write_dev(q, w4.w.ring_f16, init_ring);
    write_dev(q, w16.w.ring_f16, init_ring);

    const int k_sel = 256;
    std::vector<int32_t> topk(mnodes * size_t(k_sel), 0);
    std::mt19937 trng(10601);
    const int base_comp = pos0 / ratio;
    for (size_t m = 0; m < mnodes; ++m) {
        for (int j = 0; j < k_sel; ++j) {
            int id;
            if (j < 128) id = static_cast<int>(trng() % static_cast<uint32_t>(base_comp));
            else id = base_comp + static_cast<int>(trng() % 4u);   // exercises tree_comp reads where visible
            topk[m * size_t(k_sel) + size_t(j)] = id;
        }
    }
    auto q_rot = rand_floats(mnodes * size_t(at::kHeads) * at::kHeadDim, 10701, 1.0f);
    auto kv_rot = rand_floats(mnodes * size_t(at::kHeadDim), 10801, 1.0f);
    auto sinks = rand_floats(at::kHeads, 10901, 1.0f, -2.0f);
    auto* d_top = r.get<int32_t>(topk.size());
    auto* d_q = r.get<float>(q_rot.size());
    auto* d_kv = r.get<float>(kv_rot.size());
    auto* d_sinks = r.get<float>(sinks.size());
    write_dev(q, d_top, topk);
    write_dev(q, d_q, q_rot);
    write_dev(q, d_kv, kv_rot);
    write_dev(q, d_sinks, sinks);

    auto* tw4 = r.get<hf>(size_t(16) * at::kHeadDim);
    auto* tw16 = r.get<hf>(size_t(16) * at::kHeadDim);
    const size_t on = mnodes * size_t(at::kHeads) * at::kHeadDim;
    auto* o4 = r.get<float>(on);
    auto* o16d = r.get<float>(on);
    auto* o16o = r.get<float>(on);

    // With tree_comp_rows (exercises Dsv41TreeCompAttnKernel<*, true>).
    at::attend_window_tree(q, w4.w, d_q, d_kv, d_sinks, hist4.c.view(), d_top, k_sel, pos0, tree, ratio, tw4, o4,
                           at::kTreeFuseDeropeMaxM, at::CompRows(d_tc4, TREE_ROWS));
    at::attend_window_tree(q, w16.w, d_q, d_kv, d_sinks, at::CompRows(d_hist_deq), d_top, k_sel, pos0, tree, ratio, tw16,
                           o16d, at::kTreeFuseDeropeMaxM, at::CompRows(d_tc_deq));
    write_dev(q, w16.w.ring_f16, init_ring);
    at::attend_window_tree(q, w16.w, d_q, d_kv, d_sinks, at::CompRows(hist16.c.rows_f16), d_top, k_sel, pos0, tree, ratio,
                           tw16, o16o, at::kTreeFuseDeropeMaxM, at::CompRows(d_tc16));
    q.wait();

    auto vo4 = read_dev(q, o4, on), vo16d = read_dev(q, o16d, on), vo16o = read_dev(q, o16o, on);
    const double vrel = rel_l2(vo4, vo16d), vcos = cos_sim(vo4, vo16o);
    check(all_finite(vo4) && vrel <= 2e-3, "tree FP4 verify with tree_comp matches FP16-dequant oracle");
    check(vcos >= 0.9, "tree FP4 verify close to unquantized FP16 verify (cos >= 0.9)");
    check(bit_diffs_hf(read_dev(q, w4.w.ring_f16, size_t(at::kSwa) * at::kHeadDim), init_ring) == 0,
          "attend_window_tree leaves FP4 ring read-only (diff_bits=0)");

    // Without tree_comp_rows (exercises Dsv41TreeAttnKernel<Fused, true> on committed FP4 rows only).
    auto* o4nt = r.get<float>(on);
    auto* o16nt = r.get<float>(on);
    at::attend_window_tree(q, w4.w, d_q, d_kv, d_sinks, hist4.c.view(), d_top, k_sel, pos0, tree, ratio, tw4, o4nt,
                           at::kTreeFuseDeropeMaxM);
    at::attend_window_tree(q, w16.w, d_q, d_kv, d_sinks, at::CompRows(d_hist_deq), d_top, k_sel, pos0, tree, ratio,
                           tw16, o16nt, at::kTreeFuseDeropeMaxM);
    q.wait();
    const double vrel_nt = rel_l2(read_dev(q, o4nt, on), read_dev(q, o16nt, on));
    check(vrel_nt <= 2e-3, "tree FP4 verify without tree_comp matches FP16-dequant oracle");

    // commit_window_tree_path parity between FP4 and FP16 runs (tw4 and tw16 both hold half(kv_rot)).
    at::commit_window_tree_path(q, w4.w, tw4, tree, accepted, n_keep, pos0);
    at::commit_window_tree_path(q, w16.w, tw16, tree, accepted, n_keep, pos0);
    q.wait();
    check(bit_diffs_hf(read_dev(q, w4.w.ring_f16, size_t(at::kSwa) * at::kHeadDim),
                       read_dev(q, w16.w.ring_f16, size_t(at::kSwa) * at::kHeadDim)) == 0,
          "commit_window_tree_path FP4/FP16 rings bit-identical");

    // commit_compressed_tree_path FP4 vs linear commit_compressed_source along accepted path.
    std::vector<float> lskv(size_t(n_keep) * 512), lsg(size_t(n_keep) * 512);
    for (int k = 0; k < n_keep; ++k) {
        const int node = accepted[k];
        for (int d = 0; d < 512; ++d) {
            lskv[size_t(k) * 512 + size_t(d)] = hskv[size_t(node) * 512 + size_t(d)];
            lsg[size_t(k) * 512 + size_t(d)] = hsg[size_t(node) * 512 + size_t(d)];
        }
    }
    auto* d_lskv = r.get<float>(lskv.size());
    auto* d_lsg = r.get<float>(lsg.size());
    write_dev(q, d_lskv, lskv);
    write_dev(q, d_lsg, lsg);

    const auto cr4 = at::commit_compressed_tree_path(q, hist4.c, at::CompRows(d_tc4, TREE_ROWS), d_tskv, d_tsg, tree,
                                                     accepted, n_keep, pos0);
    const auto lr4 = at::commit_compressed_source(q, lin4.c, d_lskv, d_lsg, cn, kn, pos0, n_keep, eps, sc, sik, sp, IdxKProj{&q});
    const auto cr16 = at::commit_compressed_tree_path(q, hist16.c, at::CompRows(d_tc16), d_tskv, d_tsg, tree,
                                                      accepted, n_keep, pos0);
    const auto lr16 = at::commit_compressed_source(q, lin16.c, d_lskv, d_lsg, cn, kn, pos0, n_keep, eps, sc, sik, sp, IdxKProj{&q});
    q.wait();

    const size_t live = static_cast<size_t>((pos0 + n_keep) / ratio);
    check(cr4.first_row == lr4.first_row && cr4.num_rows == lr4.num_rows && cr4.num_rows > 0 &&
          cr16.first_row == lr16.first_row && cr16.num_rows == lr16.num_rows,
          "commit_compressed_tree_path range matches linear commit range");
    const size_t max_rows_sz = static_cast<size_t>(max_rows);
    auto s_tree4 = read_dev(q, hist4.c.fp4_slab, hist4.c.fp4_layout.total_bytes);
    auto s_lin4 = read_dev(q, lin4.c.fp4_slab, lin4.c.fp4_layout.total_bytes);
    const uint64_t cdiff = slab_plane_byte_diffs(s_tree4.data(), s_lin4.data(), max_rows_sz, 0, live);
    check(cdiff == 0, "commit_compressed_tree_path FP4 slab rows equal linear commit_compressed_source (packed_diff=0)");

    auto f_tree16 = read_dev(q, hist16.c.rows_f16, live * 640);
    auto f_lin16 = read_dev(q, lin16.c.rows_f16, live * 640);
    check(bit_diffs_hf(f_tree16, f_lin16) == 0, "commit_compressed_tree_path FP16 rows diff_bits=0 vs linear commit");
    if (ratio == 2) {
        check(bit_diffs_f32(read_dev(q, hist4.c.pending_kv, 512), read_dev(q, lin4.c.pending_kv, 512)) == 0 &&
              bit_diffs_f32(read_dev(q, hist4.c.pending_gate, 512), read_dev(q, lin4.c.pending_gate, 512)) == 0,
              "commit_compressed_tree_path pending FP32 pair matches linear commit");
    }
    std::printf("[w31] tree_commit ratio=%d n_keep=%d committed_rows=%d packed_diff=%llu verify_rel=%.3e rel_nt=%.3e cos_orig=%.6f\n",
                ratio, n_keep, cr4.num_rows, static_cast<unsigned long long>(cdiff), vrel, vrel_nt, vcos);
}

void test_tree_fp4(Rig& r) {
    // spec = 5 nodes: parents {-1, 0, 1, 2, 1} -> depths {0, 1, 2, 3, 2}.
    const at::Dsv41TreeMask tree = at::make_tree_mask({-1, 0, 1, 2, 1});
    const int acc3[3] = {0, 1, 4};       // path 0 -> 1 -> 4 (depths 0,1,2; length 3)
    const int acc4[4] = {0, 1, 2, 3};    // path 0 -> 1 -> 2 -> 3 (depths 0,1,2,3; length 4)
    run_tree_case(r, 2, tree, 3, acc3);   // ratio 2: 1 committed row + odd-end pending update
    run_tree_case(r, 1, tree, 4, acc4);   // ratio 1: 4 committed rows
}

// ---------------------------------------------------------------------------------------------
// 6. wide_attn FP4 (slots = 1..4, one slab base pointer per slot)
// ---------------------------------------------------------------------------------------------
void test_wide_attn_fp4_slots_1_to_4(Rig& r) {
    sycl::queue& q = r.q;
    constexpr int SMAX = 4, W_ROWS = 1024, RATIO = 2;
    std::vector<SlabBundle> slabs;
    for (int m = 0; m < SMAX; ++m) slabs.push_back(make_slab_bundle(r, W_ROWS, 11100u + static_cast<uint32_t>(m) * 31u));

    at::WideAttnSlots b4{}, b16d{}, b16o{};
    std::vector<std::vector<hf>> init_rings;
    for (int m = 0; m < SMAX; ++m) {
        auto* ring = r.get<hf>(size_t(at::kSwa) * at::kHeadDim);
        auto rh = rand_halfs(size_t(at::kSwa) * at::kHeadDim, 11200u + static_cast<uint32_t>(m), 1.0f);
        write_dev(q, ring, rh);
        init_rings.push_back(rh);
        const int pos = 1024 + 2 * m;
        const int nc = (pos + 1) / RATIO;

        b4.ring_f16[m] = b16d.ring_f16[m] = b16o.ring_f16[m] = ring;
        b4.comp_rows_f16[m] = nullptr;
        b16d.comp_rows_f16[m] = slabs[size_t(m)].d_deq_hf;
        b16o.comp_rows_f16[m] = slabs[size_t(m)].d_orig_hf;
        b4.fp4.slab[m] = slabs[size_t(m)].d_slab;
        b4.pos[m] = b16d.pos[m] = b16o.pos[m] = pos;
        b4.prev[m] = b16d.prev[m] = b16o.prev[m] = std::min(pos, at::kSwa - 1);
        b4.k_sel[m] = b16d.k_sel[m] = b16o.k_sel[m] = 256;
        b4.n_comp[m] = b16d.n_comp[m] = b16o.n_comp[m] = nc;
    }
    b4.fp4.rows = W_ROWS;
    b16d.fp4.rows = 0;
    b16o.fp4.rows = 0;

    auto q_rot = rand_floats(size_t(SMAX) * at::kHeads * at::kHeadDim, 11301, 1.0f);
    auto kv_rot = rand_floats(size_t(SMAX) * at::kHeadDim, 11401, 1.0f);
    auto sinks = rand_floats(at::kHeads, 11501, 1.0f, -2.0f);
    auto* d_q = r.get<float>(q_rot.size());
    auto* d_kv = r.get<float>(kv_rot.size());
    auto* d_sinks = r.get<float>(sinks.size());
    auto* scratch = r.get<hf>(size_t(SMAX) * at::kSwa * at::kHeadDim);
    write_dev(q, d_q, q_rot);
    write_dev(q, d_kv, kv_rot);
    write_dev(q, d_sinks, sinks);

    const size_t on = size_t(at::kHeads) * at::kHeadDim;
    for (int M = 1; M <= 4; ++M) {
        auto s4 = b4, s16d = b16d, s16o = b16o;
        auto topk = make_topk(static_cast<size_t>(M), at::kTopK, 256, 256, 11600u + static_cast<uint32_t>(M));
        auto* d_top = r.get<int32_t>(topk.size());
        write_dev(q, d_top, topk);
        auto* o4 = r.get<float>(size_t(M) * on);
        auto* o16d = r.get<float>(size_t(M) * on);
        auto* o16o = r.get<float>(size_t(M) * on);

        const auto restore_rings = [&]() {
            for (int m = 0; m < SMAX; ++m) write_dev(q, b4.ring_f16[m], init_rings[size_t(m)]);
        };
        restore_rings();
        check(at::attend_and_update_window_dpas_wide(q, s4, d_q, d_kv, d_sinks, d_top, M, RATIO, scratch, o4,
                                                     at::MlaDpasVariant::H32_SPLIT_SLM),
              "attend_and_update_window_dpas_wide FP4 returned true");
        auto ring_after4 = read_dev(q, s4.ring_f16[0], size_t(at::kSwa) * at::kHeadDim);
        restore_rings();
        check(at::attend_and_update_window_dpas_wide(q, s16d, d_q, d_kv, d_sinks, d_top, M, RATIO, scratch, o16d,
                                                     at::MlaDpasVariant::H32_SPLIT_SLM),
              "attend_and_update_window_dpas_wide FP16-deq returned true");
        restore_rings();
        check(at::attend_and_update_window_dpas_wide(q, s16o, d_q, d_kv, d_sinks, d_top, M, RATIO, scratch, o16o,
                                                     at::MlaDpasVariant::H32_SPLIT_SLM),
              "attend_and_update_window_dpas_wide FP16-orig returned true");
        q.wait();

        const auto h4 = read_dev(q, o4, size_t(M) * on);
        const auto h16d = read_dev(q, o16d, size_t(M) * on);
        const auto h16o = read_dev(q, o16o, size_t(M) * on);
        auto ring_after16 = read_dev(q, s16o.ring_f16[0], size_t(at::kSwa) * at::kHeadDim);
        double max_r = 0.0, min_c = 1.0;
        for (int m = 0; m < M; ++m) {
            std::vector<float> a(h4.begin() + static_cast<std::ptrdiff_t>(size_t(m) * on),
                                 h4.begin() + static_cast<std::ptrdiff_t>(size_t(m + 1) * on));
            std::vector<float> b(h16d.begin() + static_cast<std::ptrdiff_t>(size_t(m) * on),
                                 h16d.begin() + static_cast<std::ptrdiff_t>(size_t(m + 1) * on));
            std::vector<float> c(h16o.begin() + static_cast<std::ptrdiff_t>(size_t(m) * on),
                                 h16o.begin() + static_cast<std::ptrdiff_t>(size_t(m + 1) * on));
            max_r = std::max(max_r, rel_l2(a, b));
            min_c = std::min(min_c, cos_sim(a, c));
        }
        check(all_finite(h4) && max_r <= 1e-5, "wide_attn FP4 slots M matches FP16-dequant oracle (relL2 <= 1e-5)");
        check(min_c >= 0.95, "wide_attn FP4 close to unquantized FP16 output (per-slot cos >= 0.95)");
        check(bit_diffs_hf(ring_after4, ring_after16) == 0, "wide_attn ring updates identical between FP4 and FP16 runs");
        std::printf("[w31] wide_attn M=%d max_rel_l2_deq=%.3e min_cos_orig=%.6f\n", M, max_r, min_c);
    }
}
} // namespace

int main() try {
    Rig r;
    test_commit_and_fp16_and_bounds(r);
    test_topk_fp4(r);
    test_grouped_mla_dpas_fp4(r);
    test_ragged_h64_fp4(r);
    test_wide_direct_h64_fp4(r);
    test_tree_fp4(r);
    test_wide_attn_fp4_slots_1_to_4(r);
    r.q.wait_and_throw();
    std::printf("W31_KV_FP4_ATTN_GPU %s checks=%llu failures=%llu\n",
                g_failures ? "FAIL" : "PASS",
                static_cast<unsigned long long>(g_checks), static_cast<unsigned long long>(g_failures));
    return g_failures ? 1 : 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "W31_KV_FP4_ATTN_GPU FAIL exception: %s\n", e.what());
    return 2;
}

#endif
