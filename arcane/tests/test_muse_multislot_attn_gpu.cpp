// Decoupled GPU 0-ULP parity test for Wave-2AN Muse Glimmer 1.5 multi-slot attention
// (muse_glimmer_multislot.hpp: QkPrepWideKernel + MuseGqa16WidePartKernel + MuseGqa16WideMergeKernel).
// Compiles WITHOUT umbrella headers (muse_glimmer_graph.hpp / xe2_gemv.hpp) for fast <60s ocloc link.
#include "muse_glimmer_multislot.hpp"
#include "gemma4_swa_kv_ring.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <tuple>
#include <vector>

using namespace b70;
using namespace b70::muse;
using hf = sycl::half;

namespace {

constexpr int kSlots = 8;
constexpr int kHeads = 32;
constexpr int kKvHeads = 2;
constexpr int kHeadDim = 128;
constexpr int kKvDim = kKvHeads * kHeadDim;  // 256
constexpr int kSwaWindow = 2048;

int g_cases = 0;
int g_diffs = 0;

template <class T>
T* alloc_shared(sycl::queue& q, size_t n) {
    T* p = sycl::malloc_shared<T>(n, q);
    if (!p) throw std::bad_alloc();
    return p;
}

template <bool Q8>
void run_case(sycl::queue& q, const int* slot_ids, const int* logical, int B, bool swa, const char* tag) {
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(q, b70::detail::kGqaSplitkRowCapFloats);
    ++g_cases;
    const int W = swa ? kSwaWindow : 0;
    const int cap = swa ? gemma4_ring::ring_cap(kSwaWindow) : 0;
    const size_t raw_rows = swa ? size_t(2) * size_t(cap) : size_t(4120);
    // Use SlotKvLayout padding so odd row counts stay 64 B scale-aligned per slot.
    const SlotKvLayout layout{kSlots, int(raw_rows), kKvDim, Q8};
    if (!layout.valid()) {
        std::printf("FAIL %s: invalid SlotKvLayout\n", tag);
        ++g_diffs;
        return;
    }
    const size_t rows = layout.kv_rows_pad4();
    const size_t n = layout.total_kv_elems();
    const size_t ns = layout.total_sc_elems();

    std::mt19937 rng(0x20261227u + uint32_t(B * 17) + uint32_t(swa ? 3 : 0) + uint32_t(Q8 ? 5 : 0));
    std::normal_distribution<float> dist(0.0f, 1.0f);

    struct Set {
        hf *k = nullptr, *v = nullptr, *ks = nullptr, *vs = nullptr;
        int8_t *kq = nullptr, *vq = nullptr;
        float *Q = nullptr, *K = nullptr, *V = nullptr, *O = nullptr;
    } x[2];
    for (auto& a : x) {
        if (Q8) {
            a.kq = alloc_shared<int8_t>(q, n);
            a.vq = alloc_shared<int8_t>(q, n);
            a.ks = alloc_shared<hf>(q, ns);
            a.vs = alloc_shared<hf>(q, ns);
        } else {
            a.k = alloc_shared<hf>(q, n);
            a.v = alloc_shared<hf>(q, n);
        }
        a.Q = alloc_shared<float>(q, size_t(kSlots) * kHeads * kHeadDim);
        a.K = alloc_shared<float>(q, size_t(kSlots) * kKvDim);
        a.V = alloc_shared<float>(q, size_t(kSlots) * kKvDim);
        a.O = alloc_shared<float>(q, size_t(kSlots) * kHeads * kHeadDim);
        std::memset(a.O, 0xCC, size_t(kSlots) * kHeads * kHeadDim * sizeof(float));
    }

    // Poison every row with NaN first so any accidental stale/out-of-window/cross-slot read explodes.
    const hf qnan_h = sycl::bit_cast<hf>(uint16_t(0x7e00u));
    if (Q8) {
        for (size_t i = 0; i < n; ++i) { x[0].kq[i] = x[1].kq[i] = -127; x[0].vq[i] = x[1].vq[i] = 127; }
        for (size_t i = 0; i < ns; ++i) { x[0].ks[i] = x[1].ks[i] = qnan_h; x[0].vs[i] = x[1].vs[i] = qnan_h; }
    } else {
        for (size_t i = 0; i < n; ++i) { x[0].k[i] = x[1].k[i] = qnan_h; x[0].v[i] = x[1].v[i] = qnan_h; }
    }

    // Populate ONLY the visible [lo, phys) history rows (and their ring twins if mirrored) for each active slot.
    std::vector<float> pool(1u << 16);
    for (auto& f : pool) f = dist(rng);
    int phys[kMaxWideSlots]{};
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        const int lp = logical[b];
        phys[b] = swa ? (lp - gemma4_ring::ring_shift(lp, kSwaWindow, cap)) : lp;
        const int vis_lo = swa ? std::max(0, phys[b] - kSwaWindow) : 0;
        const size_t base_row = size_t(s) * rows;
        for (int r = vis_lo; r < phys[b]; ++r) {
            const auto fill_row = [&](int rr) {
                const size_t off = (base_row + size_t(rr)) * kKvDim;
                for (int c = 0; c < kKvDim; ++c) {
                    const float kf = pool[((off + c) * 31u + uint32_t(s * 131 + r)) & 0xffffu];
                    const float vf = pool[((off + c) * 17u + uint32_t(s * 97 + r + 5)) & 0xffffu];
                    if (Q8) {
                        x[0].kq[off + c] = x[1].kq[off + c] = static_cast<int8_t>(std::clamp(int(std::lrint(kf * 32.0f)), -127, 127));
                        x[0].vq[off + c] = x[1].vq[off + c] = static_cast<int8_t>(std::clamp(int(std::lrint(vf * 32.0f)), -127, 127));
                    } else {
                        x[0].k[off + c] = x[1].k[off + c] = hf(kf);
                        x[0].v[off + c] = x[1].v[off + c] = hf(vf);
                    }
                }
                if (Q8) {
                    const size_t soff = off / 32;
                    for (int g = 0; g < kKvDim / 32; ++g) {
                        const hf ks_v = hf(0.01f + 0.0005f * float((r + g + s) % 41));
                        const hf vs_v = hf(0.02f + 0.0005f * float((r + g + s) % 37));
                        x[0].ks[soff + g] = x[1].ks[soff + g] = ks_v;
                        x[0].vs[soff + g] = x[1].vs[soff + g] = vs_v;
                    }
                }
            };
            fill_row(r);
            if (swa) {
                const int twin = r < cap ? r + cap : r - cap;
                if (twin >= 0 && size_t(twin) < raw_rows) fill_row(twin);
            }
        }
    }

    for (size_t i = 0; i < size_t(B) * kHeads * kHeadDim; ++i) x[0].Q[i] = x[1].Q[i] = dist(rng);
    for (size_t i = 0; i < size_t(B) * kKvDim; ++i) {
        x[0].K[i] = x[1].K[i] = dist(rng);
        x[0].V[i] = x[1].V[i] = dist(rng);
    }
    float* nq = alloc_shared<float>(q, kHeadDim);
    float* nk = alloc_shared<float>(q, kHeadDim);
    for (int i = 0; i < kHeadDim; ++i) {
        nq[i] = 1.0f + 0.1f * dist(rng);
        nk[i] = 1.0f + 0.1f * dist(rng);
    }

    WideSlotTable t{};
    const char* err = nullptr;
    if (!build_wide_slot_table(t, slot_ids, logical, phys, B, kHeads, W, rows, true, &err)) {
        std::printf("FAIL %s: build_wide_slot_table: %s\n", tag, err ? err : "unknown");
        ++g_diffs;
        return;
    }

    const float attn_scale = 1.0f / std::sqrt(float(kHeadDim));
    auto& a = x[0];
    WideKv kv{a.k, a.v, a.kq, a.ks, a.vq, a.vs};
    const auto t0 = std::chrono::steady_clock::now();
    launch_qk_prep_wide<Q8>(q, a.Q, a.K, a.V, nq, nk, kv, t, kHeads, kKvHeads, kHeadDim, 1e-5f, swa, 5e5f, cap);
    launch_muse_gqa16_wide<Q8>(q, splitk_ws, a.Q, kv, a.O, t, kHeads, kKvHeads, kHeadDim, attn_scale);
    q.wait_and_throw();
    const double wide_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();

    auto& r = x[1];
    int splitk_refs = 0;
    const auto r0 = std::chrono::steady_clock::now();
    for (int b = 0; b < B; ++b) {
        const size_t o = size_t(slot_ids[b]) * rows * kKvDim;
        const size_t os = o / 32;
        float* Q = r.Q + size_t(b) * kHeads * kHeadDim;
        float* K = r.K + size_t(b) * kKvDim;
        float* V = r.V + size_t(b) * kKvDim;
        float* O = r.O + size_t(b) * kHeads * kHeadDim;
        hf* k_f = Q8 ? nullptr : r.k + o;
        hf* v_f = Q8 ? nullptr : r.v + o;
        int8_t* k_q = Q8 ? r.kq + o : nullptr;
        int8_t* v_q = Q8 ? r.vq + o : nullptr;
        hf* k_s = Q8 ? r.ks + os : nullptr;
        hf* v_s = Q8 ? nullptr : nullptr;
        if (Q8) v_s = r.vs + os;
        if (!Q8) {
            launch_qk_prep(q, Q, K, V, nq, nk, k_f, v_f, 1, kHeads, kKvHeads, kHeadDim, 1e-5f, swa, logical[b], 5e5f, phys[b], cap);
        } else {
            launch_head_rmsnorm(q, Q, nq, 1, kHeads, kHeadDim, 1e-5f);
            launch_head_rmsnorm(q, K, nk, 1, kKvHeads, kHeadDim, 1e-5f);
            if (swa) {
                launch_rope(q, Q, 1, kHeads, kHeadDim, kHeadDim, logical[b], 5e5f, false);
                launch_rope(q, K, 1, kKvHeads, kHeadDim, kHeadDim, logical[b], 5e5f, false);
            }
            launch_kv_write_q8(q, K, V, k_q, k_s, v_q, v_s, 1, phys[b], kKvHeads, kHeadDim);
            if (swa) gemma4_ring::launch_mirror(q, true, k_q, v_q, k_s, v_s, phys[b], 1, cap, kKvDim);
        }
        if (try_launch_muse_gqa16<Q8>(q, splitk_ws, Q, k_f, v_f, k_q, k_s, v_q, v_s, O, 1, phys[b], kHeads, kKvHeads, kHeadDim, attn_scale, W, nullptr, Schedule::Serial)) {
            ++splitk_refs;
        } else {
            launch_gqa_attn_kernel<Q8, 16, false>(q, Q, k_f, v_f, k_q, k_s, v_q, v_s, O, 1, phys[b], nullptr, nullptr, 0, kHeads, kKvHeads, kHeadDim, attn_scale, W);
        }
        q.wait_and_throw();
    }
    const double ref_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - r0).count();

    int case_diffs = 0;
    auto cmp = [&](const char* what, const void* p, const void* c, size_t bytes) {
        if (std::memcmp(p, c, bytes) != 0) {
            ++case_diffs;
            ++g_diffs;
            std::printf("  DIFF %s %s\n", tag, what);
        }
    };
    cmp("Q", a.Q, r.Q, size_t(B) * kHeads * kHeadDim * sizeof(float));
    cmp("K", a.K, r.K, size_t(B) * kKvDim * sizeof(float));
    if (Q8) {
        cmp("k_q8", a.kq, r.kq, n);
        cmp("v_q8", a.vq, r.vq, n);
        cmp("k_sc", a.ks, r.ks, ns * sizeof(hf));
        cmp("v_sc", a.vs, r.vs, ns * sizeof(hf));
    } else {
        cmp("k_f16", a.k, r.k, n * sizeof(hf));
        cmp("v_f16", a.v, r.v, n * sizeof(hf));
    }
    double mag = 0.0;
    bool all_fin = true;
    for (int b = 0; b < B; ++b) {
        char lbl[48];
        std::snprintf(lbl, sizeof(lbl), "out[b=%d,slot=%d,pos=%d]", b, slot_ids[b], logical[b]);
        cmp(lbl, a.O + size_t(b) * kHeads * kHeadDim, r.O + size_t(b) * kHeads * kHeadDim, kHeads * kHeadDim * sizeof(float));
        for (int i = 0; i < kHeads * kHeadDim; ++i) {
            const float v = a.O[size_t(b) * kHeads * kHeadDim + i];
            mag += std::fabs(v);
            all_fin = all_fin && std::isfinite(v);
        }
    }
    if (!all_fin || mag == 0.0) {
        ++case_diffs;
        ++g_diffs;
        std::printf("  DEGENERATE %s all_fin=%d mag=%.6g\n", tag, int(all_fin), mag);
    }
    std::printf("%s %s B=%d splitK=%d short=%d mean|O|=%.4f wide=%.1fus ref=%.1fus\n",
                case_diffs == 0 ? "PASS" : "FAIL", tag, B, splitk_refs, B - splitk_refs,
                mag / double(B * kHeads * kHeadDim), wide_us, ref_us);

    for (auto& z : x) {
        for (void* p : {(void*)z.k, (void*)z.v, (void*)z.ks, (void*)z.vs, (void*)z.kq, (void*)z.vq,
                        (void*)z.Q, (void*)z.K, (void*)z.V, (void*)z.O}) {
            if (p) sycl::free(p, q);
        }
    }
    sycl::free(nq, q);
    sycl::free(nk, q);
}

}  // namespace

int main() {
    sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
    const auto dev = q.get_device();
    std::printf("DEVICE: %s | in_order=%d\n",
                dev.get_info<sycl::info::device::name>().c_str(), int(q.is_in_order()));
    if (!q.is_in_order()) {
        std::printf("FAIL: queue must be in-order\n");
        return 1;
    }

    const int perm8[8] = {5, 2, 7, 0, 3, 6, 1, 4};
    const int perm4[4] = {7, 2, 5, 0};
    const int pos_b1[1] = {2050};
    const int pos_b2[2] = {3000, 9};
    const int pos_b4[4] = {0, 126, 4090, 4110};
    const int pos_b5[5] = {1, 127, 128, 2048, 4096};
    const int pos_full8[8] = {0, 1, 126, 127, 128, 700, 2047, 4099};
    const int pos_wrap8[8] = {0, 126, 127, 128, 4090, 4095, 4096, 4110};
    const int pos_short8[8] = {0, 1, 2, 3, 16, 17, 64, 126};

    // Full attention (FP16 & Q8_0) across B=1,2,4,5,8 + all-short.
    run_case<false>(q, perm8, pos_b1, 1, false, "b1_full_f16");
    run_case<true>(q, perm8, pos_b1, 1, false, "b1_full_q8");
    run_case<false>(q, perm4, pos_b2, 2, false, "b2_full_f16");
    run_case<true>(q, perm4, pos_b2, 2, false, "b2_full_q8");
    run_case<false>(q, perm4, pos_b4, 4, false, "b4_full_f16");
    run_case<true>(q, perm4, pos_b4, 4, false, "b4_full_q8");
    run_case<false>(q, perm8, pos_b5, 5, false, "b5_full_f16");
    run_case<true>(q, perm8, pos_b5, 5, false, "b5_full_q8");
    run_case<false>(q, perm8, pos_full8, 8, false, "b8_mixed_full_f16");
    run_case<true>(q, perm8, pos_full8, 8, false, "b8_mixed_full_q8");
    run_case<false>(q, perm8, pos_short8, 8, false, "b8_short_full_f16");
    run_case<true>(q, perm8, pos_short8, 8, false, "b8_short_full_q8");

    // SWA ring with NaN-poisoned old/unwritten slots across wrap boundary (4090..4110).
    run_case<false>(q, perm8, pos_b1, 1, true, "b1_ring_f16");
    run_case<true>(q, perm8, pos_b1, 1, true, "b1_ring_q8");
    run_case<false>(q, perm4, pos_b4, 4, true, "b4_ring_wrap_f16");
    run_case<true>(q, perm4, pos_b4, 4, true, "b4_ring_wrap_q8");
    run_case<false>(q, perm8, pos_wrap8, 8, true, "b8_ring_wrap_f16");
    run_case<true>(q, perm8, pos_wrap8, 8, true, "b8_ring_wrap_q8");

    std::printf("MUSE_MULTISLOT_ATTN_GPU cases=%d diffs=%d %s\n", g_cases, g_diffs, g_diffs == 0 ? "PASS" : "FAIL");
    return g_diffs == 0 ? 0 : 1;
}
