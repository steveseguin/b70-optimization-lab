// Issue #499 (Wave-22R): Qwen4 wide slot_ctx up to 1M, Card-4 0-ULP check of the UNCHANGED shared wide K/V
// kernels at element offsets > 2^31 (and > 2^32). A Level Zero VA range of 8 slots x 1,048,576 rows is reserved per
// K/V/scale buffer; only slot 7 rows [0, 262144) and slot 3 rows [0, 1048576) get physical pages (one unique page per
// mapped address: NEO faults on a physical page mapped at several VAs, see the .py note). Slots 0-2 and 4-6 stay
// unmapped, so a wrapped offset faults or misreads. Linear single-slot USM references get the same position-hash fill.
//   write: launch_kv_write_wide_{f16,q8} at (slot 7, pos 262143) + (slot 3, pos 1048575) vs launch_kv_write_{f16,q8}
//          at pos0 on the linear references (memcmp of K/V rows, Q8 scales, and the untouched neighbour row);
//   attn : launch_gqa_attn_wide_impl vs per-row launch_gqa_attn_kernel<.., WIDE=false>; GqaFlashDecode256WideKernel
//          <.., 8/4> and launch_qsa_attn_wide (generic B<=2 path) vs per-row d_slot = 0 on the linear references.
#include "xe2_ops.hpp"
#include "xe2_vmm_kv.hpp"
#include "qwen4_wide_ctx.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace vd = b70::vmm_detail;

constexpr int SLOTS = 8, SLOT_CTX = 1048576, HD = 256;
constexpr int32_t ROW_SLOT[2] = {7, 3};
constexpr int32_t ROW_POS[2] = {262143, 1048575};
int g_fail = 0, g_checks = 0;

void expect(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) { ++g_fail; std::printf("FAIL %s\n", what.c_str()); }
    else std::printf("PASS %s\n", what.c_str());
}

std::vector<uint8_t> download(sycl::queue& q, const void* src, size_t bytes) {
    auto* tmp = sycl::malloc_device<uint8_t>(bytes, q);
    auto* d = tmp;
    const auto* s = static_cast<const uint8_t*>(src);
    q.parallel_for(sycl::range<1>(bytes), [=](sycl::id<1> i) { d[i] = s[i]; }).wait_and_throw();
    std::vector<uint8_t> h(bytes);
    q.memcpy(h.data(), tmp, bytes).wait();
    sycl::free(tmp, q);
    return h;
}

// Deterministic content from the in-slot element index, so a VMM slot and a linear buffer get identical bytes.
// kind 0: FP16 in [-1, 1]; 1: int8 in [-127, 127]; 2: positive FP16 Q8 block scales.
void hfill(sycl::queue& q, void* dst, size_t n, uint64_t seed, int kind) {
    auto hash = [](uint64_t x) {
        x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
        x = (x ^ (x >> 27)) * 0x94D049BB133111EBull; return x ^ (x >> 31);
    };
    if (kind == 1) {
        auto* d = static_cast<int8_t*>(dst);
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            d[i] = static_cast<int8_t>(static_cast<int>(hash(seed ^ (i[0] * 0x100000001B3ull)) % 255u) - 127);
        }).wait_and_throw();
    } else {
        auto* d = static_cast<sycl::half*>(dst);
        const float lo = kind == 0 ? -1.0f : 0.001f, span = kind == 0 ? 2.0f : 0.019f;
        q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
            const float u = static_cast<float>(hash(seed ^ (i[0] * 0x100000001B3ull)) >> 40) * (1.0f / 16777216.0f);
            d[i] = sycl::half(lo + span * u);
        }).wait_and_throw();
    }
}

// One K, V or scale buffer: VA for SLOTS slot contexts; only slots 7 [0, 262144) and 3 [0, 1048576) get
// (unique) physical pages. Slots 0, 1, 2, 4, 5, 6 stay unmapped, so a wrapped offset faults or misreads.
struct SlotVA {
    vd::Api& api;
    vd::Native& nat;
    size_t row, slot_bytes, va = 0;
    void* base = nullptr;
    std::vector<std::pair<void*, ze_physical_mem_handle_t>> maps;

    SlotVA(vd::Api& a, vd::Native& n, size_t row_bytes) : api(a), nat(n), row(row_bytes) {
        slot_bytes = qwen4_wide_ctx::extent(1, SLOT_CTX, row);
        if (slot_bytes % nat.page) throw std::runtime_error("slot bytes not page aligned");
        va = qwen4_wide_ctx::extent(SLOTS, SLOT_CTX, row);
        vd::check(api.zeVirtualMemReserve_fn(nat.ctx, nullptr, va, &base), "zeVirtualMemReserve");
    }
    void map_slot(int slot, int rows) {
        const size_t pages = vd::round_up(qwen4_wide_ctx::extent(1, rows, row), nat.page) / nat.page;
        ze_physical_mem_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_PHYSICAL_MEM_DESC;
        desc.flags = ZE_PHYSICAL_MEM_FLAG_ALLOCATE_ON_DEVICE;
        desc.size = nat.page;
        for (size_t i = 0; i < pages; ++i) {
            ze_physical_mem_handle_t h = nullptr;
            vd::check(api.zePhysicalMemCreate_fn(nat.ctx, nat.dev, &desc, &h), "zePhysicalMemCreate");
            void* at = slot_ptr(slot) + i * nat.page;
            vd::check(api.zeVirtualMemMap_fn(nat.ctx, at, nat.page, h, 0, ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE),
                      "zeVirtualMemMap");
            maps.emplace_back(at, h);
            vd::check(api.zeVirtualMemSetAccessAttribute_fn(nat.ctx, at, nat.page,
                      ZE_MEMORY_ACCESS_ATTRIBUTE_READWRITE), "zeVirtualMemSetAccessAttribute");
        }
    }
    uint8_t* slot_ptr(int slot) const { return static_cast<uint8_t*>(base) + static_cast<size_t>(slot) * slot_bytes; }
    template <class T> T* ptr() const { return static_cast<T*>(base); }
    ~SlotVA() {   // VmmKvPool::close order: unmap, free VA, destroy pages (caller waited on the queue)
        for (auto it = maps.rbegin(); it != maps.rend(); ++it) api.zeVirtualMemUnmap_fn(nat.ctx, it->first, nat.page);
        if (base) api.zeVirtualMemFree_fn(nat.ctx, base, va);
        for (auto& m : maps) api.zePhysicalMemDestroy_fn(nat.ctx, m.second);
    }
};

template <bool Q8>
void run_geometry(sycl::queue& q, vd::Api& api, vd::Native& nat, int nkv, int nh, std::mt19937& rng) {
    const int kv_dim = nkv * HD, B = 2;
    const char* dt = Q8 ? "q8_0" : "f16";
    const size_t row = Q8 ? size_t(kv_dim) : size_t(kv_dim) * 2, sc_row = size_t(kv_dim) / 32 * 2;
    const size_t rows_of[2] = {size_t(ROW_POS[0]) + 1, size_t(ROW_POS[1]) + 1};
    SlotVA K(api, nat, row), V(api, nat, row);
    std::unique_ptr<SlotVA> KS, VS;
    if (Q8) { KS = std::make_unique<SlotVA>(api, nat, sc_row); VS = std::make_unique<SlotVA>(api, nat, sc_row); }
    std::vector<SlotVA*> all{&K, &V};
    if (Q8) { all.push_back(KS.get()); all.push_back(VS.get()); }
    // Linear single-slot references: ref[m] holds rows_of[m] rows with the same hash content as slot ROW_SLOT[m].
    std::vector<uint8_t*> ref[2];
    size_t phys = 0;
    for (size_t i = 0; i < all.size(); ++i) {
        const int kind = i >= 2 ? 2 : (Q8 ? 1 : 0);
        const size_t esz = kind == 1 ? 1 : 2, per_row = all[i]->row / esz;
        for (int m = 0; m < 2; ++m) {
            all[i]->map_slot(ROW_SLOT[m], ROW_POS[m] + 1);
            hfill(q, all[i]->slot_ptr(ROW_SLOT[m]), rows_of[m] * per_row, 499 + i, kind);
            ref[m].push_back(sycl::malloc_device<uint8_t>(rows_of[m] * all[i]->row, q));
            hfill(q, ref[m].back(), rows_of[m] * per_row, 499 + i, kind);
        }
        phys += all[i]->maps.size() * nat.page;
    }
    const size_t off7 = (static_cast<size_t>(ROW_SLOT[0]) * SLOT_CTX + ROW_POS[0]) * kv_dim;
    const size_t off3 = (static_cast<size_t>(ROW_SLOT[1]) * SLOT_CTX + ROW_POS[1]) * kv_dim + kv_dim - 1;
    std::printf("GEOM dtype=%s nkv=%d nh=%d kv_dim=%d slots=%d slot_ctx=%d va_per_buffer=%.1f GiB vmm_phys=%.0f MiB "
                "elem_off_slot7=%zu elem_off_slot3_max=%zu byte_off_slot7=%zu (>2^31 elems: %d/%d, >2^32: %d/%d)\n",
                dt, nkv, nh, kv_dim, SLOTS, SLOT_CTX, K.va / 1073741824.0, phys / 1048576.0, off7, off3,
                off7 * (Q8 ? 1 : 2), off7 > (1ULL << 31), off3 >= (1ULL << 31), off7 > (1ULL << 32), off3 > (1ULL << 32));

    std::uniform_real_distribution<float> d(-1.f, 1.f);
    std::vector<float> hk(size_t(B) * kv_dim), hv(size_t(B) * kv_dim), hq(size_t(B) * nh * HD);
    for (auto& x : hk) x = d(rng);
    for (auto& x : hv) x = d(rng);
    for (auto& x : hq) x = d(rng);
    float* dk = sycl::malloc_device<float>(hk.size(), q);
    float* dv = sycl::malloc_device<float>(hv.size(), q);
    float* dq = sycl::malloc_device<float>(hq.size(), q);
    int32_t* d_slot = sycl::malloc_device<int32_t>(B, q);
    int32_t* d_zero = sycl::malloc_device<int32_t>(B, q);
    int32_t* d_pos = sycl::malloc_device<int32_t>(B, q);
    const int32_t zero[2] = {0, 0};
    q.memcpy(dk, hk.data(), hk.size() * 4).wait();
    q.memcpy(dv, hv.data(), hv.size() * 4).wait();
    q.memcpy(dq, hq.data(), hq.size() * 4).wait();
    q.memcpy(d_slot, ROW_SLOT, sizeof(ROW_SLOT)).wait();
    q.memcpy(d_zero, zero, sizeof(zero)).wait();
    q.memcpy(d_pos, ROW_POS, sizeof(ROW_POS)).wait();

    // ---- write: wide at (slot 7, 262143) + (slot 3, 1048575) vs single-slot linear launch_kv_write at pos0 ----
    if constexpr (Q8) {
        launch_kv_write_wide_q8(q, dk, dv, K.ptr<int8_t>(), KS->ptr<sycl::half>(), V.ptr<int8_t>(),
                                VS->ptr<sycl::half>(), B, d_slot, d_pos, SLOT_CTX, nkv, HD);
        for (int m = 0; m < B; ++m)
            launch_kv_write_q8(q, dk + size_t(m) * kv_dim, dv + size_t(m) * kv_dim, (int8_t*)ref[m][0],
                               (sycl::half*)ref[m][2], (int8_t*)ref[m][1], (sycl::half*)ref[m][3], 1, ROW_POS[m], nkv, HD);
    } else {
        launch_kv_write_wide_f16(q, dk, dv, K.ptr<sycl::half>(), V.ptr<sycl::half>(), B, d_slot, d_pos,
                                 SLOT_CTX, nkv, HD);
        for (int m = 0; m < B; ++m)
            launch_kv_write_f16(q, dk + size_t(m) * kv_dim, dv + size_t(m) * kv_dim, (sycl::half*)ref[m][0],
                                (sycl::half*)ref[m][1], 1, ROW_POS[m], nkv, HD);
    }
    q.wait_and_throw();
    const char* names[4] = {"K", "V", "K_scale", "V_scale"};
    for (size_t i = 0; i < all.size(); ++i) {
        bool same = true;
        size_t bytes = 0;
        for (int m = 0; m < B; ++m) {
            const size_t at = size_t(ROW_POS[m]) * all[i]->row;
            const auto got = download(q, all[i]->slot_ptr(ROW_SLOT[m]) + at, all[i]->row);
            const auto want = download(q, ref[m][i] + at, all[i]->row);
            const auto before = download(q, ref[m][i] + at - all[i]->row, all[i]->row);   // untouched neighbour
            const auto got_before = download(q, all[i]->slot_ptr(ROW_SLOT[m]) + at - all[i]->row, all[i]->row);
            same &= got == want && got_before == before && got != before;
            bytes += got.size();
        }
        expect(same, std::string("write ") + dt + " " + names[i] + " kv_dim=" + std::to_string(kv_dim) +
                     " slot7@262143+slot3@1048575 vs linear launch_kv_write memcmp==0 (" + std::to_string(bytes) + " B)");
    }

    // ---- attention: high slots on VMM vs per-row single-slot linear references ----
    const size_t on = size_t(B) * nh * HD, ostride = size_t(nh) * HD;
    float* o_hi = sycl::malloc_device<float>(on, q);
    float* o_ref = sycl::malloc_device<float>(on, q);
    const float scale = 1.0f / 16.0f;
    struct Kv { const sycl::half *k16, *v16, *ks, *vs; const int8_t *k8, *v8; };
    auto kv_of = [&](uint8_t* k, uint8_t* v, uint8_t* ks, uint8_t* vs) {
        return Q8 ? Kv{nullptr, nullptr, (const sycl::half*)ks, (const sycl::half*)vs, (const int8_t*)k, (const int8_t*)v}
                  : Kv{(const sycl::half*)k, (const sycl::half*)v, nullptr, nullptr, nullptr, nullptr};
    };
    const Kv hi = kv_of((uint8_t*)K.base, (uint8_t*)V.base, Q8 ? (uint8_t*)KS->base : nullptr,
                        Q8 ? (uint8_t*)VS->base : nullptr);
    Kv lin[2];
    for (int m = 0; m < 2; ++m) lin[m] = kv_of(ref[m][0], ref[m][1], Q8 ? ref[m][2] : nullptr, Q8 ? ref[m][3] : nullptr);
    auto compare = [&](const std::string& path) {
        q.wait_and_throw();
        std::vector<float> a(on), b(on);
        q.memcpy(a.data(), o_hi, on * 4).wait();
        q.memcpy(b.data(), o_ref, on * 4).wait();
        bool nonzero = false, finite = true;
        for (float x : a) { nonzero |= (x != 0.0f); finite &= std::isfinite(x); }
        expect(nonzero && finite && std::memcmp(a.data(), b.data(), on * 4) == 0,
               "attn " + path + " " + dt + " kv_dim=" + std::to_string(kv_dim) + " nh=" + std::to_string(nh) +
               " seq=262144/1048576 slot7+slot3 vs linear 0-ULP memcmp==0");
    };
    auto poison = [&] { q.memset(o_hi, 0xff, on * 4).wait(); q.memset(o_ref, 0x7f, on * 4).wait(); };

    poison();
    launch_gqa_attn_wide_impl<Q8>(q, dq, hi.k16, hi.v16, hi.k8, hi.ks, hi.v8, hi.vs, o_hi, B, d_slot, d_pos,
                                  SLOT_CTX, nh, nkv, HD, scale);
    for (int m = 0; m < B; ++m)
        launch_gqa_attn_kernel<Q8, 16, false>(q, dq + m * ostride, lin[m].k16, lin[m].v16, lin[m].k8, lin[m].ks,
                                              lin[m].v8, lin[m].vs, o_ref + m * ostride, 1, ROW_POS[m], nullptr,
                                              nullptr, 0, nh, nkv, HD, scale, 0);
    compare("launch_gqa_attn_wide_impl vs launch_gqa_attn_kernel<WIDE=false>");

    auto wide_k = [&](auto nsg_c) {
        constexpr int NSG = decltype(nsg_c)::value;
        using WK = GqaFlashDecode256WideKernel<Q8, NSG>;
        const int groups = nh / NSG;
        poison();
        q.parallel_for(sycl::nd_range<1>(size_t(B) * groups * NSG * 16, NSG * 16),
                       WK{dq, hi.k16, hi.v16, hi.k8, hi.ks, hi.v8, hi.vs, o_hi, d_slot, d_pos, SLOT_CTX, nh, nkv,
                          nh / nkv, groups, scale});
        for (int m = 0; m < B; ++m)
            q.parallel_for(sycl::nd_range<1>(size_t(groups) * NSG * 16, NSG * 16),
                           WK{dq + m * ostride, lin[m].k16, lin[m].v16, lin[m].k8, lin[m].ks, lin[m].v8, lin[m].vs,
                              o_ref + m * ostride, d_zero + m, d_pos + m, SLOT_CTX, nh, nkv, nh / nkv, groups, scale});
        compare("GqaFlashDecode256WideKernel<NSG=" + std::to_string(NSG) + ">");
    };
    wide_k(std::integral_constant<int, 8>{});
    wide_k(std::integral_constant<int, 4>{});

    poison();
    launch_qsa_attn_wide<Q8>(q, dq, hi.k16, hi.v16, hi.k8, hi.ks, hi.v8, hi.vs, o_hi, B, d_slot, d_pos, SLOT_CTX, nh, nkv, scale);
    for (int m = 0; m < B; ++m)
        launch_qsa_attn_wide<Q8>(q, dq + m * ostride, lin[m].k16, lin[m].v16, lin[m].k8, lin[m].ks, lin[m].v8,
                                 lin[m].vs, o_ref + m * ostride, 1, d_zero + m, d_pos + m, SLOT_CTX, nh, nkv, scale);
    compare("launch_qsa_attn_wide (generic B<=2 path)");

    q.wait_and_throw();
    for (void* p : {(void*)dk, (void*)dv, (void*)dq, (void*)d_slot, (void*)d_zero, (void*)d_pos, (void*)o_hi, (void*)o_ref})
        sycl::free(p, q);
    for (auto& r : ref) for (auto* p : r) sycl::free(p, q);
}
}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        vd::Api api;
        vd::Native nat(q, api);
        std::printf("vmm page=%zu granularity=%zu\n", nat.page, nat.granularity);
        std::mt19937 rng(499);
        for (int nkv : {2, 4}) {
            run_geometry<false>(q, api, nat, nkv, nkv * 8, rng);
            run_geometry<true>(q, api, nat, nkv, nkv * 8, rng);
        }
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        return 2;
    }
    std::printf("%s checks=%d failures=%d\n", g_fail ? "FAIL" : "ALL PASS 0-ULP", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
