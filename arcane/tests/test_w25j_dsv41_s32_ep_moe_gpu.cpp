// Wave-25J Track A: Card-4 check of the s32 EP direct combine with the 192-slot inline map (EpDirectSlotMap192).
// For M = 17, 24, 32 (102..192 slots), FP32 and FP16 wire, with and without shexp:
//   inline192 : launch_direct_combine<6, HalfWire, EpDirectSlotMap192>   (map rides in the kernel arguments)
//   pageable  : pageable H2D of the uint16 map + wait, then launch_direct_combine_ptr (the shipped M > 16 path)
// Outputs must match bit for bit (same loads, same left-to-right FP32 order). Timing is an ABBA of host-observed
// latency per exchange-combine including the map upload and its wait, on cold (freshly rewritten) hit buffers.
// icpx -fsycl -O2 -std=c++20 -Wall -Wextra -fp-model=precise -ffp-contract=off -Wno-overriding-option
//      -fsycl-targets=intel_gpu_bmg_g31 -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders
//      arcane/tests/test_w25j_dsv41_s32_ep_moe_gpu.cpp -o /mnt/fast-ai/tmp/w25j_a/ep192_gpu
// ONEAPI_DEVICE_SELECTOR=level_zero:4 ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 timeout 180 /mnt/fast-ai/tmp/w25j_a/ep192_gpu
#include "runtime/dsv41_ep.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70::dsv41_ep;
using hf = sycl::half;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + ": " #expr); } while (0)

constexpr int D = kEmbd;
constexpr int kReps = 40;

double now_us() {
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

template <bool HalfWire>
void run_case(sycl::queue& q, int M, bool with_shexp, std::array<double, 2>& med) {
    using Wire = detail::EpWire<HalfWire>;
    const int slots = M * kTopK;
    std::vector<int32_t> ids(static_cast<size_t>(slots));
    std::vector<float> w(static_cast<size_t>(slots), 1.0f);
    for (int s = 0; s < slots; ++s) ids[size_t(s)] = (s * 53 + 7 * (s / kTopK)) % kTotalExperts;
    const auto plan = build_ep6_route_plan(ids.data(), w.data(), M);
    CHECK(epn_direct_inline_map192(size_t(slots), true));

    std::array<Wire*, kEpRanks> hit{};
    for (int r = 0; r < kEpRanks; ++r) {
        const size_t n = std::max<size_t>(1, plan.rank_hits[size_t(r)].size()) * size_t(D);
        hit[size_t(r)] = sycl::malloc_device<Wire>(n, q);
        std::vector<Wire> h(n);
        for (size_t i = 0; i < n; ++i) h[i] = Wire(float(int((i * 2654435761u + r * 97u) % 40009u) - 20004) * 1.1e-4f);
        q.memcpy(hit[size_t(r)], h.data(), n * sizeof(Wire)).wait();
    }
    const size_t nb = size_t(M) * D;
    float* shexp = sycl::malloc_device<float>(nb, q);
    float* out_a = sycl::malloc_device<float>(nb, q);
    float* out_b = sycl::malloc_device<float>(nb, q);
    uint16_t* d_map = sycl::malloc_device<uint16_t>(size_t(slots), q);
    {
        std::vector<float> h(nb);
        for (size_t i = 0; i < nb; ++i) h[i] = float(int(i % 1009) - 504) * 2.3e-3f;
        q.memcpy(shexp, h.data(), nb * sizeof(float)).wait();
    }
    std::vector<uint16_t> host_map(static_cast<size_t>(slots));
    build_direct_slot_map<kTopK>(plan, size_t(slots), host_map.data());
    const float* sx = with_shexp ? shexp : nullptr;

    const auto inline192 = [&] {
        EpDirectSlotMap192 map{};
        pack_ep6_direct_slots<kTopK>(plan, [&](int s, uint16_t e) { map.set(s, e); });
        launch_direct_combine<kTopK, HalfWire, EpDirectSlotMap192>(
            q, hit[0], hit[1], hit[2], hit[3], hit[4], hit[5], sx, out_a, map, M, D).wait_and_throw();
    };
    const auto pageable = [&] {
        q.memcpy(d_map, host_map.data(), size_t(slots) * sizeof(uint16_t));
        q.wait_and_throw();  // the shipped upload_map() drain
        launch_direct_combine_ptr<kTopK, HalfWire>(
            q, hit[0], hit[1], hit[2], hit[3], hit[4], hit[5], sx, out_b, d_map, host_map.data(), M, D, 32)
            .wait_and_throw();
    };
    inline192();
    pageable();
    std::vector<float> ha(nb), hb(nb);
    q.memcpy(ha.data(), out_a, nb * sizeof(float));
    q.memcpy(hb.data(), out_b, nb * sizeof(float)).wait();
    CHECK(std::memcmp(ha.data(), hb.data(), nb * sizeof(float)) == 0);

    std::array<std::vector<double>, 2> t;
    for (int rep = 0; rep < kReps; ++rep) {
        const bool abba = (rep & 3) == 0 || (rep & 3) == 3;
        for (int k = 0; k < 2; ++k) {
            const int arm = abba ? k : 1 - k;
            q.memset(out_a, 0, nb * sizeof(float));
            q.memset(out_b, 0, nb * sizeof(float)).wait();
            const double t0 = now_us();
            if (arm == 0) inline192(); else pageable();
            t[size_t(arm)].push_back(now_us() - t0);
        }
    }
    for (int a = 0; a < 2; ++a) {
        auto& v = t[size_t(a)];
        std::sort(v.begin(), v.end());
        med[size_t(a)] = v[v.size() / 2];
    }
    std::printf("W25J_EP192 M=%2d slots=%3d wire=%s shexp=%d inline192_us=%.1f pageable_us=%.1f speedup=%.2fx parity=0-ULP\n",
                M, slots, HalfWire ? "fp16" : "fp32", int(with_shexp), med[0], med[1], med[1] / med[0]);
    for (auto* p : hit) sycl::free(p, q);
    sycl::free(shexp, q);
    sycl::free(out_a, q);
    sycl::free(out_b, q);
    sycl::free(d_map, q);
}
}  // namespace

int main() try {
    sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
    CHECK(q.is_in_order());
    const auto dev = q.get_device();
    std::string pci = dev.has(sycl::aspect::ext_intel_pci_address)
                          ? dev.get_info<sycl::ext::intel::info::device::pci_address>() : "unknown";
    std::printf("W25J_DEVICE pci=%s\n", pci.c_str());
    if (pci.find("a3:00.0") == std::string::npos) throw std::runtime_error("refusing: Card 4 (a3:00.0) only");
    int cases = 0;
    for (int M : {17, 24, 32})
        for (bool sx : {false, true}) {
            std::array<double, 2> med{};
            run_case<false>(q, M, sx, med);
            run_case<true>(q, M, sx, med);
            cases += 2;
        }
    std::printf("W25J_EP192_GPU_PASS cases=%d failures=0\n", cases);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
