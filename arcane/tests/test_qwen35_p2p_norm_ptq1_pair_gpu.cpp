// Wave-17Y Track B. Use ONEAPI_DEVICE_SELECTOR=level_zero:5 or pass --cpu-only.
#include "../src/models/qwen35_graph.hpp"

#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void check_gpu() {
    const char* selector = std::getenv("ONEAPI_DEVICE_SELECTOR");
    require(selector && std::strcmp(selector, "level_zero:5") == 0,
            "GPU test requires ONEAPI_DEVICE_SELECTOR=level_zero:5");
    const auto gpus = sycl::device::get_devices(sycl::info::device_type::gpu);
    require(gpus.size() == 1 && gpus.front().get_backend() == sycl::backend::ext_oneapi_level_zero,
            "GPU test requires exactly one visible Level Zero GPU");
    b70::DeviceContext dev(gpus.front(), 5);
    auto& q = dev.q;
    constexpr int max_d = 5136;
    constexpr size_t capacity = 64 * max_d;
    constexpr float eps = 1e-6f;
    std::mt19937 rng(17);
    std::uniform_real_distribution<float> sample(-1.0f, 1.0f);
    std::vector<float> data(capacity);
    auto upload = [&](size_t n, float scale) {
        for (size_t i = 0; i < n; ++i) data[i] = sample(rng) * scale;
        float* ptr = dev.alloc_dev<float>(n);
        q.memcpy(ptr, data.data(), n * sizeof(float)).wait_and_throw();
        return ptr;
    };
    // Independent local buffers stand in for the peer mappings. Different magnitudes expose reassociation.
    const float* peers[] = {upload(capacity, 0.031f), upload(capacity, 2.5f),
                            upload(capacity, 1.7f), upload(capacity, 0.11f)};
    const float* initial = upload(capacity, 0.9f);
    const float* weights = upload(max_d, 1.2f);
    float* reduced = dev.alloc_dev<float>(capacity);
    float* ref_x = dev.alloc_dev<float>(capacity);
    float* ref_norm = dev.alloc_dev<float>(capacity);
    float* fused_x = dev.alloc_dev<float>(capacity);
    float* fused_norm = dev.alloc_dev<float>(capacity);
    float* add_x = dev.alloc_dev<float>(capacity);
    std::vector<float> expected(capacity), actual(capacity);
    int cases = 0;
    auto run = [&](int tp, int M, int D, const float* weight) {
        const size_t count = static_cast<size_t>(M) * D;
        const size_t bytes = count * sizeof(float);
        q.memcpy(ref_x, initial, bytes);
        q.memcpy(fused_x, initial, bytes);
        q.memcpy(add_x, initial, bytes);
        q.memset(fused_norm, 0xff, bytes);
        b70::launch_tp_p2p_reduce_f32(q, tp, peers, reduced, count);
        b70::launch_add_inplace(q, ref_x, reduced, count);
        b70::launch_rmsnorm(q, ref_x, weight, ref_norm, M, D, eps);
        b70::launch_qwen35_p2p_add_rmsnorm(q, tp, peers, fused_x, weight, fused_norm, M, D, eps);
        b70::launch_qwen35_p2p_add(q, tp, peers, add_x, M, D);

        auto compare = [&](const char* name, const float* ref, const float* got) {
            q.memcpy(expected.data(), ref, bytes);
            q.memcpy(actual.data(), got, bytes);
            q.wait_and_throw();
            if (std::memcmp(expected.data(), actual.data(), bytes) == 0) return;
            for (size_t i = 0; i < count; ++i) {
                const auto a = std::bit_cast<uint32_t>(expected[i]);
                const auto b = std::bit_cast<uint32_t>(actual[i]);
                if (a == b) continue;
                std::fprintf(stderr, "%s TP=%d M=%d D=%d weighted=%d i=%zu expected=%08x got=%08x\n",
                             name, tp, M, D, int(weight != nullptr), i, a, b);
                throw std::runtime_error("0-ULP comparison failed");
            }
        };
        compare("add+norm d_x", ref_x, fused_x);
        compare("add+norm d_norm", ref_norm, fused_norm);
        compare("add d_x", ref_x, add_x);
        ++cases;
    };
    for (int tp : {2, 4}) {
        for (int M : {1, 2, 4, 7, 8, 17, 64}) {
            for (int D : {2048, 3584, 5120, 5136}) {
                run(tp, M, D, weights);
                run(tp, M, D, nullptr);
            }
        }
        for (int tail : {1, 2, 3}) run(tp, 1, 2048 + tail, weights);
    }
    std::printf("Gate 1 PASS 0-ULP P2P add and add+RMSNorm (%d cases)\n", cases);
}

struct PairOptions {
    bool budget = true, moe = false, stacked = false, fuse = true, planar_xmx = false;
    bool gate_eligible = true, up_eligible = true;
    int gate_n = 17408, up_n = 17408, gate_k = 5120, up_k = 5120;
    bool rot_g = false, rot_u = false;
};

bool pair_enabled(PairOptions o) {
    return b70::ptq1_should_pair_gate_up(o.budget, o.moe, o.stacked, o.fuse, o.planar_xmx,
                                         o.gate_eligible, o.up_eligible, o.gate_n, o.up_n, 17408,
                                         o.gate_k, o.up_k, 5120, o.rot_g, o.rot_u);
}

void check_budget() {
    using namespace b70;
    const size_t large = ptq1_planar_needed_bytes(17408, 5120);
    const size_t small = ptq1_planar_needed_bytes(2048, 5120);
    require(large == 23675008 && 2 * large == 47350016 && small == 2785408, "planar sizes");
    require(!ptq1_planar_needed_bytes(0, 5120) && !ptq1_planar_needed_bytes(-1, 5120) &&
            !ptq1_planar_needed_bytes(1, 0) && !ptq1_planar_needed_bytes(1, 127), "invalid dimensions");
    constexpr size_t unlimited = std::numeric_limits<size_t>::max();
    require(!ptq1_budget_remaining(0, 0, 0) && !ptq1_budget_remaining(9, 10, 0) &&
            !ptq1_budget_remaining(10, 10, 0) && !ptq1_budget_remaining(20, 10, 10) &&
            !ptq1_budget_remaining(20, 10, unlimited) && ptq1_budget_remaining(21, 10, 10) == 1,
            "headroom or in-use subtraction");
    require(!ptq1_pair_fits(0, large, unlimited) && !ptq1_pair_fits(large, 0, unlimited) &&
            !ptq1_pair_fits(unlimited, 1, unlimited), "invalid or overflowing pair");

    require(pair_enabled({}) && pair_enabled({.rot_g = true, .rot_u = true}), "matching rotation");
    require(!pair_enabled({.budget = false}), "B70_PTQ1_PAIR_GU_BUDGET=0");
    require(!pair_enabled({.fuse = false}), "B70_PTQ1_FUSE_GU=0");
    require(!pair_enabled({.planar_xmx = true}), "B70_PTQ1_PLANAR_XMX=1");
    require(!pair_enabled({.moe = true}) && !pair_enabled({.stacked = true}), "MoE or stacked gate/up");
    require(!pair_enabled({.rot_g = true}) && !pair_enabled({.rot_u = true}), "rotation mismatch");
    require(!pair_enabled({.gate_eligible = false}) && !pair_enabled({.up_eligible = false}), "ineligible weight");
    require(!pair_enabled({.gate_n = 2048}) && !pair_enabled({.up_n = 2048}) &&
            !pair_enabled({.gate_k = 4096}) && !pair_enabled({.up_k = 4096}), "shape mismatch");

    // The allocator charges the two surfaces. The 128-byte admission margin is never allocated.
    enum : unsigned { gate = 1, up = 2, later = 4 };
    auto simulate = [&](size_t limit, bool paired) {
        size_t used = 0;
        unsigned packed = 0;
        auto pack = [&](int N, unsigned bit) {
            const size_t need = ptq1_planar_needed_bytes(N, 5120);
            if (need && need <= ptq1_budget_remaining(limit, 0, used)) {
                used += ptq1::planar_trit_bytes(N, 5120) + ptq1::planar_scale_bytes(N, 5120);
                packed |= bit;
            }
        };
        if (!pair_enabled({.budget = paired}) || ptq1_pair_fits(large, large, ptq1_budget_remaining(limit, 0, used))) {
            pack(17408, gate);
            pack(17408, up);
        }
        pack(2048, later);
        return packed;
    };
    struct Boundary { size_t limit; unsigned greedy, paired; };
    constexpr Boundary cases[] = {
        {0,         0,                 0},
        {2785408,   later,             later},
        {23675008,  gate,              later},
        {26460416,  gate | later,      later},
        {47350015,  gate | up,         later},
        {47350016,  gate | up,         gate | up},
        {unlimited, gate | up | later, gate | up | later},
    };
    for (const auto& c : cases) {
        require(simulate(c.limit, false) == c.greedy, "greedy budget " + std::to_string(c.limit));
        require(simulate(c.limit, true) == c.paired, "paired budget " + std::to_string(c.limit));
    }
    std::puts("Gate 2 PASS PTQ1 gate/up admission, 7 budget boundaries and exemptions");
}

} // namespace

int main(int argc, char** argv) try {
    const bool cpu_only = argc == 2 && std::strcmp(argv[1], "--cpu-only") == 0;
    require(argc == 1 || cpu_only, "usage: test_qwen35_p2p_norm_ptq1_pair_gpu [--cpu-only]");
    if (cpu_only) std::puts("Gate 1 SKIPPED (--cpu-only)");
    else check_gpu();
    check_budget();
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
