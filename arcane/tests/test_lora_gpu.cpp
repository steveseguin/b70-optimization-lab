// Standalone SYCL GPU test for b70::lora::LoraRuntime.
// Decoupled by design: includes ONLY <sycl/sycl.hpp> and "lora.hpp" (plus standard C++ headers).
// Intended build (orchestrator, after Track A provides lora.hpp):
//   icpx -O2 -std=c++20 -fsycl -Iarcane/include -Iarcane/include/loaders \
//       arcane/tests/test_lora_gpu.cpp -o /tmp/test_lora_gpu
//   /tmp/test_lora_gpu

#include <sycl/sycl.hpp>
#include "lora.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifndef SYCL_LANGUAGE_VERSION

int main() {
    std::printf("SKIPPED: test_lora_gpu.cpp requires a SYCL compiler (-fsycl)\n");
    return 0;
}

#else

namespace {

int g_checks = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        throw std::runtime_error(std::string("CHECK failed at line ") + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct Shape {
    uint32_t in_dim;
    uint32_t out_dim;
    uint32_t rank;
};

b70::lora::LoraTensorHost make_host_tensor(const std::string& name, Shape s, float eff_scale,
                                           uint32_t seed) {
    b70::lora::LoraTensorHost t;
    t.name = name;
    t.in_dim = s.in_dim;
    t.out_dim = s.out_dim;
    t.rank = s.rank;
    t.eff_scale = eff_scale;
    t.a.resize(static_cast<size_t>(s.rank) * s.in_dim);
    t.b.resize(static_cast<size_t>(s.out_dim) * s.rank);
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist_a(-0.05f, 0.05f);
    std::uniform_real_distribution<float> dist_b(-0.05f, 0.05f);
    for (float& v : t.a) v = dist_a(rng);
    for (float& v : t.b) v = dist_b(rng);
    return t;
}

template <typename X, typename Y>
void run_io_case(sycl::queue& q, b70::lora::LoraRuntime& rt, int slot,
                 const std::vector<const b70::lora::LoraTensorHost*>& layers,
                 int M, int x_stride, int y_stride, int y_col_offset,
                 bool expect_zero_scale, const std::string& label) {
    CHECK(!layers.empty());
    const int in_dim = static_cast<int>(layers[0]->in_dim);
    const int out_dim = static_cast<int>(layers[0]->out_dim);
    for (const auto* L : layers) {
        CHECK(static_cast<int>(L->in_dim) == in_dim);
        CHECK(static_cast<int>(L->out_dim) == out_dim);
    }
    const int xs = (x_stride != 0) ? x_stride : in_dim;
    const int ys = (y_stride != 0) ? y_stride : out_dim;
    CHECK(xs >= in_dim);
    CHECK(y_col_offset >= 0 && y_col_offset + out_dim <= ys);

    const int rows_alloc = M + 2; // guard rows to catch out-of-bounds writes
    const size_t x_elems = static_cast<size_t>(rows_alloc) * xs;
    const size_t y_elems = static_cast<size_t>(rows_alloc) * ys;

    std::mt19937 rng(0x5EED1234u + static_cast<uint32_t>(M * 131 + in_dim));
    std::uniform_real_distribution<float> x_dist(-0.5f, 0.5f);
    std::uniform_real_distribution<float> y_dist(-0.25f, 0.25f);

    std::vector<X> x_host(x_elems, static_cast<X>(11.0f));
    std::vector<float> x_active(static_cast<size_t>(M) * in_dim, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int i = 0; i < in_dim; ++i) {
            const X v = static_cast<X>(x_dist(rng));
            x_host[static_cast<size_t>(m) * xs + i] = v;
            x_active[static_cast<size_t>(m) * in_dim + i] = static_cast<float>(v);
        }
    }

    std::vector<Y> y_host(y_elems, static_cast<Y>(7.0f));
    for (int m = 0; m < M; ++m) {
        for (int j = 0; j < out_dim; ++j) {
            y_host[static_cast<size_t>(m) * ys + y_col_offset + j] = static_cast<Y>(y_dist(rng));
        }
    }
    const std::vector<Y> y_before = y_host;

    X* dx = sycl::malloc_device<X>(x_elems, q);
    Y* dy = sycl::malloc_device<Y>(y_elems, q);
    CHECK(dx != nullptr && dy != nullptr);
    q.memcpy(dx, x_host.data(), x_elems * sizeof(X)).wait();
    q.memcpy(dy, y_host.data(), y_elems * sizeof(Y)).wait();

    rt.apply<X, Y>(q, slot, dx, dy, M, x_stride, y_stride, y_col_offset);
    q.wait();

    std::vector<Y> y_out(y_elems);
    q.memcpy(y_out.data(), dy, y_elems * sizeof(Y)).wait();
    sycl::free(dx, q);
    sycl::free(dy, q);

    const double tol = std::is_same_v<Y, float> ? 1e-4 : 2e-3;
    double max_abs_err = 0.0, max_abs_delta = 0.0;
    std::vector<std::vector<double>> h_all(layers.size());
    for (size_t li = 0; li < layers.size(); ++li) {
        h_all[li].resize(layers[li]->rank);
    }
    for (int m = 0; m < M; ++m) {
        const float* xm = &x_active[static_cast<size_t>(m) * in_dim];
        for (size_t li = 0; li < layers.size(); ++li) {
            const auto* L = layers[li];
            const int r = static_cast<int>(L->rank);
            for (int k = 0; k < r; ++k) {
                const float* ak = &L->a[static_cast<size_t>(k) * in_dim];
                double acc = 0.0;
                for (int i = 0; i < in_dim; ++i) {
                    acc += static_cast<double>(ak[i]) * xm[i];
                }
                h_all[li][k] = acc;
            }
        }
        for (int j = 0; j < out_dim; ++j) {
            double delta = 0.0;
            for (size_t li = 0; li < layers.size(); ++li) {
                const auto* L = layers[li];
                const int r = static_cast<int>(L->rank);
                const float* bj = &L->b[static_cast<size_t>(j) * r];
                double acc_b = 0.0;
                for (int k = 0; k < r; ++k) {
                    acc_b += static_cast<double>(bj[k]) * h_all[li][k];
                }
                delta += static_cast<double>(L->eff_scale) * acc_b;
            }
            const size_t idx = static_cast<size_t>(m) * ys + y_col_offset + j;
            const double before_val = static_cast<double>(static_cast<float>(y_before[idx]));
            const double got = static_cast<double>(static_cast<float>(y_out[idx]));
            const double expected = before_val + delta;
            CHECK(std::isfinite(got) && std::isfinite(expected));
            max_abs_err = std::max(max_abs_err, std::fabs(got - expected));
            max_abs_delta = std::max(max_abs_delta, std::fabs(got - before_val));
        }
    }

    // Elements outside the active [0..M) x [y_col_offset..y_col_offset+out_dim) slice must be bit-identical.
    int outside_changed = 0;
    for (int m = 0; m < rows_alloc; ++m) {
        for (int col = 0; col < ys; ++col) {
            const bool active = (m < M) && (col >= y_col_offset) && (col < y_col_offset + out_dim);
            if (!active) {
                const size_t idx = static_cast<size_t>(m) * ys + col;
                if (std::memcmp(&y_out[idx], &y_before[idx], sizeof(Y)) != 0) ++outside_changed;
            }
        }
    }

    std::printf("  %-58s M=%-3d xs=%-5d ys=%-5d yc=%-3d max_abs_err=%.3e (tol %.0e)\n",
                label.c_str(), M, x_stride, y_stride, y_col_offset, max_abs_err, tol);

    if (expect_zero_scale) {
        CHECK(std::memcmp(y_out.data(), y_before.data(), y_elems * sizeof(Y)) == 0);
    } else {
        CHECK(max_abs_err <= tol);
        CHECK(max_abs_delta > 1e-3);
    }
    CHECK(outside_changed == 0);
}

using IoFn = void (*)(sycl::queue&, b70::lora::LoraRuntime&, int,
                      const std::vector<const b70::lora::LoraTensorHost*>&,
                      int, int, int, int, bool, const std::string&);

const std::vector<std::pair<std::string, IoFn>>& io_kinds() {
    static const std::vector<std::pair<std::string, IoFn>> kinds = {
        {"f32->f32", &run_io_case<float, float>},
        {"f16->f32", &run_io_case<sycl::half, float>},
        {"f32->f16", &run_io_case<float, sycl::half>},
        {"f16->f16", &run_io_case<sycl::half, sycl::half>},
    };
    return kinds;
}

void test_shapes_and_m_sweep(sycl::queue& q) {
    std::printf("[TEST] shapes x M sweep (max_m=32, chunking for M>32)\n");
    const std::vector<Shape> shapes = {
        {4096, 32, 32},
        {4096, 1024, 32},
        {4096, 4096, 32},
        {4096, 8192, 32},
        {4096, 12288, 32},
        {12288, 4096, 32},
        {4096, 4096, 8}, // r = 8
        {4096, 1024, 8}, // r = 8
    };
    const std::vector<int> m_vals = {1, 2, 7, 16, 64, 129};
    const std::string name = "blk.0.attn_q.weight";
    int idx = 0;
    for (Shape s : shapes) {
        b70::lora::LoraAdapterSet set;
        set.archs.push_back("qwen35");
        set.tensors.push_back(make_host_tensor(name, s, 1.3f, 100 + idx++));
        b70::lora::LoraRuntime rt;
        const std::string err = rt.init(q, set, 32);
        if (!err.empty()) throw std::runtime_error("LoraRuntime::init failed: " + err);
        CHECK(rt.slot_count() == 1);
        CHECK(rt.has_tensor(name));
        const int slot = rt.find_tensor(name);
        CHECK(slot >= 0 && slot < 1);
        const std::vector<const b70::lora::LoraTensorHost*> layers = {&set.tensors[0]};
        for (int M : m_vals) {
            const std::string tag = "shape " + std::to_string(s.in_dim) + "->" + std::to_string(s.out_dim)
                                    + " r" + std::to_string(s.rank) + " f32->f32";
            run_io_case<float, float>(q, rt, slot, layers, M, 0, 0, 0, false, tag);
        }
        // Non-default strides / slice offset on a small and a chunked M.
        run_io_case<float, float>(q, rt, slot, layers, 7,
                                  static_cast<int>(s.in_dim) + 48, static_cast<int>(s.out_dim) + 96, 32,
                                  false, "strided slice offset");
        run_io_case<float, float>(q, rt, slot, layers, 129,
                                  static_cast<int>(s.in_dim) + 16, static_cast<int>(s.out_dim) + 64, 5,
                                  false, "strided slice offset (chunked)");
        rt.release();
    }
}

void test_io_scales_and_stacking(sycl::queue& q) {
    std::printf("[TEST] I/O types x scales x strides x stacked adapters\n");
    const std::vector<Shape> protos = {{4096, 1024, 32}, {4096, 32, 32}, {4096, 4096, 8}};
    const std::vector<float> scales = {1.5f, -0.75f, 0.0f};
    const std::string name = "blk.1.attn_k.weight";

    for (Shape s : protos) {
        for (float scale : scales) {
            const bool zero_scale = (scale == 0.0f);
            // Single adapter set and stacked (2 entries in one slot) set share weights setup per scale.
            for (int mode = 0; mode < 2; ++mode) {
                const bool stacked = (mode == 1);
                b70::lora::LoraAdapterSet set;
                set.archs.push_back("qwen35");
                set.tensors.push_back(make_host_tensor(name, s, scale, 700 + mode * 13));
                if (stacked) {
                    // Second adapter on the same tensor name -> one slot, summed deltas.
                    set.tensors.push_back(make_host_tensor(name, s, zero_scale ? 0.0f : -0.45f,
                                                           999 + 13));
                }
                b70::lora::LoraRuntime rt;
                const std::string err = rt.init(q, set, 64); // M=129 tests M > max_m chunking
                if (!err.empty()) throw std::runtime_error("LoraRuntime::init failed: " + err);
                CHECK(rt.slot_count() == 1); // 1 or 2 entries collapse to ONE slot for this tensor
                const int slot = rt.find_tensor(name);
                CHECK(slot == 0);

                std::vector<const b70::lora::LoraTensorHost*> layers;
                layers.push_back(&set.tensors[0]);
                if (stacked) layers.push_back(&set.tensors[1]);

                for (const auto& [io_name, fn] : io_kinds()) {
                    const std::string base_tag = io_name + (stacked ? " stacked " : " single ")
                                                 + "scale=" + std::to_string(scale);
                    // Default strides
                    fn(q, rt, slot, layers, 7, 0, 0, 0, zero_scale, base_tag + " default-stride");
                    // Non-default x_stride, y_stride, y_col_offset (w_gdn_stacked slice simulation)
                    fn(q, rt, slot, layers, 16, static_cast<int>(s.in_dim) + 64,
                       static_cast<int>(s.out_dim) + 128, 17, zero_scale, base_tag + " slice yc=17");
                    // Custom y_stride with y_col_offset = 0 and default x_stride = 0
                    fn(q, rt, slot, layers, 129, 0, static_cast<int>(s.out_dim) + 256, 0,
                       zero_scale, base_tag + " custom ys yc=0");
                    // Larger M > max_m on small slice offset
                    if (scale != 0.0f) {
                        fn(q, rt, slot, layers, 64, static_cast<int>(s.in_dim) + 32,
                           static_cast<int>(s.out_dim) + 96, 64, false, base_tag + " M=64 slice yc=64");
                    }
                }
                rt.release();
            }
        }
    }
}

void test_claims_and_multi_tensor_slots(sycl::queue& q) {
    std::printf("[TEST] slot_count / find_tensor / has_tensor / mark_claimed / unclaimed_names\n");
    const std::vector<std::string> names = {
        "blk.0.attn_qkv.weight", "blk.0.gdn_stacked.weight", "blk.1.mlp_down.weight",
    };
    b70::lora::LoraAdapterSet set;
    set.archs.push_back("qwen35");
    // 3 unique tensor names; first has 2 stacked entries -> 4 host tensors in 3 slots.
    set.tensors.push_back(make_host_tensor(names[0], {128, 64, 8}, 0.8f, 1));
    set.tensors.push_back(make_host_tensor(names[0], {128, 64, 8}, -0.3f, 2));
    set.tensors.push_back(make_host_tensor(names[1], {128, 96, 16}, 1.1f, 3));
    set.tensors.push_back(make_host_tensor(names[2], {128, 32, 8}, 0.5f, 4));

    b70::lora::LoraRuntime rt;
    const std::string err = rt.init(q, set, 16);
    if (!err.empty()) throw std::runtime_error("LoraRuntime::init failed: " + err);
    CHECK(rt.slot_count() == 3);

    std::vector<int> slots;
    for (const auto& n : names) {
        CHECK(rt.has_tensor(n));
        const int slot = rt.find_tensor(n);
        CHECK(slot >= 0 && slot < 3);
        CHECK(std::find(slots.begin(), slots.end(), slot) == slots.end());
        slots.push_back(slot);
    }
    CHECK(!rt.has_tensor("blk.99.missing.weight"));

    // Verify apply on each distinct slot uses the matching tensor's weights (including 2 stacked on slot 0).
    for (size_t i = 0; i < names.size(); ++i) {
        std::vector<const b70::lora::LoraTensorHost*> layers;
        for (const auto& t : set.tensors) {
            if (t.name == names[i]) layers.push_back(&t);
        }
        const int slot = rt.find_tensor(names[i]);
        CHECK(rt.slot_count() == 3);
        run_io_case<float, float>(q, rt, slot, layers, 5, 0, 0, 0, false,
                                  "multi-tensor slot " + std::to_string(i));
    }

    auto sorted_unclaimed = [&]() {
        auto u = rt.unclaimed_names();
        std::sort(u.begin(), u.end());
        return u;
    };
    auto sorted_names = names;
    std::sort(sorted_names.begin(), sorted_names.end());
    CHECK(sorted_unclaimed() == sorted_names);

    rt.mark_claimed(slots[1]);
    {
        auto expected = sorted_names;
        expected.erase(std::find(expected.begin(), expected.end(), names[1]));
        CHECK(sorted_unclaimed() == expected);
    }
    rt.mark_claimed(slots[0]);
    rt.mark_claimed(slots[2]);
    CHECK(rt.unclaimed_names().empty());
    rt.mark_claimed(slots[0]); // idempotent re-claim
    CHECK(rt.unclaimed_names().empty());

    rt.release();
}

} // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("Device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        test_shapes_and_m_sweep(q);
        test_io_scales_and_stacking(q);
        test_claims_and_multi_tensor_slots(q);
        std::printf("LORA_GPU_PASS checks=%d\n", g_checks);
        return 0;
    } catch (const sycl::exception& e) {
        std::printf("SYCL EXCEPTION (%d): %s\n", static_cast<int>(e.code().value()), e.what());
        return 1;
    } catch (const std::exception& e) {
        std::printf("FAILURE: %s\n", e.what());
        return 1;
    }
}

#endif // SYCL_LANGUAGE_VERSION
