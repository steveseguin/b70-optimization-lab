// Wave-25L. Standalone Qwen4 XeBit4 GDN screen, no weights or model graph.
// icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div
//   -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31 -Iarcane/include{,/runtime,/loaders}
//   -Iarcane/include/kernels/{dpas,moe,attention,ssm,norm_hc,quant,sampling} <this-file> -o wide
// NEO 26.44, ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 ONEAPI_DEVICE_SELECTOR=level_zero:5 ./wide
#include "../src/models/xe2_gdn_fused.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {
using namespace b70::gdn_fused;
struct Arena {
    sycl::queue& q;
    std::vector<void*> allocs;
    ~Arena() {
        q.wait();
        for (auto p : allocs) sycl::free(p, q);
    }
    template <class T = float> T* get(size_t n) {
        T* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::bad_alloc();
        allocs.push_back(p);
        return p;
    }
    template <class T> T* upload(const std::vector<T>& v) {
        T* p = get<T>(v.size());
        q.copy(v.data(), p, v.size()).wait_and_throw();
        return p;
    }
    float* random(size_t n, float lo, float hi) {
        std::vector<float> v(n);
        std::uniform_real_distribution<float> dist(lo, hi);
        for (float& x : v) x = dist(rng);
        return upload(v);
    }
    std::mt19937 rng{25011};
};

template <class T> std::vector<T> download(sycl::queue& q, const T* data, size_t n) {
    std::vector<T> v(n);
    q.copy(data, v.data(), n).wait_and_throw();
    return v;
}

constexpr int K = 16, V = 32, L = 30;

double cosine(const std::vector<float>& ref, const std::vector<float>& got) {
    double xx = 0, yy = 0, xy = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double x = ref[i], y = got[i];
        if (!std::isfinite(x) || !std::isfinite(y) || std::abs(y) >= 65504)
            throw std::runtime_error("nonfinite or saturated value");
        xx += x*x;
        yy += y*y;
        xy += x*y;
    }
    double c = xy / std::sqrt(xx * yy);
    if (!(c >= .99999)) throw std::runtime_error("cosine below threshold");
    return c;
}

void exact(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(float)))
        throw std::runtime_error("0-ULP comparison failed");
}

// Use the independent unfused operators as the FP32 oracle. Exercise a
// wrapping three-row ring, a tree with siblings, and mixed fresh/live slots.
template<int S>
void parity(sycl::queue& q, int rows, bool wide, bool tree = false) {
    Arena mem{q};
    constexpr int C = (2*K + V)*S, Z = V*S, N = Z*S, F = 3*C;
    auto plan = Plan::make(S, K, V, 0, 2);
    auto* in = mem.random(rows * (C + Z), -1.5f, 1.5f);
    auto* weights = mem.random(4*C, -.5f, .5f);
    auto* norm = mem.random(S, .7f, 1.3f);
    auto* g = mem.random(rows * V, -.04f, -.001f);
    auto* beta = mem.random(rows * V, .1f, .9f);
    auto* taps = mem.random(rows * F, -.5f, .5f);
    auto* conv = mem.get(rows * F);
    auto* out = mem.get(rows * Z);
    auto* seed = mem.random(rows * N, -.1f, .1f);
    auto* state = mem.get(rows * N);
    auto* packed = mem.get<sycl::half>(rows * N);
    auto* counter = mem.get<uint32_t>(rows * K);
    auto* Q = mem.get(rows * K*S);
    auto* H = mem.get(rows * K*S);
    auto* val = mem.get(rows * Z);
    auto* tmp = mem.get(rows * Z);
    auto* saved = tree ? mem.get(b70::kDdTreeSlots * N) : nullptr;
    std::vector<int> ids(rows), pos(rows, 101);
    for (int i = 0; i < rows; ++i) {
        ids[i] = rows - 1 - i;
        if (i % 3 == 0) pos[i] = 0;
    }
    auto* slots = mem.upload(ids);
    auto* positions = mem.upload(pos);
    constexpr int8_t parent[]{-1,0,0}, depth[]{0,1,1}, save[]{0,-1,-1}, restore[]{-1,-1,0};
    constexpr uint8_t anc[]{1,3,5};
    auto branch = b70::ddtree_pack(parent, depth, anc, save, restore, 3, 1);
    constexpr float eps = 1.e-6f;
    q.memset(counter, 0, rows*K*sizeof(uint32_t));
    std::vector<float> ref_out, ref_state, ref_conv;
    for (int arm = 0; arm < 3; ++arm) {
        const bool half = arm == 2;
        q.copy(taps, conv, rows * F);
        q.memset(out, 0xff, rows * Z * sizeof(float));
        if (half) transfer_state<true>(q, reinterpret_cast<float*>(packed), seed, N, N, rows, 0, rows);
        else q.copy(seed, state, rows * N);
        float* data = half ? reinterpret_cast<float*>(packed) : state;
        float* spare = tree ? (half ? reinterpret_cast<float*>(packed + N) : state + N) : nullptr;
        if (!arm && wide) {
            b70::launch_conv1d_silu_split_strided_wide(q, in, C+Z, weights, conv, F, Q, H, val,
                                                       rows, K*S, Z, slots, positions);
            b70::launch_head_l2_norm(q, Q, rows, K, S, eps);
            b70::launch_head_l2_norm(q, H, rows, K, S, eps);
            b70::launch_gdn_step_qwen4_wide(q, Q, H, val, g, beta, state, N, tmp, rows, K, V,
                                            S, 0, slots, positions, 2);
            b70::launch_gated_rmsnorm_sigmoid_strided(q, tmp, in, C+Z, C, norm, out, rows, V, S, eps);
        } else if (!arm && tree) {
            b70::launch_conv1d_silu_l2norm_split_tree<S>(q, in, C+Z, weights, conv, Q, H, val, rows, K, V,
                                                          eps, F, rows, rows-1, branch);
            b70::launch_gdn_step_norm_sig_qwen4_tree<S>(q, Q, H, val, g, beta, in, C+Z, C, norm, state, out,
                                                         rows, K, V, 0, eps, spare, 2, nullptr, 0, saved, branch);
        } else if (!arm) {
            b70::launch_conv1d_silu_l2norm_split_strided<S>(q, in, C+Z, weights, conv, Q, H, val, rows, K, V,
                                                             eps, nullptr, F, rows, rows-1);
            b70::launch_gdn_step_norm_sig_qwen4_impl<S>(q, Q, H, val, g, beta, in, C+Z, C, norm, state, out,
                                                         rows, K, V, 0, eps, nullptr, N, rows, rows-1, nullptr, 2);
        } else if (wide) {
            WideArgs a{in, C+Z, weights, conv, F, g, beta, in, C+Z, C, norm, data, N, out, slots, positions,
                       rows, eps, counter, size_t(rows*K), half};
            launch_wide<S>(q, plan, a);
        } else {
            StepArgs a{in, C+Z, weights, conv, F, rows, rows-1, g, beta, in, C+Z, C, norm, data, N,
                       tree ? 0 : rows, tree ? 0 : rows-1, spare, out};
            a.M = rows;
            a.eps = eps;
            a.qk_arrive = counter;
            a.qk_arrive_count = rows*K;
            a.state_f16 = half;
            if (tree) launch_step_tree<S>(q, plan, a, saved, branch);
            else launch_step<S>(q, plan, a);
        }
        if (half) {
            q.memset(state, 0xff, rows * N * sizeof(float));
            transfer_state<false>(q, data, state, N, N, rows, 0, rows);
        }
        auto y = download(q, out, rows * Z);
        auto st = download(q, state, rows * N);
        auto cv = download(q, conv, rows * F);
        for (auto n : download(q, counter, rows*K))
            if (n) throw std::runtime_error("arrival counter");
        if (!arm) {
            ref_out = std::move(y);
            ref_state = std::move(st);
            ref_conv = std::move(cv);
        } else {
            exact(ref_conv, cv);
            if (!half) {
                exact(ref_out, y);
                exact(ref_state, st);
            } else {
                std::printf("%s S=%d rows=%d fp32=exact output_cos=%.10f state_cos=%.10f invalid=0\n",
                            wide ? "wide" : tree ? "tree" : "step", S, rows,
                            cosine(ref_out, y), cosine(ref_state, st));
            }
        }
    }
}

// Check the FP32 ABI bridge with padded layers. Poison untouched scratch,
// then compare the entire packed allocation, including every guard region.
void state_work(sycl::queue& q) {
    constexpr size_t layer = 64 * 64, stride = 3 * layer, slabs = 5;
    Arena mem{q};
    std::vector<sycl::half> expected(slabs * stride);
    for (size_t i = 0; i < expected.size(); ++i) expected[i] = sycl::half(float(i % 97) / 64);
    auto* base = mem.upload(expected);
    auto at = [&](int s) { return reinterpret_cast<float*>(base + s * stride + layer); };
    auto* scratch = mem.get(slabs * layer);
    auto check = [&] {
        auto got = download(q, base, expected.size());
        if (std::memcmp(got.data(), expected.data(), got.size() * sizeof(sycl::half)))
            throw std::runtime_error("unexpected packed state write");
    };
    auto change = [&](const StateWork& w, int slot) {
        auto* row = w.state + slot * layer;
        auto before = download(q, row, layer);
        for (size_t i = 0; i < layer; ++i)
            if (before[i] != float(expected[slot * stride + layer + i]))
                throw std::runtime_error("wrong packed slot");
        q.fill(row, -2.f, layer);
        std::fill_n(expected.begin() + slot * stride + layer, layer, sycl::half(-2.f));
    };
    auto poison = [&] { q.memset(scratch, 0xff, slabs * layer * sizeof(float)); };
    poison();
    auto* ids = mem.upload(std::vector<int>{3, 1});
    auto sparse = StateWork::load(q, at(0), nullptr, stride, layer, scratch, 0, 1, ids, 2);
    change(sparse, 3);
    change(sparse, 1);
    sparse.store(q, 2);
    check();

    poison();
    auto wrap = StateWork::load(q, at(0), nullptr, stride, layer, scratch, 4, slabs);
    change(wrap, 4);
    q.fill(wrap.state, 3.f, layer);
    std::fill_n(expected.begin() + layer, layer, sycl::half(3.f));
    wrap.store(q, 2);
    check();

    poison();
    auto verify = StateWork::load(q, at(1), at(2), stride, layer, scratch);
    q.fill(verify.final, 4.f, layer);
    std::fill_n(expected.begin() + 2*stride + layer, layer, sycl::half(4.f));
    verify.store(q, 7);
    check();
    auto replay = StateWork::load(q, at(2), nullptr, stride, layer, scratch);
    auto values = download(q, replay.state, layer);
    for (float v : values) if (v != 4.f) throw std::runtime_error("replay input");
    q.fill(replay.state, 5.f, layer);
    std::fill_n(expected.begin() + 2*stride + layer, layer, sycl::half(5.f));
    replay.store(q, 3);
    check();
    auto direct = StateWork::load(q, scratch, scratch + layer, stride, layer, nullptr);
    if (direct.state != scratch || direct.final != scratch + layer || direct.stride != stride || direct.packed)
        throw std::runtime_error("FP32 passthrough");
    std::puts("STATE_WORK_PASS sparse wrap final-only replay fp32");
}

// Independent allocations, 30 distinct layers before revisiting any state.
// Alternate order and take the median of 18 passes after two untimed passes.
void bench(sycl::queue& q, int B) {
    constexpr int S = 128, C = (2*K + V)*S, Z = V*S, N = Z*S, F = 3*C;
    auto plan = Plan::make(S, K, V, 0, 2);
    Arena mem{q};
    constexpr int layers = L, steps = L;
    WideArgs a{};
    a.B = B;
    a.eps = 1.e-6f;
    a.in_row_stride = a.z_row_stride = C + Z;
    a.z_col_offset = C;
    a.qkvz_in = a.z_base = mem.random(steps * B * (C + Z), -1.5f, 1.5f);
    a.conv_w = mem.random(layers * C * 4, -.5f, .5f);
    a.ssm_norm = mem.random(layers * S, .7f, 1.3f);
    a.g = mem.random(steps * B * V, -.04f, -.001f);
    a.beta = mem.random(steps * B * V, .1f, .9f);
    a.norm_out = mem.get(steps * B * Z);
    a.conv_slot_stride = layers * F;
    a.ssm_slot_stride = layers * N;
    a.conv_state = mem.get(B * layers * F);
    a.qk_arrive_count = B * K;
    a.qk_arrive = mem.get<uint32_t>(B * K);
    mem.q.memset(a.qk_arrive, 0, B * K * sizeof(uint32_t));
    std::vector<int> slots(B);
    for (int i = 0; i < B; ++i) slots[i] = (5 * i + 3) % B;
    a.d_slots = mem.upload(slots);
    a.d_pos = mem.upload(std::vector<int>(B, 128));
    WideArgs arms[]{a,a};
    arms[1].state_f16 = true;
    arms[1].norm_out = mem.get(L * B * Z);
    arms[1].conv_state = mem.get(B * L * F);
    for (auto& arm : arms) {
        size_t words = size_t(B) * L * N / (arm.state_f16 ? 2 : 1);
        arm.ssm_state = mem.get(words);
        q.memset(arm.ssm_state, 0, words * sizeof(float));
        q.memset(arm.conv_state, 0, B * L * F * sizeof(float));
    }
    q.wait_and_throw();
    std::vector<double> times[2];
    for (int round = -2; round < 18; ++round) {
        for (int j = 0; j < 2; ++j) {
            const int i = (round + 2 + j) % 2;
            auto start = std::chrono::steady_clock::now();
            for (int l = 0; l < L; ++l) {
                WideArgs x = arms[i];
                x.ssm_state += l * N / (x.state_f16 ? 2 : 1);
                x.conv_state += l * F;
                x.conv_w += l * C * 4;
                x.ssm_norm += l * S;
                x.qkvz_in += l * B * (C + Z);
                x.z_base = x.qkvz_in;
                x.g += l * B * V;
                x.beta += l * B * V;
                x.norm_out += l * B * Z;
                launch_wide<S>(q, plan, x);
            }
            q.wait_and_throw();
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (round >= 0) times[i].push_back(ms);
        }
    }
    // The final pass exercises the real layer and slot pitches after 20 updates.
    double c = cosine(download(q, arms[0].norm_out, L * B * Z), download(q, arms[1].norm_out, L * B * Z));
    std::printf("s%d 20-step output_cos=%.10f\n", B, c);
    double base = 0;
    for (int i = 0; i < 2; ++i) {
        auto& t = times[i];
        std::sort(t.begin(), t.end());
        double ms = (t[8] + t[9]) / 2;
        if (!i) base = ms;
        double bytes = 2. * B * L * N * (i ? 2 : 4);
        std::printf("s%d fp%d ms=%.4f state_GBs=%.2f prof_GBs=%.2f speedup=%.4f\n", B, i ? 16 : 32,
                    ms, bytes / ms / 1.e6, (bytes + 32. * B * L * C) / ms / 1.e6, base / ms);
    }
}
} // namespace

int main() try {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    auto env = [](const char* k) {
        auto v = std::getenv(k);
        return v ? v : "";
    };
    if (std::strcmp(env("ONEAPI_DEVICE_SELECTOR"), "level_zero:5") ||
        std::strcmp(env("ZE_ENABLE_PCI_ID_DEVICE_ORDER"), "1"))
        throw std::runtime_error("select level_zero:5 with PCI device ordering");
    sycl::device dev(sycl::gpu_selector_v);
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("pci=%s driver=%s\n", pci.c_str(), dev.get_info<sycl::info::device::driver_version>().c_str());
    if (pci != "0000:e3:00.0") throw std::runtime_error("expected Card 5 at 0000:e3:00.0");
    if (dev.has(sycl::aspect::ext_intel_free_memory) &&
        dev.get_info<sycl::ext::intel::info::device::free_memory>() < (size_t(5) << 30))
        throw std::runtime_error("insufficient free GPU memory");
    sycl::queue q(dev, sycl::property::queue::in_order{});
    if (!b70::env_flag("B70_GDN_WIDE_OPT", true)) throw std::runtime_error("Pair16 disabled");
    state_work(q);
    parity<128>(q, 32, true);
    parity<128>(q, 16, true);
    parity<128>(q, 7, true);
    parity<64>(q, 4, true);
    for (int rows : {1, 3}) {
        parity<128>(q, rows, false);
        parity<64>(q, rows, false);
    }
    parity<128>(q, 3, false, true);
    parity<64>(q, 3, false, true);
    bench(q, 32);
    bench(q, 16);
    std::puts("W25L_GDN_PASS");
} catch (const std::exception& e) {
    std::fprintf(stderr, "W25L failed: %s\n", e.what());
    return 1;
}
