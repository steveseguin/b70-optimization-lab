// Wave-25K. Standalone Qwen4 XeBit4 GDN screen, no weights or model graph.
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
#include <type_traits>

namespace {
using namespace b70::gdn_fused;
namespace ex = sycl::ext::oneapi::experimental;
namespace es = sycl::ext::intel::esimd;
using BF = sycl::ext::oneapi::bfloat16;
constexpr int S = 128, K = 16, V = 32, C = (2 * K + V) * S, Z = V * S, L = 30, N = Z * S, F = 3 * C;
using paired128::Out;
using paired128::Temp;

using paired128::finish;
using paired128::prepare;

struct Block {
    static constexpr auto props = ex::properties{ex::data_placement_striped, ex::full_group, ex::alignment<16>};
    static void load(sycl::sub_group sg, const float* row, float* m) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            sycl::float4 v;
            auto ptr =
                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                    row + 64 * u);
            ex::group_load(sg, ptr.get(), v, props);
            #pragma unroll
            for (int p = 0; p < 4; ++p) m[4 * u + p] = v[p];
        }
    }
    static void store(sycl::sub_group sg, float* row, const float* m) {
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            sycl::float4 v;
            #pragma unroll
            for (int p = 0; p < 4; ++p) v[p] = m[4 * u + p];
            auto ptr =
                sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::yes>(
                    row + 64 * u);
            ex::group_store(sg, v, ptr.get(), props);
        }
    }
};

template <int Groups, class T = float, class IO = paired128::Striped<T>>
void paired(sycl::queue& q, WideArgs a, float*) {
    paired128::submit<Groups, T, IO>(q, a);
}

// ESIMD recurrence between two SYCL kernels. Time all three, including
// staging. Xe accepts streaming at L1 and uncached at L2.
SYCL_ESIMD_FUNCTION inline float fold(es::simd<float, 16> v) {
    es::simd<float, 8> a = v.select<8, 2>(0) + v.select<8, 2>(1);
    es::simd<float, 4> b = a.select<4, 2>(0) + a.select<4, 2>(1);
    es::simd<float, 2> c = b.select<2, 2>(0) + b.select<2, 2>(1);
    return float(c[0]) + float(c[1]);
}
struct Stream {
    WideArgs a;
    float* tmp;
    float scale;
    auto get(ex::properties_tag) const { return ex::properties{sycl::ext::intel::experimental::grf_size<128>}; }
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto hints = es::properties{es::alignment<16>, es::cache_hint_L1<es::cache_hint::streaming>,
                                              es::cache_hint_L2<es::cache_hint::uncached>};
        const int i = it.get_global_linear_id(), pair = i / Out, r = i % Out, b = pair / K;
        float* buf = tmp + pair * (Temp + Out);
        float* row = a.ssm_state + a.d_slots[b] * a.ssm_slot_stride + ((pair % K) * Out + r) * S;
        es::simd<float, S> m = 0;
        if (a.d_pos[b] > 0) m = es::block_load<float, S>(row, hints);
        auto k = es::block_load<float, S>(buf + S);
        auto q = es::block_load<float, S>(buf);
        m *= buf[4 * S + r / S];
        es::simd<float, 16> dot = 0;
        #pragma unroll
        for (int p = 0; p < 8; ++p) dot += m.select<16, 1>(16 * p) * k.select<16, 1>(16 * p);
        const float d = (buf[2 * S + r] - fold(dot)) * buf[4 * S + 2 + r / S];
        m += d * k;
        dot = 0;
        #pragma unroll
        for (int p = 0; p < 8; ++p) dot += m.select<16, 1>(16 * p) * q.select<16, 1>(16 * p);
        buf[Temp + r] = fold(dot) * scale;
        es::block_store<float, S>(row, m, hints);
    }
};

void stream(sycl::queue& q, WideArgs a, float* tmp) {
    q.parallel_for(sycl::nd_range<1>(a.B * K * 128, 128),
                   [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                       prepare(a, it.get_group(0), it.get_sub_group(), tmp + it.get_group(0) * (Temp + Out));
                   });
    q.parallel_for(sycl::nd_range<1>(a.B * K * Out, 32), Stream{a, tmp, 1.f / std::sqrt(float(S))});
    q.parallel_for(sycl::nd_range<1>(a.B * K * 32, 32), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        finish(a, it.get_group(0), it.get_sub_group(), tmp + it.get_group(0) * (Temp + Out) + Temp);
    });
}

void baseline(sycl::queue& q, WideArgs a, float*) {
    static const Plan plan = Plan::make(S, K, V, 0, 2);
    check_wide_args(plan, a, S);
    require_in_order(q);
    submit_wide_original<S>(q, plan, a);
}
void dispatched(sycl::queue& q, WideArgs a, float*) {
    static const Plan plan = Plan::make(S, K, V, 0, 2);
    launch_wide<S>(q, plan, a);
}
struct Arm {
    const char* name;
    void (*run)(sycl::queue&, WideArgs, float*);
    int bytes = 4;
};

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

WideArgs inputs(Arena& mem, int B, int layers, int steps) {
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
    return a;
}

template <class T> std::vector<T> download(sycl::queue& q, const T* data, size_t n) {
    std::vector<T> v(n);
    q.copy(data, v.data(), n).wait_and_throw();
    return v;
}

void screen(sycl::queue& q, int B) {
    Arena mem{q};
    auto a = inputs(mem, B, L, L);
    auto tmp = mem.get(B * K * (Temp + Out));
    auto state = mem.get(B * L * N);
    auto conv = a.conv_state;
    auto seed = mem.random(B * N, -.1f, .1f);
    auto taps = mem.random(B * F, -.5f, .5f);
    auto mixed = download(q, a.d_pos, B);
    for (int b = 0; b < B; b += 3) mixed[b] = 0;
    auto fresh = mem.upload(mixed);
    Arm arms[] = {{"baseline", baseline},     {"pair64", paired<64>},
                  {"pair32", paired<32>},     {"dispatch", dispatched},
                  {"pair8", paired<8>},       {"block64", paired<64, float, Block>},
                  {"stream", stream},         {"fp16", paired<16, sycl::half>, 2},
                  {"bf16", paired<16, BF>, 2}};
    // Inspect the first shift before it overwrites all old taps. Also compare
    // after three varying steps, including resets followed by ordinary history.
    // Copy only one active layer; preserve the production slot pitches.
    a.ssm_state = state;
    for (int steps : {1, 3}) {
        for (auto positions : {a.d_pos, static_cast<const int*>(fresh)}) {
            WideArgs x = a;
            x.d_pos = positions;
            std::vector<float> ref;
            for (auto arm : arms) {
                if (arm.bytes != 4) continue;
                for (int b = 0; b < B; ++b) {
                    q.copy(seed + b * N, state + b * L * N, N);
                    q.copy(taps + b * F, x.conv_state + b * L * F, F);
                }
                q.memset(x.norm_out, 0xff, B * Z * 4);
                for (int t = 0; t < steps; ++t) {
                    WideArgs y = x;
                    if (t) y.d_pos = a.d_pos;
                    y.qkvz_in += t * B * (C + Z);
                    y.z_base = y.qkvz_in;
                    y.g += t * B * V;
                    y.beta += t * B * V;
                    arm.run(q, y, tmp);
                }
                std::vector<float> v(B * (Z + N + F));
                q.copy(x.norm_out, v.data(), B * Z);
                for (int b = 0; b < B; ++b) {
                    q.copy(state + b * L * N, v.data() + B * Z + b * N, N);
                    q.copy(x.conv_state + b * L * F, v.data() + B * (Z + N) + b * F, F);
                }
                q.wait_and_throw();
                if (ref.empty()) {
                    for (float val : v)
                        if (!std::isfinite(val)) throw std::runtime_error("nonfinite reference");
                    ref = v;
                }
                const bool o = !std::memcmp(v.data(), ref.data(), B * Z * 4);
                const bool s = !std::memcmp(v.data() + B * Z, ref.data() + B * Z, B * N * 4);
                const bool c = !std::memcmp(v.data() + B * (Z + N), ref.data() + B * (Z + N), B * F * 4);
                for (auto n : download(q, x.qk_arrive, B * K))
                    if (n) throw std::runtime_error("counter");
                std::printf("EXACT s%d t=%d %s %s output=%d state=%d conv=%d\n", B, steps,
                            positions == fresh ? "mixed" : "hist", arm.name, o, s, c);
                if (!(o && s && c)) {
                    auto* p = reinterpret_cast<const unsigned char*>(v.data());
                    auto* r = reinterpret_cast<const unsigned char*>(ref.data());
                    size_t first = std::mismatch(p, p + v.size() * 4, r).first - p;
                    std::printf("REJECT %s first_float=%zu ref=%a got=%a\n", arm.name, first / 4, ref[first / 4],
                                v[first / 4]);
                }
                if (!(o && s && c) && arm.run != stream && arm.run != paired<64, float, Block>)
                    throw std::runtime_error("paired kernel mismatch");
            }
        }
    }

    // Each arm has independent state and sees the same sequence of layers.
    // Timings are medians of 18 full passes after two untimed passes.
    // Rotate order each round. Read all 30 distinct layers before revisiting
    // a slot/layer. Exclude setup, copies and first-use costs.
    constexpr int A = sizeof(arms) / sizeof(Arm);
    WideArgs args[A];
    std::vector<double> times[A];
    for (int i = 0; i < A; ++i) {
        args[i] = a;
        args[i].ssm_state = i ? mem.get(size_t(B) * L * N * arms[i].bytes / 4) : state;
        args[i].conv_state = i ? mem.get(B * L * F) : conv;
        q.memset(args[i].ssm_state, 0, size_t(B) * L * N * arms[i].bytes);
        q.memset(args[i].conv_state, 0, B * L * F * 4);
    }
    q.wait_and_throw();
    for (int round = -2; round < 2 * A; ++round)
        for (int j = 0; j < A; ++j) {
            int i = (j + round + A) % A;
            auto start = std::chrono::steady_clock::now();
            for (int l = 0; l < L; ++l) {
                WideArgs x = args[i];
                x.ssm_state += l * N * arms[i].bytes / 4;
                x.conv_state += l * F;
                x.conv_w += l * C * 4;
                x.ssm_norm += l * S;
                x.qkvz_in += l * B * (C + Z);
                x.z_base = x.qkvz_in;
                x.g += l * B * V;
                x.beta += l * B * V;
                arms[i].run(q, x, tmp);
            }
            q.wait_and_throw();
            const double ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            if (round >= 0) times[i].push_back(ms);
        }
    double base = 0;
    for (int i = 0; i < A; ++i) {
        auto& t = times[i];
        std::sort(t.begin(), t.end());
        double ms = (t[A - 1] + t[A]) / 2;
        if (!i) base = ms;
        double bytes = 2. * B * L * N * arms[i].bytes;
        std::printf("s%d %s ms=%.5f state_GBs=%.3f prof_GBs=%.3f speedup=%.5f range=%.4f-%.4f\n", B, arms[i].name,
                    ms, bytes / ms / 1.e6, (bytes + 32. * B * L * C) / ms / 1.e6, base / ms, t.front(), t.back());
    }
}
// One sequence, all 32 V heads, fresh QKVZ and gates at each step. The
// production convolution and L2 normalization produce near-unit Q and K.
// The reference never rounds the recurrent state. Compare every gated
// output and the final state separately. Inspect every stored state value.
constexpr int Steps = 2048;
struct Trace {
    std::vector<float> out, state;
};

template <class T> Trace trace(Arena& mem, WideArgs a, Arm arm) {
    auto& q = mem.q;
    T* state = mem.get<T>(N);
    a.ssm_state = reinterpret_cast<float*>(state);
    q.memset(state, 0, N * sizeof(T));
    q.memset(a.conv_state, 0, F * sizeof(float));
    auto bad = mem.get<unsigned>(2);
    q.memset(bad, 0, 2 * sizeof(unsigned));
    const auto out = a.norm_out;
    for (int t = 0; t < Steps; ++t) {
        arm.run(q, a, nullptr);
        q.parallel_for(sycl::range<1>(N), [=](sycl::id<1> ix) {
            const float x = float(state[ix[0]]);
            constexpr float limit =
                std::is_same_v<T, sycl::half> ? 65504.f : (std::is_same_v<T, BF> ? 0x1.fep127f : 0x1.fffffep127f);
            if (!sycl::isfinite(x) || sycl::fabs(x) >= limit) {
                sycl::atomic_ref<unsigned, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>
                    counter(bad[sycl::isfinite(x) ? 1 : 0]);
                counter.fetch_add(1);
            }
        });
        a.qkvz_in += C + Z;
        a.z_base = a.qkvz_in;
        a.g += V;
        a.beta += V;
        a.norm_out += Z;
    }
    auto counts = download(q, bad, 2);
    std::printf("T=%d %s nonfinite=%u saturated=%u\n", Steps, arm.name, counts[0], counts[1]);
    if (counts[0] || counts[1]) throw std::runtime_error("state range");
    auto tail = download(q, state, N);
    return {download(q, out, Steps * Z), std::vector<float>(tail.begin(), tail.end())};
}

void errors(const char* name, const char* field, const std::vector<float>& ref, const std::vector<float>& got) {
    double mx = 0, err = 0, aa = 0, bb = 0, ab = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = ref[i], b = got[i];
        if (!std::isfinite(a) || !std::isfinite(b)) throw std::runtime_error("nonfinite output");
        mx = std::max(mx, std::abs(a - b));
        err += (a - b) * (a - b);
        aa += a * a;
        bb += b * b;
        ab += a * b;
    }
    if (!aa || !bb) throw std::runtime_error("zero norm");
    std::printf("T=%d %s %s max_abs=%.9g rel_l2=%.9g cosine=%.12f\n", Steps, name, field, mx, std::sqrt(err / aa),
                ab / std::sqrt(aa * bb));
}
void drift(sycl::queue& q) {
    Arena mem{q};
    const auto a = inputs(mem, 1, 1, Steps);
    const auto ref = trace<float>(mem, a, {"fp32", baseline});
    const auto fp = trace<float>(mem, a, {"pair16", paired<16>});
    if (std::memcmp(ref.out.data(), fp.out.data(), Steps * Z * 4) ||
        std::memcmp(ref.state.data(), fp.state.data(), N * 4))
        throw std::runtime_error("FP32 drift");
    std::puts("T=2048 paired FP32 output and state exact");
    auto compare = [&](const char* name, const Trace& t) {
        errors(name, "all_outputs", ref.out, t.out);
        errors(name, "final_state", ref.state, t.state);
    };
    compare("fp16", trace<sycl::half>(mem, a, {"fp16", paired<16, sycl::half>, 2}));
    compare("bf16", trace<BF>(mem, a, {"bf16", paired<16, BF>, 2}));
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
        dev.get_info<sycl::ext::intel::info::device::free_memory>() < (size_t(19) << 30))
        throw std::runtime_error("insufficient free GPU memory");
    sycl::queue q(dev, sycl::property::queue::in_order{});
    std::printf("B70_GDN_WIDE_OPT=%d\n", b70::env_flag("B70_GDN_WIDE_OPT", true));
    screen(q, 32);
    screen(q, 16);
    drift(q);
    std::puts("W25K_DISPATCH_PASS");
} catch (const std::exception& e) {
    std::fprintf(stderr, "W25K failed: %s\n", e.what());
    return 1;
}
