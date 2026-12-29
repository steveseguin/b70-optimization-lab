// Standalone Windows Xe-LPG microbenchmark. From the lab root in a oneAPI
// Visual Studio x64 PowerShell with icx, using the Xe-LPG CMake win32 headers:
//   $inc = @('include','include/runtime','include/loaders','build/windows-xe-lpg/win32') +
//          @('dpas','moe','attention','ssm','norm_hc','quant','sampling' | ForEach-Object {"include/kernels/$_"})
//   $flags = $inc | ForEach-Object {"-Iarcane/$_"}
//   $exe = "$env:TEMP/test_xe_lpg_muse_tiles.exe"
//   icx @flags /EHsc /O2 /MD /bigobj /utf-8 -Qstd:c++20 -DB70_XE_LPG=1 -DNOMINMAX -DWIN32_LEAN_AND_MEAN `
//       -fsycl -fsycl-targets=spir64 -fsycl-device-code-split=per_kernel /fp:precise /clang:-ffp-contract=off `
//       -foffload-fp32-prec-div -foffload-fp32-prec-sqrt arcane/tests/test_xe_lpg_muse_tiles.cpp "/Fe:$exe"
//   $env:ONEAPI_DEVICE_SELECTOR = 'level_zero:*'
//   & $exe C:\models\Arcane\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf 2
// Generated activations with real weights. Timings are diagnostic, in ms.
#include "device.hpp"
#include "gguf.hpp"
#include "xe_lpg_muse_tiles.hpp"
#include "xe2_gemv.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
#include <string_view>
#include <vector>

using namespace b70;

namespace {
template<class T>
struct DeviceArray {
    sycl::queue& queue;
    T* ptr;
    DeviceArray(sycl::queue& q, size_t n) : queue(q), ptr(sycl::malloc_device<T>(n, q)) {
        if (!ptr) throw std::bad_alloc();
    }
    DeviceArray(const DeviceArray&) = delete;
    ~DeviceArray() { sycl::free(ptr, queue); }
};

template<int R>
void project(sycl::queue& q, const DevWeight& w, const float* x, float* y, int m, bool decode) {
    if (decode)
        return q4k_uniform::launch<1, R>(q, w.ptr, x, y, w.N, w.K, ::b70::prof_emit);
    if (!xe_lpg_muse::try_prefill<R>(q, w, x, y, m, true, ::b70::prof_emit))
        throw std::logic_error("rejected a validated prompt shape");
}

int check(sycl::queue& q, const TensorInfo& t, int pairs) {
    if (!t.host_ptr || t.type != GGML_Q4_K || t.n_dims != 2 ||
        !t.ne[0] || t.ne[0] > 19968 || t.ne[0] % 256 ||
        !t.ne[1] || t.ne[1] > 202048 || t.ne[1] % 4 ||
        t.nbytes != (t.ne[0] / 256) * 144 * t.ne[1])
        throw std::invalid_argument("expected an aligned Q4_K Muse matrix: " + t.name);
    const int k = int(t.ne[0]), n = int(t.ne[1]);
    const bool head = t.name == "output.weight";
    const int limit = head ? 1 : 256;
    constexpr size_t guard = 32;
    std::mt19937 rng(265u + unsigned(k + n));
    std::vector<float> input(size_t(k) * limit);
    for (float& v : input) v = float(int(rng() % 65535u) - 32767) / 16384.f;
    DeviceArray<uint8_t> weights(q, t.nbytes);
    DeviceArray<float> x(q, input.size()), output(q, size_t(n) * limit + guard * 2);
    DeviceArray<uint32_t> flag(q, 1);
    const DevWeight w{.ptr = weights.ptr, .type = t.type, .N = n, .K = k, .nbytes = t.nbytes};
    float* y = output.ptr + guard;
    q.memcpy(w.ptr, t.host_ptr, t.nbytes);
    q.memcpy(x.ptr, input.data(), input.size() * sizeof(float));
    q.memset(flag.ptr, 0, sizeof(uint32_t));
    q4k_uniform::check(q, w, flag.ptr);
    uint32_t invalid = 0;
    q.memcpy(&invalid, flag.ptr, sizeof(invalid)).wait_and_throw();
    if (invalid) throw std::runtime_error("nonuniform matrix: " + t.name);

    DevWeight uneven = w;
    uneven.N -= 1;
    uneven.nbytes -= ggml_row_bytes(t.type, k);
    if (xe_lpg_muse::try_prefill<1>(q, w, x.ptr, y, 1, false, ::b70::prof_emit) ||
        xe_lpg_muse::try_prefill<2>(q, uneven, x.ptr, y, 1, true, ::b70::prof_emit) ||
        xe_lpg_muse::try_prefill<4>(q, w, x.ptr, y, 0, true, ::b70::prof_emit))
        throw std::logic_error("failed the dispatch guard checks");

    int checks = 0;
    // Zero selects the existing single-token verification path. One selects
    // one-token generic prefill, which follows a different summation order.
    for (int size : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 31, 32, 155, 256}) {
        if (head && size) break;  // The ordinary last-token vocabulary head.
        const int m = std::max(size, 1);
        const bool decode = size == 0;
        const char* phase = decode ? "decode" : "prefill";
        const size_t count = size_t(m) * n + 2 * guard;
        const size_t bytes = count * sizeof(float);
        std::vector<uint32_t> ref(count), got(count);
        auto launch = [&](int r) {
            if (!r) {
                if (decode) return q4k_uniform::project(q, w, x.ptr, y, 1, ::b70::prof_emit);
                return launch_gemm(q, w.type, w.ptr, x.ptr, y, n, k, m);
            }
            if (r == 1) return project<1>(q, w, x.ptr, y, m, decode);
            if (r == 2) return project<2>(q, w, x.ptr, y, m, decode);
            return project<4>(q, w, x.ptr, y, m, decode);
        };
        // Check exact bits after each launch. The reference must overwrite
        // every active word and neither it nor a candidate may touch a guard.
        auto verify = [&](int r) {
            q.memset(output.ptr, 0xff, bytes);
            launch(r);
            q.memcpy(got.data(), output.ptr, bytes).wait_and_throw();
            if (!r) {
                for (size_t j = 0; j < count; ++j) {
                    const bool pad = j < guard || j >= count - guard;
                    if (pad ? got[j] != 0xffffffffu : !std::isfinite(std::bit_cast<float>(got[j])))
                        throw std::runtime_error("reference is nonfinite, incomplete or out of bounds: " + t.name);
                }
                ref = got;
                return;
            }
            auto diff = std::mismatch(ref.begin(), ref.end(), got.begin());
            if (diff.first != ref.end()) {
                std::fprintf(stderr, "%s %s m=%d R=%d index=%td expected=%08x actual=%08x\n", t.name.c_str(), phase,
                             m, r, diff.first - ref.begin() - std::ptrdiff_t(guard), *diff.first, *diff.second);
                throw std::runtime_error("projection mismatch");
            }
            ++checks;
        };
        constexpr std::array<int, 4> variants{0, 1, 2, 4};
        for (int r : variants) verify(r);
        if (!decode && m != 2 && m != 4 && m != 8 && m != 17 && m != 32 && m != 155) continue;

        // JIT and copies were completed above. Alternate forward and reverse
        // order with a queue drain per variant to include submission latency.
        for (int pass = 0; pass < pairs * 2; ++pass) {
            double ms[4] = {};
            for (int i = 0; i < 4; ++i) {
                const int v = pass % 2 ? 3 - i : i;
                const auto start = std::chrono::steady_clock::now();
                launch(variants[v]);
                q.wait_and_throw();
                ms[v] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
            }
            std::printf("%s,%s,%d,%d,%d,%d,%.6f,%.6f,%.6f,%.6f\n", t.name.c_str(), phase, n, k, m, pass,
                        ms[0], ms[1], ms[2], ms[3]);
            std::fflush(stdout);
        }
    }
    return checks;
}
} // namespace

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3)
        throw std::invalid_argument("usage: test_xe_lpg_muse_tiles.exe <Muse INT4 GGUF> [pairs=1]");
    int pairs = 1;
    if (argc == 3) {
        const std::string_view v(argv[2]);
        auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), pairs);
        if (ec != std::errc{} || end != v.data() + v.size() || pairs < 1 || pairs > 20)
            throw std::invalid_argument("pairs must be an integer from 1 to 20");
    }
    if (!env_flag("B70_XE_LPG_FULL_TILES", true))
        throw std::invalid_argument("restore the production prefill baseline (B70_XE_LPG_FULL_TILES=1)");
    GGUFFile file(argv[1]);
    if (file.cfg.arch != "muse-glimmer") throw std::invalid_argument("expected a Muse Glimmer GGUF");
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list errors) {
        for (const auto& error : errors) std::rethrow_exception(error);
    }, sycl::property::queue::in_order{});
    std::fprintf(stderr, "GPU=%s pairs=%d\n", q.get_device().get_info<sycl::info::device::name>().c_str(), pairs);
    std::printf("tensor,phase,N,K,M,pass,current_ms,R1_ms,R2_ms,R4_ms\n");
    int checks = 0;
    // One real matrix per unique projection shape in the publisher INT4.
    for (const char* name : {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_output.weight",
                             "blk.0.ffn_gate.weight", "blk.0.ffn_down.weight", "output.weight"})
        checks += check(q, file.require(name), pairs);
    std::fprintf(stderr, "PASS %d bitwise projection comparisons including guards\n", checks);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
