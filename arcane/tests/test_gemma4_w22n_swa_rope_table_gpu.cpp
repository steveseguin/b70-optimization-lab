// Wave-22N / Issue #247: exact Gemma-4 SWA per-chunk RoPE table parity and Card-5 ABBA benchmark.
#include "gemma4_swa_rope_table.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

void host_checks() {
    using b70::gemma4_swa_rope_table_eligible;
    require(b70::gemma4_swa_rope_table_env_enabled() == ([] {
        const char* v = std::getenv("B70_GEMMA4_SWA_ROPE_TABLE");
        return v && v[0] != '\0' && std::strcmp(v, "0") != 0 &&
               std::strcmp(v, "false") != 0 && std::strcmp(v, "FALSE") != 0 &&
               std::strcmp(v, "off") != 0 && std::strcmp(v, "OFF") != 0;
    }()), "env override");
    const auto eligible = [&](bool enabled = true, bool wide = false, bool swa = true, bool rf = false,
                              bool ordered = true, int M = 256, int max_M = 256, int hd = 256, int rd = 256,
                              float theta = 10000.0f, const void* scratch = reinterpret_cast<const void*>(1)) {
        return gemma4_swa_rope_table_eligible(enabled, wide, swa, rf, ordered, M, max_M, hd, rd, theta, scratch);
    };
    require(eligible(), "nominal M=256 SWA admission");
    for (int m : {1, 2, 3, 32, 255}) require(!eligible(true, false, true, false, true, m), "M<256 untouched");
    require(!eligible(true, false, true, false, true, 257, 256), "M>max_M rejected");
    require(eligible(true, false, true, false, true, 257, 512), "M<=max_M admission");
    require(!eligible(false), "default-off arm");
    require(!eligible(true, true), "wide untouched");
    require(!eligible(true, false, false), "global RoPE untouched");
    require(!eligible(true, false, true, true), "rope factors untouched");
    require(!eligible(true, false, true, false, false), "out-of-order queue untouched");
    require(!eligible(true, false, true, false, true, 256, 256, 128, 256), "head_dim<rope_dim rejected");
    require(!eligible(true, false, true, false, true, 256, 256, 256, 255), "odd rope_dim rejected");
    require(!eligible(true, false, true, false, true, 256, 256, 256, 0), "zero rope_dim rejected");
    require(!eligible(true, false, true, false, true, 256, 256, 256, 256, 0.0f), "zero theta rejected");
    require(!eligible(true, false, true, false, true, 256, 256, 256, 256, -1.0f), "negative theta rejected");
    require(!eligible(true, false, true, false, true, 256, 256, 256, 256, 10000.0f, nullptr), "missing scratch rejected");
    std::printf("CPU W22N_SWA_ROPE_TABLE checks=%zu failures=0 env=%d\n", checks,
                b70::gemma4_swa_rope_table_env_enabled() ? 1 : 0);
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
constexpr int kGuard = 32;
constexpr float kSentinel = -123.03125f;

template <class T>
struct Shared {
    Shared(sycl::queue& q, size_t n) : q(q), ptr(sycl::malloc_shared<T>(n, q)) {
        if (!ptr) throw std::bad_alloc();
    }
    ~Shared() { sycl::free(ptr, q); }
    Shared(const Shared&) = delete;
    Shared& operator=(const Shared&) = delete;
    sycl::queue& q;
    T* ptr;
};

uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }

void parity(sycl::queue& q) {
    std::mt19937 rng(247);
    std::uniform_real_distribution<float> sample(-3.0f, 3.0f);
    size_t cases = 0, values = 0, wrong_row = 0;
    for (int head_dim : {256, 512}) {
        for (int rope_dim : {128, 256}) {
            for (int M : {1, 3, 255, 256}) {
                for (int pos0 : {0, 255, 511, 1023, 8191, 32760}) {
                    constexpr int q_heads = 8, k_heads = 2;
                    constexpr float theta = 10000.0f;
                    const size_t nq = size_t(M) * q_heads * head_dim;
                    const size_t nk = size_t(M) * k_heads * head_dim;
                    const size_t nt = size_t(M) * (rope_dim / 2);
                    Shared<float> sq(q, nq + 2 * kGuard), tq(q, nq + 2 * kGuard);
                    Shared<float> sk(q, nk + 2 * kGuard), tk(q, nk + 2 * kGuard), bad(q, nk + 2 * kGuard);
                    Shared<sycl::float2> table(q, nt + 2 * kGuard);
                    auto init = [&](size_t n, float* a, float* b) {
                        for (size_t i = 0; i < n + 2 * kGuard; ++i) {
                            const float x = i < size_t(kGuard) || i >= n + kGuard ? kSentinel :
                                ((i % 17 == 0) ? -0.0f : (i % 19 == 0) ? 0.0f : sample(rng));
                            a[i] = b[i] = x;
                        }
                    };
                    init(nq, sq.ptr, tq.ptr);
                    init(nk, sk.ptr, tk.ptr);
                    std::copy_n(sk.ptr, nk + 2 * kGuard, bad.ptr);
                    std::fill_n(table.ptr, nt + 2 * kGuard, sycl::float2(kSentinel, kSentinel));
                    float* sqp = sq.ptr + kGuard;
                    float* skp = sk.ptr + kGuard;
                    float* tqp = tq.ptr + kGuard;
                    float* tkp = tk.ptr + kGuard;
                    float* badp = bad.ptr + kGuard;
                    sycl::float2* tp = table.ptr + kGuard;
                    b70::launch_rope(q, sqp, M, q_heads, head_dim, rope_dim, pos0, theta, true);
                    b70::launch_rope(q, skp, M, k_heads, head_dim, rope_dim, pos0, theta, true);
                    b70::launch_gemma4_swa_rope_table_build(q, tp, M, rope_dim, pos0, theta);
                    b70::launch_gemma4_swa_rope_table_apply(q, tqp, tp, M, q_heads, head_dim, rope_dim);
                    b70::launch_gemma4_swa_rope_table_apply(q, tkp, tp, M, k_heads, head_dim, rope_dim);
                    if (M > 1) {
                        // Negative control: row 1 incorrectly reuses row 0.
                        q.memcpy(tp + rope_dim / 2, tp, size_t(rope_dim / 2) * sizeof(sycl::float2));
                        b70::launch_gemma4_swa_rope_table_apply(q, badp, tp, M, k_heads, head_dim, rope_dim);
                    }
                    q.wait_and_throw();
                    require(std::memcmp(sq.ptr, tq.ptr, (nq + 2 * kGuard) * sizeof(float)) == 0, "Q memcmp != 0");
                    require(std::memcmp(sk.ptr, tk.ptr, (nk + 2 * kGuard) * sizeof(float)) == 0, "K memcmp != 0");
                    for (size_t i = 0; i < nq + 2 * kGuard; ++i)
                        if (i < size_t(kGuard) || i >= nq + kGuard)
                            require(bits(sq.ptr[i]) == bits(kSentinel) && bits(tq.ptr[i]) == bits(kSentinel), "Q guard");
                    for (size_t i = 0; i < nk + 2 * kGuard; ++i)
                        if (i < size_t(kGuard) || i >= nk + kGuard)
                            require(bits(sk.ptr[i]) == bits(kSentinel) && bits(tk.ptr[i]) == bits(kSentinel), "K guard");
                    for (size_t i = 0; i < nt + 2 * kGuard; ++i)
                        if (i < size_t(kGuard) || i >= nt + kGuard)
                            require(bits(table.ptr[i].x()) == bits(kSentinel) &&
                                    bits(table.ptr[i].y()) == bits(kSentinel), "table guard");
                    if (M > 1) {
                        size_t different = 0;
                        for (size_t i = 0; i < nk; ++i) different += bits(badp[i]) != bits(skp[i]);
                        require(different != 0, "wrong-row negative control did not differ");
                        wrong_row += different;
                    }
                    values += nq + nk;
                    ++cases;
                    std::printf("PARITY case=%zu M=%d pos0=%d head_dim=%d rope_dim=%d memcmp=0 max_ulp_diff=0\n",
                                cases, M, pos0, head_dim, rope_dim);
                }
            }
        }
    }
    require(cases == 96, "parity case count");
    std::printf("W22N_SWA_ROPE_TABLE_PARITY cases=%zu values=%zu memcmp=0 wrong_row_differences=%zu\n",
                cases, values, wrong_row);
}

template <class F>
double measure_us(sycl::queue& q, int rounds, F&& fn) {
    fn();
    q.wait_and_throw();
    const auto begin = std::chrono::steady_clock::now();
    for (int r = 0; r < rounds; ++r) fn();
    q.wait_and_throw();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - begin).count() / rounds;
}

void benchmark(sycl::queue& q, bool table_mode) {
    constexpr int M = 256, hd = 256, rd = 256, qh = 8, kh = 2, pos0 = 1536;
    constexpr float theta = 10000.0f;
    constexpr int rounds = 32;
    Shared<float> qbuf(q, size_t(M) * qh * hd), kbuf(q, size_t(M) * kh * hd);
    Shared<sycl::float2> table(q, size_t(M) * (rd / 2));
    q.fill(qbuf.ptr, 0.125f, size_t(M) * qh * hd);
    q.fill(kbuf.ptr, -0.25f, size_t(M) * kh * hd);
    b70::launch_gemma4_swa_rope_table_build(q, table.ptr, M, rd, pos0, theta);
    q.wait_and_throw();
    for (const char* sequence : {"full", "writer"}) {
        const bool full = std::strcmp(sequence, "full") == 0;
        const int layers = full ? 35 : 20;
        double stock = 0.0, build = 0.0, apply = 0.0;
        if (!table_mode) {
            stock = measure_us(q, rounds, [&] {
                for (int l = 0; l < layers; ++l) {
                    if (full) b70::launch_rope(q, qbuf.ptr, M, qh, hd, rd, pos0, theta, true);
                    b70::launch_rope(q, kbuf.ptr, M, kh, hd, rd, pos0, theta, true);
                }
            });
        } else {
            build = measure_us(q, rounds, [&] {
                for (int l = 0; l < layers; ++l)
                    b70::launch_gemma4_swa_rope_table_build(q, table.ptr, M, rd, pos0, theta);
            });
            apply = measure_us(q, rounds, [&] {
                for (int l = 0; l < layers; ++l) {
                    if (full) b70::launch_gemma4_swa_rope_table_apply(q, qbuf.ptr, table.ptr, M, qh, hd, rd);
                    b70::launch_gemma4_swa_rope_table_apply(q, kbuf.ptr, table.ptr, M, kh, hd, rd);
                }
            });
        }
        std::printf("BENCH sequence=%s mode=%s stock_rope_us=%.6f table_build_us=%.6f "
                    "table_apply_us=%.6f table_total_us=%.6f\n",
                    sequence, table_mode ? "table" : "stock", stock, build, apply, build + apply);
    }
    std::printf("W22N_SWA_ROPE_TABLE_BENCH_DONE mode=%s rounds=%d\n", table_mode ? "table" : "stock", rounds);
}
#endif // B70_SHARED_HOST_ONLY
} // namespace

int main(int argc, char** argv) try {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)argc; (void)argv;
    host_checks();
    return 0;
#else
    if (argc == 1) {
        host_checks();
        return 0;
    }
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode != "--gpu-parity" && mode != "--gpu-stock" && mode != "--gpu-table")
        throw std::invalid_argument("use --gpu-parity, --gpu-stock, or --gpu-table");
    host_checks();
    const char* affinity = std::getenv("ZE_AFFINITY_MASK");
    require(affinity && std::strcmp(affinity, "5") == 0, "ZE_AFFINITY_MASK=5 required");
    const sycl::device dev{sycl::gpu_selector_v};
    const auto name = dev.get_info<sycl::info::device::name>();
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:e3:00.0" &&
            name.find("B70") != std::string::npos, "Card 5 B70 required");
    sycl::queue q(dev, sycl::property::queue::in_order{});
    std::printf("DEVICE name=%s pci=%s affinity=%s\n", name.c_str(), pci.c_str(), affinity);
    if (mode == "--gpu-parity") parity(q);
    else benchmark(q, mode == "--gpu-table");
    q.wait_and_throw();
    return 0;
#endif
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
