// No-model Gemma sliding RoPE canary (#247). Not linked into Arcane.
#include "../../shared/xe2_ops.hpp"

#include <algorithm>
#include <bit>
#include <cstdint>
#include <iostream>
#include <new>
#include <random>
#include <stdexcept>

namespace {
template <class T> struct Shared {
    Shared(sycl::queue& q, std::size_t n) : q(q), ptr(sycl::malloc_shared<T>(n, q)) {
        if (!ptr) throw std::bad_alloc();
    }
    ~Shared() { sycl::free(ptr, q); }
    Shared(const Shared&) = delete;
    Shared& operator=(const Shared&) = delete;
    sycl::queue& q;
    T* ptr;
};

constexpr int wg = 256;
constexpr float sentinel = -123.03125f;
constexpr std::size_t guard = 32;
auto bits(float x) { return std::bit_cast<std::uint32_t>(x); }

sycl::nd_range<1> grid(int n) {
    return sycl::nd_range<1>(((n + wg - 1) / wg) * wg, wg);
}

void make_angles(sycl::queue& q, sycl::float2* table, int M, int rope_dim,
                 int pos0, float theta) {
    const int half = rope_dim / 2;
    const int total = M * half;
    q.parallel_for(grid(total), [=](sycl::nd_item<1> it) {
        const int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        const int i = g % half;
        const int m = g / half;
        const float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        const float angle = static_cast<float>(pos0 + m) * freq;
        table[g] = sycl::float2(sycl::cos(angle), sycl::sin(angle));
    });
}

void table_rope(sycl::queue& q, float* data, const sycl::float2* table, int M,
                int heads, int head_dim, int rope_dim, bool use_row_zero = false) {
    const int half = rope_dim / 2;
    const int total = M * heads * half;
    q.parallel_for(grid(total), [=](sycl::nd_item<1> it) {
        const int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        const int i = g % half;
        const int tmp = g / half;
        const int m = tmp / heads;
        const auto cs = table[(use_row_zero ? 0 : m) * half + i];
        float* p = data + static_cast<std::size_t>(tmp) * head_dim;
        const float x0 = p[i], x1 = p[i + half];
        p[i] = x0 * cs.x() - x1 * cs.y();
        p[i + half] = x0 * cs.y() + x1 * cs.x();
    });
}

struct Totals {
    std::size_t values = 0, wrong_row = 0;
    int cases = 0;
};

void compare(sycl::queue& q, std::mt19937& rng, int M, int pos0, int head_dim,
             int rope_dim, Totals& totals) {
    constexpr float theta = 10000.0f;
    constexpr int q_heads = 8, k_heads = 2;
    const auto nq = static_cast<std::size_t>(M) * q_heads * head_dim;
    const auto nk = static_cast<std::size_t>(M) * k_heads * head_dim;
    Shared<float> stock_q(q, nq + 2 * guard), table_q(q, nq + 2 * guard);
    Shared<float> stock_k(q, nk + 2 * guard), table_k(q, nk + 2 * guard), bad_k(q, nk + 2 * guard);
    const auto na = static_cast<std::size_t>(M) * (rope_dim / 2);
    Shared<sycl::float2> angles(q, na + 2 * guard);
    std::fill_n(angles.ptr, na + 2 * guard, sycl::float2(sentinel, sentinel));
    std::uniform_real_distribution<float> sample(-3.0f, 3.0f);
    auto init = [&](std::size_t n, float* old, float* next) {
        for (std::size_t i = 0; i < n + 2 * guard; ++i) {
            const float x = i < guard || i >= n + guard ? sentinel :
                (i % 17 == 0 ? -0.0f : i % 19 == 0 ? 0.0f : sample(rng));
            old[i] = next[i] = x;
        }
    };
    init(nq, stock_q.ptr, table_q.ptr);
    init(nk, stock_k.ptr, table_k.ptr);
    std::copy_n(stock_k.ptr, nk + 2 * guard, bad_k.ptr);
    try {
        b70::launch_rope(q, stock_q.ptr + guard, M, q_heads, head_dim, rope_dim, pos0, theta, true);
        b70::launch_rope(q, stock_k.ptr + guard, M, k_heads, head_dim, rope_dim, pos0, theta, true);
        make_angles(q, angles.ptr + guard, M, rope_dim, pos0, theta);
        table_rope(q, table_q.ptr + guard, angles.ptr + guard, M, q_heads, head_dim, rope_dim);
        table_rope(q, table_k.ptr + guard, angles.ptr + guard, M, k_heads, head_dim, rope_dim);
        if (M > 1) table_rope(q, bad_k.ptr + guard, angles.ptr + guard, M, k_heads, head_dim, rope_dim, true);
        q.wait_and_throw();
    } catch (...) {
        try { q.wait(); } catch (...) {}
        throw;
    }
    auto verify = [&](std::size_t n, const float* old, const float* next, const char* kind) {
        for (std::size_t i = 0; i < n + 2 * guard; ++i) {
            const bool edge = i < guard || i >= n + guard;
            if (edge && (bits(old[i]) != bits(sentinel) || bits(next[i]) != bits(sentinel)))
                throw std::runtime_error("RoPE tensor guard overwritten");
            if (bits(old[i]) != bits(next[i])) {
                std::cerr << kind << " mismatch: M=" << M << " pos0=" << pos0
                          << " head_dim=" << head_dim << " rope_dim=" << rope_dim
                          << " element=" << i - guard << '\n';
                throw std::runtime_error("RoPE is not bit-exact");
            }
        }
        totals.values += n;
    };
    verify(nq, stock_q.ptr, table_q.ptr, "Q");
    verify(nk, stock_k.ptr, table_k.ptr, "K");
    for (std::size_t i = 0; i < na + 2 * guard; ++i) {
        if ((i < guard || i >= na + guard) &&
            (bits(angles.ptr[i].x()) != bits(sentinel) || bits(angles.ptr[i].y()) != bits(sentinel)))
            throw std::runtime_error("RoPE table guard overwritten");
    }
    if (M > 1) {
        std::size_t different = 0;
        for (std::size_t i = guard; i < nk + guard; ++i)
            different += bits(bad_k.ptr[i]) != bits(stock_k.ptr[i]);
        if (!different) throw std::runtime_error("Wrong-row control did not differ");
        totals.wrong_row += different;
    }
    ++totals.cases;
}
} // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::mt19937 rng(247);
        Totals totals;
        for (int dim : {256, 512})
            for (int rd : {128, 256})
                for (int M : {1, 3, 255, 256})
                    for (int pos : {0, 255, 511, 1023, 8191, 32760})
                        compare(q, rng, M, pos, dim, rd, totals);
        std::cout << totals.cases << " cases, " << totals.values << " bit checks, "
                  << totals.wrong_row << " values reject a wrong table row\n";
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
