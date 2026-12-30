// Wave-25H host checks for DeepSeek-V4.1 --slots 32: argument validation,
// preflight sizing and the 16-slot kernel slicing used by the wide launchers.
// g++ -std=c++20 -DB70_SHARED_HOST_ONLY -O1 -g -fsanitize=address,undefined
//     -fno-omit-frame-pointer -Iarcane/include -Iarcane/include/runtime
//     -Iarcane/include/loaders -Iarcane/include/kernels/sampling (etc.)
#include "../src/models/deepseek41_graph.hpp"
#include "../include/kernels/attention/xe2_dsv41_wide_attn.hpp"

#include <array>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace {
namespace g = b70::dsv41_graph_detail;
namespace a = b70::dsv41_attn;

#define CHECK(expr) do { if (!(expr)) throw std::runtime_error(std::string("failed: ") + #expr + " line " + std::to_string(__LINE__)); } while (false)

static_assert(g::kMaxWideSlots == 128 && a::kMaxWideSlots == 128 && a::kWide32Slots == 32 && a::kKernelMaxSlots == 16);
// The device descriptors keep their Wave-25E 16-slot size (832 B for top-k).
static_assert(sizeof(a::KernelWideAttnSlots) == 16 * (2 * sizeof(void*) + 4 * sizeof(int32_t)));
static_assert(sizeof(a::KernelWideTopkSlots) == 16 * (4 * sizeof(void*) + 5 * sizeof(int32_t)));
static_assert(sizeof(a::KernelWideTopkSlots) <= 832 && sizeof(a::KernelWideAttnSlots) <= 832);
static_assert(std::is_trivially_copyable_v<a::WideAttnSlots> && std::is_trivially_copyable_v<a::WideTopkSlots>);

int arguments() {
    constexpr int N = g::kMaxWideSlots, ctx = 256, vocab = 129280;
    int checks = 0;
    std::array<int32_t, N + 1> tokens{}, slots{}, pos{};
    std::vector<int> current(N);
    std::iota(current.begin(), current.end(), 3);
    const auto fill = [&](int B) {
        for (int m = 0; m < B; ++m) {
            slots[m] = B - 1 - m; // reversed, so row order != slot order
            pos[m] = current[slots[m]];
            tokens[m] = m % 2 ? vocab - 1 : m;
        }
    };
    const auto error = [&](int capacity, int B) {
        ++checks;
        return g::dsv41_wide_args_error(capacity, tokens.data(), slots.data(), pos.data(), B, current, ctx, vocab);
    };
    for (int cap = 2; cap <= N; ++cap)
        for (int B = 1; B <= cap; ++B) {
            fill(B);
            CHECK(error(cap, B).empty());
        }
    fill(N);
    CHECK(!error(N, 0).empty());
    CHECK(!error(N, N + 1).empty());    // above global host max
    CHECK(!error(N + 1, 2).empty());    // capacity above global host max
    CHECK(!error(1, 1).empty());        // single-slot graphs never take the wide path
    CHECK(!error(16, 17).empty());      // B above a smaller capacity
    // Duplicates anywhere in N rows, including across 16/32/64-row slice boundaries.
    for (int i : {0, 15, 16, 31, 32, 63, 64, N - 1}) {
        fill(N);
        slots[i] = slots[(i + 17) % N];
        CHECK(!error(N, N).empty());
    }
    fill(N);
    slots[N - 1] = N;                   // out of range at capacity N
    CHECK(!error(N, N).empty());
    slots[N - 1] = -1;
    CHECK(!error(N, N).empty());
    fill(N);
    CHECK(error(N, N).empty());
    fill(2);
    slots[0] = 20;                      // valid at N slots, out of range at 20
    slots[1] = 1;
    pos[1] = current[1];
    pos[0] = current[20];
    CHECK(error(N, 2).empty() && !error(20, 2).empty());
    fill(N);
    pos[20] = current[slots[20]] + 1;   // wrong continuation position in the second slice
    CHECK(!error(N, N).empty());
    pos[20] = 0;                        // a fresh request may start in any slot
    CHECK(error(N, N).empty());
    pos[20] = ctx;
    CHECK(!error(N, N).empty());
    fill(N);
    tokens[N - 1] = vocab;
    CHECK(!error(N, N).empty());
    tokens[N - 1] = -1;
    CHECK(!error(N, N).empty());
    fill(N);
    std::vector<int> short_pos(N - 1);
    CHECK(!g::dsv41_wide_args_error(N, tokens.data(), slots.data(), pos.data(), 1, short_pos, ctx, vocab).empty());
    CHECK(!g::dsv41_wide_args_error(N, nullptr, slots.data(), pos.data(), 1, current, ctx, vocab).empty());
    CHECK(!g::dsv41_wide_args_error(N, tokens.data(), nullptr, pos.data(), 1, current, ctx, vocab).empty());
    CHECK(!g::dsv41_wide_args_error(N, tokens.data(), slots.data(), nullptr, 1, current, ctx, vocab).empty());
    return checks + 4;
}

int sizing() {
    int checks = 0;
    constexpr int swa = 128, hd = 512;
    for (int slots = 1; slots <= a::kMaxWideSlots; ++slots) {
        for (int base : {1, 8}) {
            const int chunk = a::wide_min_chunk(base, slots);
            CHECK(chunk == std::max(base, slots));
            // Lightning scratch covers every slice offset: first * stride + n * stride <= M * stride.
            CHECK(a::select_scratch_floats_needed(chunk) >= size_t(slots) * 4608);
            for (int rows : {chunk, 64, 128, 512, 2048}) {
                const size_t actual = a::wide_window_elements(swa, rows, slots, hd);
                CHECK(actual == std::max(size_t(swa + rows), size_t(slots) * swa) * hd);
                // Slice i stages rows [16 i, 16 i + n) of [slots, swa, hd] scratch.
                CHECK(actual >= size_t(slots) * swa * hd);
                checks += 2;
            }
        }
        constexpr size_t per_slot = (size_t{1} << 30) + 317;
        CHECK(g::dsv41_wide_cache_bytes_estimate(per_slot, slots) == per_slot * size_t(slots));
        CHECK(g::dsv41_wide_cache_bytes_estimate(0, slots) == 0);
        checks += 4;
    }
    // ~240 MiB/card claim: 32 vs 16 slots adds 16 x per_slot.
    CHECK(g::dsv41_wide_cache_bytes_estimate(15 << 20, 32) - g::dsv41_wide_cache_bytes_estimate(15 << 20, 16) ==
          size_t(16) * (15 << 20));
    return checks + 1;
}

int slicing() {
    int checks = 0;
    std::vector<unsigned char> arena(8192);
    CHECK(a::wide_slice_count(0) == 0);
    CHECK(a::wide32_slice_count(0) == 0);
    for (int M = 1; M <= a::kMaxWideSlots; ++M) {
        const int n = a::wide_slice_count(M);
        CHECK(n == (M + a::kKernelMaxSlots - 1) / a::kKernelMaxSlots);
        std::vector<int> seen(size_t(M), 0);
        int next = 0;
        for (int i = 0; i < n; ++i) {
            const a::WideSlice x = a::wide_slice(M, i);
            CHECK(x.first == next && x.first == a::kKernelMaxSlots * i);
            CHECK(x.count >= 1 && x.count <= a::kKernelMaxSlots && x.first + x.count <= M);
            for (int r = 0; r < x.count; ++r) ++seen[size_t(x.first + r)];
            next = x.first + x.count;
            // Biased pointer offsets stay inside the [M, ...] buffers.
            constexpr size_t width = 64 * 512, window = 128 * 512, stride = 4608;
            CHECK((size_t(x.first) + size_t(x.count)) * width <= size_t(M) * width);
            CHECK((size_t(x.first) + size_t(x.count)) * window <= size_t(M) * window);
            CHECK((size_t(x.first) + size_t(x.count)) * stride <= size_t(M) * stride);
            CHECK((size_t(x.first) + size_t(x.count)) * (width / 32) <= size_t(M) * (width / 32));
            checks += 7;
        }
        CHECK(next == M);
        for (int v : seen) CHECK(v == 1);

        // 32-slot slicing (fixed and even) partitions [0, M) without gaps or overlap.
        const int n32 = a::wide32_slice_count(M);
        CHECK(n32 == (M + a::kWide32Slots - 1) / a::kWide32Slots);
        int next32 = 0, next_even = 0;
        for (int i = 0; i < n32; ++i) {
            const a::WideSlice x32 = a::wide32_slice(M, i);
            CHECK(x32.first == next32 && x32.first == a::kWide32Slots * i);
            CHECK(x32.count >= 1 && x32.count <= a::kWide32Slots && x32.first + x32.count <= M);
            next32 = x32.first + x32.count;
            const a::WideSlice xe = a::wide32_even_slice(M, i);
            CHECK(xe.first == next_even && xe.count >= 1 && xe.count <= a::kWide32Slots && xe.first + xe.count <= M);
            if (M >= 34) CHECK(xe.count >= 17);
            next_even = xe.first + xe.count;
            checks += 4;
        }
        CHECK(next32 == M && next_even == M);

        // Descriptor slicing is a lossless row map and outputs return to the same rows.
        a::WideAttnSlots attn{};
        a::WideTopkSlots topk{};
        for (int m = 0; m < M; ++m) {
            attn.ring_f16[m] = arena.data() + 8 * m;
            attn.comp_rows_f16[m] = arena.data() + 1024 + 8 * m;
            attn.pos[m] = 1000 + m;
            attn.prev[m] = std::min(attn.pos[m], 127);
            attn.k_sel[m] = 3 * m;
            attn.n_comp[m] = 5 * m;
            topk.comp_rows_f16[m] = arena.data() + 2048 + 8 * m;
            topk.cand_in[m] = reinterpret_cast<const int32_t*>(arena.data() + 3072 + 4 * m);
            topk.cand_out[m] = reinterpret_cast<int32_t*>(arena.data() + 4096 + 4 * m);
            topk.topk_out[m] = reinterpret_cast<int32_t*>(arena.data() + 5120 + 4 * m);
            topk.pos[m] = 2000 + m;
            topk.n_comp[m] = 7 * m;
            topk.k_blk_in[m] = m;
        }
        a::WideTopkSlots out = topk;
        for (int i = 0; i < n; ++i) {
            const a::WideSlice x = a::wide_slice(M, i);
            const auto ka = a::slice_wide_slots(attn, x);
            auto kt = a::slice_wide_slots(topk, x);
            for (int r = 0; r < a::kKernelMaxSlots; ++r) {
                const int m = x.first + r;
                if (r < x.count) {
                    CHECK(ka.ring_f16[r] == attn.ring_f16[m] && ka.comp_rows_f16[r] == attn.comp_rows_f16[m]);
                    CHECK(ka.pos[r] == attn.pos[m] && ka.prev[r] == attn.prev[m]);
                    CHECK(ka.k_sel[r] == attn.k_sel[m] && ka.n_comp[r] == attn.n_comp[m]);
                    CHECK(kt.comp_rows_f16[r] == topk.comp_rows_f16[m] && kt.cand_in[r] == topk.cand_in[m]);
                    CHECK(kt.cand_out[r] == topk.cand_out[m] && kt.topk_out[r] == topk.topk_out[m]);
                    CHECK(kt.pos[r] == topk.pos[m] && kt.n_comp[r] == topk.n_comp[m] && kt.k_blk_in[r] == m);
                    kt.k_sel_out[r] = 10000 + m;
                    kt.k_blk_out[r] = 20000 + m;
                    kt.k_blk_in[r] = m % 3 ? m : 0;
                } else { // unused kernel lanes stay zero / null
                    CHECK(!ka.ring_f16[r] && !ka.comp_rows_f16[r] && !ka.pos[r] && !ka.k_sel[r]);
                    CHECK(!kt.comp_rows_f16[r] && !kt.topk_out[r] && !kt.n_comp[r]);
                }
                ++checks;
            }
            a::unslice_wide_outputs(out, kt, x);
        }
        for (int m = 0; m < a::kMaxWideSlots; ++m) {
            if (m < M) {
                CHECK(out.k_sel_out[m] == 10000 + m && out.k_blk_out[m] == 20000 + m);
                CHECK(out.k_blk_in[m] == (m % 3 ? m : 0));
            } else {
                CHECK(!out.k_sel_out[m] && !out.k_blk_out[m] && !out.k_blk_in[m]);
            }
            // Inputs are never written back.
            CHECK(out.topk_out[m] == topk.topk_out[m] && out.n_comp[m] == topk.n_comp[m]);
            ++checks;
        }
    }
    return checks;
}
} // namespace

int main() {
    try {
        const int n_args = arguments();
        const int n_size = sizing();
        const int n_slice = slicing();
        std::printf("W25H_DSV41_S32_CPU_PASS args=%d sizing=%d slicing=%d\n", n_args, n_size, n_slice);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "W25H_DSV41_S32_CPU_FAIL %s\n", e.what());
        return 1;
    }
}
