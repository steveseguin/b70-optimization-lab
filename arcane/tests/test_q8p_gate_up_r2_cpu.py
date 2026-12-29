#!/usr/bin/env python3
"""Replay the split and grouped #306 R2 kernel bodies with checked CPU loads."""
from pathlib import Path
import re
import subprocess
import tempfile

if __package__:
    from .arcane_include import ARCANE, include_flags
else:
    from arcane_include import ARCANE, include_flags


def kernel_body(source, name):
    """Keep the device indexing, accumulation and stores. Substitute only the ESIMD API."""
    kernel = source.split("struct " + name + " {", 1)[1].split("\n};", 1)[0]
    body = kernel.split("constexpr auto al = es::properties{es::alignment<16>};", 1)[1]
    body = body.rsplit("\n    }", 1)[0]
    return re.sub(r"^ *#pragma unroll *$", "", body, flags=re.M)


CPP = r"""
#include "xe2_q8p_gate_up_r2.hpp"
#include <array>
#include <cassert>
#include <functional>
#include <type_traits>

using namespace b70;
using q8p_gate_up_detail::WG;
static_assert(WG == 16);
static_assert(q8p_gate_up_wg_per_mat(10752) == 336);

struct Item {
    size_t group, lane;
    size_t get_group(int) const { return group; }
    size_t get_local_id(int) const { return lane; }
    size_t get_global_id(int) const { return group * WG + lane; }
};

// Bounds are established independently from the expected split matrix and row.
// A padded lane must return without calling either block_load or output.
struct Access {
    const uint8_t* weights;
    size_t quant_bytes, total_bytes;
    const float* input;
    size_t input_bytes;
    float* result;
    unsigned char* writes;
    size_t result_size;
    bool padding;
} access_log;

static float& output(float* y, size_t i) {
    auto& a = access_log;
    assert(!a.padding && y == a.result && i < a.result_size);
    assert(++a.writes[i] == 1);
    return y[i];
}

namespace sycl {
struct half {
    uint16_t bits;
    operator float() const { return f16_bits_to_f32(bits); }
};
}

namespace es {
template<class T, int N>
struct simd {
    std::array<T, N> data;
    simd() = default;
    simd(T value) { data.fill(value); }
    template<class U> simd(const simd<U, N>& v) {
        for (int i = 0; i < N; ++i) data[i] = static_cast<T>(v[i]);
    }
    T operator[](int i) const { return data[i]; }
    template<class U> auto bit_cast_view() const {
        return std::bit_cast<simd<U, N * sizeof(T) / sizeof(U)>>(*this);
    }
    template<int Count, int Stride> auto select(int start) const {
        assert(start >= 0 && start + (Count - 1) * Stride < N);
        simd<T, Count> v;
        for (int i = 0; i < Count; ++i) v.data[i] = data[start + i * Stride];
        return v;
    }
    friend simd operator*(simd a, const simd& b) {
        for (int i = 0; i < N; ++i) a.data[i] *= b[i];
        return a;
    }
    void operator+=(const simd& b) {
        for (int i = 0; i < N; ++i) data[i] += b[i];
    }
};

template<class T, int N>
simd<T, N> block_load(const T* p, int alignment) {
    const auto& a = access_log;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    assert(!a.padding && addr % alignment == 0);
    uintptr_t begin = reinterpret_cast<uintptr_t>(a.weights);
    uintptr_t end = begin + a.total_bytes;
    if constexpr (std::is_same_v<T, uint16_t>) {
        begin += a.quant_bytes;
    } else if constexpr (std::is_same_v<T, uint32_t>) {
        end = begin + a.quant_bytes;
    } else {
        static_assert(std::is_same_v<T, float>);
        begin = reinterpret_cast<uintptr_t>(a.input);
        end = begin + a.input_bytes;
    }
    assert(addr >= begin && addr <= end && N * sizeof(T) <= end - addr);
    simd<T, N> v;
    std::memcpy(v.data.data(), p, N * sizeof(T));
    return v;
}

// Both replays use the same FP32 tree. Device reduction lowering is outside this test.
template<class T, int N, class Op>
T reduce(simd<T, N> v, Op add) {
    for (int stride = N / 2; stride; stride /= 2)
        for (int i = 0; i < stride; ++i) v.data[i] = add(v[i], v[i + stride]);
    return v[0];
}
} // namespace es

constexpr int al = 16;
template<int M_CONST>
void split(Item it, const uint8_t* W, const float* X, float* Y, int N, int K) {
    const int n_blocks = K / 32;
    const float* bias = nullptr;
    const bool add_to_y = false;
    @split@
}

template<int M_CONST>
void grouped(Item it, const uint8_t* W_gate, const uint8_t* W_up, const float* X,
             float* Y_gate, float* Y_up, int N, int K, int wg_per_mat) {
    const int n_blocks = K / 32;
    @grouped@
}

static void check_guards() {
    constexpr auto P = GGML_Q8_0_P;
    alignas(16) uint8_t raw[6][16384]{};
    auto eligible = [&](int M, uint32_t gate, uint32_t up, int N, int K, int missing = -1) {
        auto ptr = [&](int i) -> void* { return i == missing ? nullptr : raw[i]; };
        return can_launch_q8p_gate_up_r2(M, gate, ptr(0), up, ptr(1),
                                         reinterpret_cast<const float*>(ptr(2)),
                                         reinterpret_cast<float*>(ptr(3)),
                                         reinterpret_cast<float*>(ptr(4)), N, K);
    };
    assert(!eligible(0, P, P, 4096, 2048));
    assert(!eligible(3, P, P, 4096, 2048));
    assert(!eligible(1, GGML_Q8_0, P, 4096, 2048));
    assert(!eligible(2, P, GGML_Q8_0, 4096, 2048));
    assert(!eligible(1, P, P, 4095, 2048));
    assert(!eligible(1, P, P, 4096, 1792));
    assert(!eligible(2, P, P, 4096, 2080));
    for (int i = 0; i < 5; ++i) assert(!eligible(1, P, P, 4096, 2048, i));
    assert(!can_launch_q8p_gate_up_r2(1, P, raw[0] + 4, P, raw[1], reinterpret_cast<const float*>(raw[2]),
                                     reinterpret_cast<float*>(raw[3]), reinterpret_cast<float*>(raw[4]), 4096, 2048));
    assert(!can_launch_q8p_gate_up_r2(1, P, raw[0], P, raw[1] + 8, reinterpret_cast<const float*>(raw[2]),
                                     reinterpret_cast<float*>(raw[3]), reinterpret_cast<float*>(raw[4]), 4096, 2048));
    assert(!can_launch_q8p_gate_up_r2(1, P, raw[0], P, raw[1], reinterpret_cast<const float*>(raw[2] + 4),
                                     reinterpret_cast<float*>(raw[3]), reinterpret_cast<float*>(raw[4]), 4096, 2048));
    assert(!can_launch_q8p_gate_up_r2(1, P, raw[0], P, raw[1], reinterpret_cast<const float*>(raw[2]),
                                     reinterpret_cast<float*>(raw[3]), reinterpret_cast<float*>(raw[3]) + 64, 4096, 2048));
    assert(!can_launch_q8p_gate_up_r2(1, P, raw[0], P, raw[1], reinterpret_cast<const float*>(raw[2]),
                                     reinterpret_cast<float*>(raw[2]) + 64, reinterpret_cast<float*>(raw[4]), 4096, 2048));
}

static size_t cases = 0, groups = 0, destinations = 0, padding = 0;

template<int M>
void replay(int N, int K) {
    const size_t qs = size_t(N) * K;
    const size_t bytes = qs + size_t(N) * (K / 32) * 2;
    const size_t slots = size_t(M) * N;
    const size_t split_groups = (N + 31u) / 32u;
    const int wg_per_mat = q8p_gate_up_wg_per_mat(N);
    assert(size_t(wg_per_mat) == split_groups);
    std::vector<uint8_t> W[2];
    std::vector<float> X(M * K), ref[2], Y[2];
    std::vector<unsigned char> seen[2];
    uint32_t seed = 17;
    auto next = [&]() { return seed = seed * 1664525u + 1013904223u; };
    for (float& x : X) x = (int(next() >> 8) - 8388608) * 1.1e-7f;

    for (int mat : {0, 1}) {
        W[mat].resize(bytes);
        ref[mat].resize(slots);
        Y[mat].resize(slots);
        seen[mat].resize(slots);
        for (size_t i = 0; i < qs; ++i) W[mat][i] = uint8_t(next() >> 24);
        for (size_t i = qs; i < bytes; i += 2) {
            // Finite, disjoint FP16 scale ranges for the two projections.
            const uint16_t bits = 0x2000 + mat * 0x1000 + (next() >> 20);
            std::memcpy(W[mat].data() + i, &bits, sizeof(bits));
        }
    }
    assert(can_launch_q8p_gate_up_r2(M, GGML_Q8_0_P, W[0].data(), GGML_Q8_0_P, W[1].data(),
                                     X.data(), Y[0].data(), Y[1].data(), N, K));

    auto expect = [&](size_t mat, size_t pair) {
        access_log = {W[mat].data(), qs, bytes, X.data(), X.size() * sizeof(float),
                      Y[mat].data(), seen[mat].data(), slots, pair * 2 >= size_t(N)};
    };
    for (int mat : {0, 1}) {
        for (size_t i = 0; i < split_groups * WG; ++i) {
            expect(mat, i);
            split<M>({i / WG, i % WG}, W[mat].data(), X.data(), ref[mat].data(), N, K);
        }
    }
    for (size_t gid = 0; gid < 2 * size_t(wg_per_mat); ++gid) {
        ++groups;
        for (size_t lane = 0; lane < WG; ++lane) {
            expect(gid / split_groups, (gid % split_groups) * WG + lane);
            padding += access_log.padding;
            grouped<M>({gid, lane}, W[0].data(), W[1].data(), X.data(),
                       Y[0].data(), Y[1].data(), N, K, wg_per_mat);
        }
    }
    for (int mat : {0, 1}) {
        for (auto count : seen[mat]) assert(count == 1);
        assert(std::memcmp(Y[mat].data(), ref[mat].data(), slots * sizeof(float)) == 0);
        destinations += slots;
    }
    ++cases;
}

int main() {
    check_guards();
    for (int N : {4096, 4097, 6144, 8192, 8193, 10752, 11008}) {
        for (int K : {2048, 2560}) {
            replay<1>(N, K);
            replay<2>(N, K);
        }
    }
    assert(cases == 28 && padding > 0);
    std::printf("PASS #306 CPU R2: %zu shapes, %zu groups, %zu padding lanes, "
                "%zu outputs written once and bit-identical to split\n",
                cases, groups, padding, destinations);
}
"""


def main():
    graph = (ARCANE / "src/models/lfm3_graph.hpp").read_text(encoding="utf-8")
    assert re.search(r'#include "[^"]*xe2_q8p_gate_up_r2\.hpp"', graph)
    assert 'env_flag("B70_LFM_Q8P_GATE_UP_FUSED", true)' in graph
    assert re.search(r"q8p_gate_up_fused_\s*&&\s*can_launch_q8p_gate_up_r2\(", graph)
    assert "launch_gemv_q8p_gate_up_r2(dev->q," in graph

    dpas = ARCANE / "include/kernels/dpas"
    split = kernel_body((dpas / "xe2_gemv.hpp").read_text(encoding="utf-8"), "GemvQ8PR2EsimdKernel")
    grouped = kernel_body((ARCANE / "src/models/xe2_q8p_gate_up_r2.hpp").read_text(encoding="utf-8"),
                          "GemvQ8PGateUpR2EsimdKernel")
    # Instrument the actual output indices without changing the stored values.
    grouped = re.sub(r"\bY\[([^\]]+)\]", r"output(Y, \1)", grouped)
    cpp = CPP.replace("@split@", split).replace("@grouped@", grouped)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "q8p_gate_up_r2"
        subprocess.run(["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                        "-ffp-contract=off", "-DB70_SHARED_HOST_ONLY", *include_flags(),
                        "-x", "c++", "-", "-o", str(exe)], input=cpp, text=True, check=True)
        subprocess.run([exe], check=True, timeout=120)


if __name__ == "__main__":
    main()
