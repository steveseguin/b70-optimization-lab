#!/usr/bin/env python3
"""Run the Inkling NVFP4 routing, grid bound and slot reduction on the CPU."""
from pathlib import Path
import subprocess
import tempfile


HEADER = Path(__file__).resolve().parents[1] / "include/kernels/moe/xe2_nvfp4_moe_dpas_m8.hpp"

# Substitute only the SYCL primitives. Each of the 128 lanes advances to its next
# workgroup barrier before any lane resumes. The exclusive scans visit lanes in
# subgroup order. SlotReduce is elementwise, so exercise one FP32 column at a time.
HARNESS = r"""
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cmath>
#include <coroutine>
#include <cstdint>
#include <exception>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <numeric>
#include <random>
#include <source_location>
#include <utility>
#include <vector>

constexpr int top_k = 8, width = 2304, capacity = 64;
using hf = uint16_t;
WORKSPACE
BOUND

namespace sycl {
using std::min;
using std::plus;
using std::popcount;
inline int ctz(uint32_t x) { return std::countr_zero(x); }
enum class memory_order { relaxed };
enum class memory_scope { work_group };
namespace access { enum class address_space { local_space }; }
template<class T, memory_order, memory_scope, access::address_space>
using atomic_ref = std::atomic_ref<T>;
struct subgroup {
    int tid;
    int get_local_linear_id() const { return tid % 16; }
    int get_group_linear_id() const { return tid / 16; }
};
inline int exclusive_scan_over_group(subgroup sg, int v, plus<int>,
                                     std::source_location site = std::source_location::current()) {
    static std::map<unsigned, int> sums;
    int& sum = sums[site.line()];
    if (sg.get_local_linear_id() == 0) sum = 0;
    return std::exchange(sum, sum + v);
}
}
namespace es {
template<class T, int N> using simd = T;
template<class T, int N> T block_load(const T* p) { return *p; }
}

struct Lane {
    struct promise_type {
        Lane get_return_object() { return {std::coroutine_handle<promise_type>::from_promise(*this)}; }
        std::suspend_always initial_suspend() noexcept { return {}; }
        std::suspend_always final_suspend() noexcept { return {}; }
        void return_void() {}
        void unhandled_exception() { std::terminate(); }
    };
    std::coroutine_handle<promise_type> h;
};

template<int RC>
void route(const std::vector<int>& ids, int local_experts, Workspace ws) {
    const int total_pairs = int(ids.size());
    const int* exp_ids = ids.data();
    uint32_t mlo[128], mhi[128];
    int sg_uniq_sum[9], sg_cnt_sum[8];
    auto run = [&](int tid) -> Lane {
        const sycl::subgroup sg{tid};
        ROUTER
    };
    std::array<Lane, 128> lanes;
    for (int tid = 0; tid < 128; ++tid) lanes[tid] = run(tid);
    while (!lanes[0].h.done())
        for (auto lane : lanes) { assert(!lane.h.done()); lane.h.resume(); }
    for (auto lane : lanes) { assert(lane.h.done()); lane.h.destroy(); }
}

float reduce(const float* down_slot, const int* d_slot_pos, const int* exp_ids,
             const float* exp_wts, const float* ds, size_t base, size_t e0) {
    REDUCTION
    return sum;
}

template<int RC>
void check_route(const std::vector<int>& ids, int ne, std::mt19937& rng) {
    int groups = -1;
    std::array<int, capacity> exp, cnt, off, pos;
    std::array<int, capacity * RC> tok, slot;
    exp.fill(-2); cnt.fill(-2); off.fill(-2); pos.fill(-2); tok.fill(-2); slot.fill(-2);
    Workspace ws{};
    ws.d_n_unique = &groups; ws.d_u_exp = exp.data(); ws.d_u_cnt = cnt.data();
    ws.d_u_tok = tok.data(); ws.d_u_off = off.data(); ws.d_slot_pos = pos.data();
    for (bool keep_slots : {false, true}) {
        pos.fill(-2);
        ws.d_u_slot = keep_slots ? slot.data() : nullptr;
        route<RC>(ids, ne, ws);
        int expected_row = 0, u = 0;
        for (int e = 0; e < ne; ++e) {
            std::vector<int> routed;
            for (int j = 0; j < int(ids.size()); ++j)
                if (ids[j] == e) routed.push_back(j);
            for (int start = 0; start < int(routed.size()); start += RC, ++u) {
                assert(u < groups && groups <= capacity && exp[u] == e);
                assert(off[u] == expected_row && cnt[u] == std::min(RC, int(routed.size()) - start));
                for (int c = 0; c < cnt[u]; ++c) {
                    const int j = routed[start + c];
                    assert(tok[u * RC + c] == j / top_k);
                    if (keep_slots) assert(slot[u * RC + c] == j);
                    assert(off[u] + c == pos[j] && pos[j] == expected_row++);
                }
            }
        }
        assert(expected_row <= int(ids.size()) && expected_row <= capacity);
        assert(u == groups && size_t(groups) <= max_groups_for_slots(ids.size(), ne, RC));
        for (size_t j = 0; j < ids.size(); ++j)
            if (ids[j] < 0 || ids[j] >= ne) assert(pos[j] == -1);
    }

    // Compare original scattered SlotReduce to the kernel reading compact rows.
    // Three independent columns cover cancellation, signed zero and random FP32.
    std::vector<float> compact(ids.size() * width, std::numeric_limits<float>::quiet_NaN());
    std::array<std::array<float, 3>, capacity> scattered;
    std::array<float, capacity> weights;
    std::vector<float> scales(ne);
    for (auto& scale : scales) scale = std::uniform_real_distribution<float>(0.1f, 3.0f)(rng);
    for (size_t j = 0; j < ids.size(); ++j) {
        weights[j] = std::uniform_real_distribution<float>(0.01f, 1.0f)(rng);
        const float sensitive[] = {0x1p24f, 1.0f, -0x1p24f, 0x1p-12f};
        scattered[j] = {sensitive[j % 4], -0.0f, std::uniform_real_distribution<float>(-200.f, 200.f)(rng)};
        if (pos[j] >= 0)
            std::copy_n(scattered[j].data(), 3, &compact[size_t(pos[j]) * width]);
    }
    for (const float* ds : {static_cast<float*>(nullptr), scales.data()}) {
        for (size_t base = 0; base < ids.size(); base += top_k) {
            for (int col = 0; col < 3; ++col) {
                float expected = 0.0f;
                bool first = true;
                for (int k = 0; k < top_k; ++k) {
                    const size_t j = base + k;
                    if (ids[j] < 0 || ids[j] >= ne) continue;
                    const float wt = weights[j] * (ds ? ds[ids[j]] : 1.0f);
                    const float term = scattered[j][col] * wt;
                    expected = first ? term : expected + term;
                    first = false;
                }
                const float actual = reduce(compact.data(), pos.data(), ids.data(), weights.data(), ds, base, col);
                assert(std::bit_cast<uint32_t>(expected) == std::bit_cast<uint32_t>(actual));
            }
        }
    }
}

void check_bound(int rc) {
    // best[active][owned] maximizes over every integer partition of owned into
    // active positive counts. Removing the final expert enumerates every case.
    int best[capacity + 1][capacity + 1];
    for (auto& row : best) std::fill_n(row, capacity + 1, -1);
    best[0][0] = 0;
    for (int active = 1; active <= capacity; ++active)
        for (int owned = active; owned <= capacity; ++owned)
            for (int count = 1; count <= owned; ++count) {
                int prev = best[active - 1][owned - count];
                if (prev >= 0)
                    best[active][owned] = std::max(best[active][owned], prev + (count + rc - 1) / rc);
            }
    for (int ne : {32, 64, 128}) {
        int maximum = 0;
        for (int slots = 0; slots <= capacity; ++slots) {
            for (int active = 0; active <= std::min(ne, slots); ++active)
                maximum = std::max(maximum, best[active][slots]);
            assert(size_t(maximum) == max_groups_for_slots(slots, ne, rc));
        }
    }
}

int main() {
    std::mt19937 rng(280);
    int cases = 0;
    for (int rc : {4, 8}) check_bound(rc);
    for (int m = 1; m <= 8; ++m) {
        for (int ne : {32, 64, 128}) {
            for (int rank = 0; rank < 128 / ne; ++rank) {
                for (int pattern = 0; pattern < 24; ++pattern) {
                    std::vector<int> ids(m * top_k);
                    for (int j = 0; j < int(ids.size()); ++j) {
                        int global;
                        switch (pattern) {
                        case 0: global = rank * ne; break;                         // all same
                        case 1: global = (rank * ne + j) % 128; break;              // all distinct
                        case 2: global = (rank * ne + ne) % 128; break;             // all peers for TP
                        case 3: global = rank * ne + (j & 1 ? ne - 1 : 0); break;  // endpoints
                        case 4: global = (rank * ne + 31 - (j % 32)) % 128; break; // repeated, permuted
                        case 5: global = j % 3 ? rank * ne : -1; break;            // masked slots
                        default: global = int(rng() % 128); break;
                        }
                        ids[j] = (global >= rank * ne && global < (rank + 1) * ne) ? global - rank * ne : -1;
                    }
                    if (pattern == 6) ids[0] = ne; // positive out-of-range ID
                    check_route<4>(ids, ne, rng);
                    check_route<8>(ids, ne, rng);
                    cases += 2;
                }
            }
        }
    }
    std::cout << cases << " routing cases and bitwise FP32 reductions passed; "
              << "all partition bounds through 64 slots passed\n";
}
"""


def main():
    source = HEADER.read_text()
    router = source.split("auto sg = it.get_sub_group();", 1)[1].split("\n    }\n};", 1)[0]
    router = router.replace("it.barrier(sycl::access::fence_space::local_space);", "co_await std::suspend_always{};")
    reducer = source.split("struct EsimdNvf4SlotReduceKernel", 1)[1]
    reducer = reducer[reducer.index("es::simd<float, 32> sum"):reducer.index("float* op")]
    workspace = "struct Workspace" + source.split("struct Workspace", 1)[1].split("};", 1)[0] + "};"
    bound_start = source.index("constexpr size_t max_groups_for_slots")
    bound = source[bound_start:source.index("\n}", bound_start) + 2]
    body = HARNESS.replace("WORKSPACE", workspace).replace("BOUND", bound)
    body = body.replace("ROUTER", router).replace("REDUCTION", reducer)
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "routing"
        subprocess.run(["g++", "-x", "c++", "-", "-o", str(exe), "-std=c++20", "-O2",
                        "-Wall", "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off"],
                       input=body, text=True, check=True)
        subprocess.run([exe], check=True)


if __name__ == "__main__":
    main()
