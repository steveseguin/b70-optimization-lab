#!/usr/bin/env python3
"""Issue #646 CPU failure-injection gate for DeepSeek41Graph f32_shadow lifecycle.

Extracts the real free_f32_shadows() and build_f32_shadows() methods verbatim from
arcane/src/models/deepseek41_graph.hpp and exercises them against mock SYCL queues
with injected wait(), malloc_device(), and aligned_alloc_device() failures under ASan+UBSan.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
import unittest
from pathlib import Path

GRAPH = Path(__file__).resolve().parents[1] / "src" / "models" / "deepseek41_graph.hpp"


def extract_method(text: str, sig: str) -> str:
    start = text.index(sig)
    brace = text.index("{", start)
    depth = 0
    for i in range(brace, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise AssertionError(f"unbalanced braces for {sig}")


HARNESS = r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace dsv41_graph_detail {
inline constexpr size_t kMaxRanks = 6;
inline constexpr int kExperts = 384, kEmbd = 5120, kIdxQ = 1280, kQLora = 1280, kIdxHeads = 64;
} // namespace dsv41_graph_detail

namespace dsv41_f32_fast {
inline constexpr size_t shadow_bytes(int N, int K) { return size_t(N) * size_t(K) * 2; }
} // namespace dsv41_f32_fast

namespace sycl {
struct queue {
    int rank = 0;
    bool fail_wait = false;
    bool fail_alloc = false;
    bool fail_bad = false;
    int waits = 0, frees = 0, allocs = 0;
    void wait() {
        ++waits;
        if (fail_wait) throw std::runtime_error("injected queue wait failure");
    }
    void wait_and_throw() { wait(); }
    void memset(void* p, int v, size_t n) { std::memset(p, v, n); }
    void memcpy(void* dst, const void* src, size_t n) { std::memcpy(dst, src, n); }
};

inline std::unordered_map<void*, int>& live_allocs() {
    static std::unordered_map<void*, int> m;
    return m;
}
inline size_t live_count() { return live_allocs().size(); }

template <class T>
T* aligned_alloc_device(size_t align, size_t count, queue& q) {
    (void)align;
    ++q.allocs;
    if (q.fail_alloc) return nullptr;
    void* p = std::malloc(count * sizeof(T));
    if (!p) throw std::bad_alloc();
    live_allocs()[p] = q.rank;
    return static_cast<T*>(p);
}

template <class T>
T* malloc_device(size_t count, queue& q) {
    ++q.allocs;
    if (q.fail_bad) return nullptr;
    void* p = std::malloc(count * sizeof(T));
    if (!p) throw std::bad_alloc();
    live_allocs()[p] = q.rank;
    return static_cast<T*>(p);
}

inline void free(void* p, queue& q) {
    auto it = live_allocs().find(p);
    assert(it != live_allocs().end());
    assert(it->second == q.rank);
    live_allocs().erase(it);
    ++q.frees;
    std::free(p);
}
} // namespace sycl

namespace dsv41_f32_fast {
inline void launch_build_shadow(sycl::queue&, const float*, uint8_t*, int, int, uint32_t* bad) {
    *bad = 0;
}
} // namespace dsv41_f32_fast

struct DenseBufferFree {
    sycl::queue* q = nullptr;
    void operator()(uint8_t* p) const noexcept {
        if (p && q) {
            try { q->wait(); sycl::free(p, *q); } catch (...) {}
        }
    }
    void operator()(uint32_t* p) const noexcept {
        if (p && q) {
            try { q->wait(); sycl::free(p, *q); } catch (...) {}
        }
    }
};
using DenseBuffer = std::unique_ptr<uint8_t, DenseBufferFree>;

struct Dev {
    sycl::queue q;
    size_t avail = size_t{2} << 30;
    size_t reserve = size_t{512} << 20;
};
struct Block {
    int owner = 0;
    bool topk_source = false;
    const float *router = nullptr, *idx_q_b = nullptr, *idx_proj = nullptr;
    const uint8_t *router_bf16 = nullptr, *idx_q_b_bf16 = nullptr, *idx_proj_bf16 = nullptr;
};

struct MockGraph {
    int n_ranks_ = 6;
    bool f32_fast_ = true, f32_dpas_ = true, f32_shadows_ready_ = false, f32_shadows_valid_ = true, state_valid = true;
    std::array<Dev, 6> devs{};
    std::vector<Block> blocks{};
    std::array<DenseBuffer, 6> f32_shadow_{};
    std::array<size_t, 6> f32_shadow_bytes_{};
    bool offload_any() const noexcept { return false; }
    static size_t reserve_bytes(const Dev& d) noexcept { return d.reserve; }
    static size_t free_bytes(const Dev& d) noexcept { return d.avail; }
    static double now_s() noexcept { return 0.0; }

    #include "shadow_methods.inc"

    void init_default() {
        for (int r = 0; r < n_ranks_; ++r) devs[size_t(r)].q.rank = r;
        blocks.resize(6);
        for (int r = 0; r < 6; ++r) {
            blocks[size_t(r)].owner = r;
            blocks[size_t(r)].topk_source = (r == 3);
        }
    }
};

static void test_healthy_cycle() {
    MockGraph g;
    g.init_default();
    g.build_f32_shadows();
    assert(g.f32_shadows_ready_ && g.f32_shadows_valid_ && g.state_valid);
    for (int r = 0; r < 6; ++r) assert(g.f32_shadow_[size_t(r)] && g.f32_shadow_bytes_[size_t(r)] > 0);
    assert(g.free_f32_shadows());
    assert(!g.f32_shadows_ready_ && g.f32_shadows_valid_ && g.state_valid);
    for (int r = 0; r < 6; ++r) assert(!g.f32_shadow_[size_t(r)] && g.f32_shadow_bytes_[size_t(r)] == 0);
    assert(sycl::live_count() == 0);
}

static void test_single_rank_wait_failure_retains_and_poisons() {
    MockGraph g;
    g.init_default();
    g.build_f32_shadows();
    const uint8_t* ptr3 = g.f32_shadow_[3].get();
    const size_t bytes3 = g.f32_shadow_bytes_[3];
    g.devs[3].q.fail_wait = true;
    assert(!g.free_f32_shadows());
    assert(!g.f32_shadows_ready_ && !g.f32_shadows_valid_ && !g.state_valid);
    // Ranks 0,1,2,4,5 freed cleanly; rank 3 retained with exact accounting.
    for (int r = 0; r < 6; ++r) {
        if (r == 3) {
            assert(g.f32_shadow_[3].get() == ptr3);
            assert(g.f32_shadow_bytes_[3] == bytes3);
        } else {
            assert(!g.f32_shadow_[size_t(r)] && g.f32_shadow_bytes_[size_t(r)] == 0);
        }
    }
    // Rebuild must refuse to overwrite retained allocation or revalidate.
    g.build_f32_shadows();
    assert(!g.f32_shadows_ready_ && !g.f32_shadows_valid_ && !g.state_valid);
    assert(g.f32_shadow_[3].get() == ptr3 && g.f32_shadow_bytes_[3] == bytes3);
    // Teardown retry after driver recovers releases cleanly.
    g.devs[3].q.fail_wait = false;
    assert(g.free_f32_shadows());
    assert(!g.f32_shadows_valid_ && !g.state_valid); // latch stays poisoned
    assert(sycl::live_count() == 0);
}

static void test_reserve_skip_and_alloc_rollback() {
    MockGraph g;
    g.init_default();
    g.devs[4].avail = size_t{256} << 20;
    g.build_f32_shadows();
    assert(!g.f32_shadows_ready_ && g.f32_shadows_valid_ && g.state_valid);
    assert(sycl::live_count() == 0);

    g.devs[4].avail = size_t{2} << 30;
    g.devs[2].q.fail_alloc = true;
    g.build_f32_shadows();
    assert(!g.f32_shadows_ready_ && g.f32_shadows_valid_ && g.state_valid);
    for (int r = 0; r < 6; ++r) assert(!g.f32_shadow_[size_t(r)] && g.f32_shadow_bytes_[size_t(r)] == 0);
    assert(sycl::live_count() == 0);

    // Scratch bad-flag alloc failure after shadow buffers are allocated rolls back cleanly.
    g.devs[2].q.fail_alloc = false;
    g.devs[5].q.fail_bad = true;
    g.build_f32_shadows();
    assert(!g.f32_shadows_ready_ && g.f32_shadows_valid_ && g.state_valid);
    for (int r = 0; r < 6; ++r) assert(!g.f32_shadow_[size_t(r)] && g.f32_shadow_bytes_[size_t(r)] == 0);
    assert(sycl::live_count() == 0);
}

static void test_build_refuses_preexisting_retained_buffer() {
    MockGraph g;
    g.init_default();
    g.f32_shadow_[1] = DenseBuffer(sycl::aligned_alloc_device<uint8_t>(64, 128, g.devs[1].q),
                                   DenseBufferFree{&g.devs[1].q});
    g.f32_shadow_bytes_[1] = 128;
    uint8_t* orig = g.f32_shadow_[1].get();
    g.build_f32_shadows();
    assert(!g.f32_shadows_ready_ && !g.f32_shadows_valid_ && !g.state_valid);
    assert(g.f32_shadow_[1].get() == orig && g.f32_shadow_bytes_[1] == 128);
    assert(g.free_f32_shadows());
    assert(sycl::live_count() == 0);
}

int main() {
    test_healthy_cycle();
    test_single_rank_wait_failure_retains_and_poisons();
    test_reserve_skip_and_alloc_rollback();
    test_build_refuses_preexisting_retained_buffer();
    std::printf("DSV41_F32_SHADOW_FAIL_CPU_OK\n");
    return 0;
}
"""


class DeepSeek41F32ShadowFailTests(unittest.TestCase):
    def test_shadow_failure_injection(self):
        text = GRAPH.read_text()
        free_fn = extract_method(text, "bool free_f32_shadows() noexcept")
        build_fn = extract_method(text, "void build_f32_shadows()")
        # Replace guarded region cleanly for host mock compile.
        build_fn = re.sub(r"#if !defined\(B70_SHARED_HOST_ONLY\) && !defined\(B70_XE_LPG\)", "", build_fn)
        build_fn = re.sub(r"#endif\s*\}\s*$", "}", build_fn)
        with tempfile.TemporaryDirectory(prefix="dsv41-w28n-shadow-") as tmp:
            t = Path(tmp)
            (t / "shadow_methods.inc").write_text(free_fn + "\n" + build_fn + "\n")
            src = t / "test.cpp"
            exe = t / "test"
            src.write_text(HARNESS)
            subprocess.run(
                ["g++", "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
                 "-fsanitize=address,undefined", f"-I{t}", str(src), "-o", str(exe)],
                check=True,
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True, check=True, timeout=60)
            self.assertIn("DSV41_F32_SHADOW_FAIL_CPU_OK", res.stdout)


if __name__ == "__main__":
    unittest.main()
