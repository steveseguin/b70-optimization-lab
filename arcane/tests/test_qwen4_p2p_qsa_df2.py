#!/usr/bin/env python3
"""Run the QSA gather and DFlash-2 host helpers on CPU with deterministic input."""
import os
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile

# Reuse the brace-matching helper used by Arcane's other standalone CPU gates.
sys.dont_write_bytecode = True
from test_wave15i_ple_fuse_mrope_mtp import block, method

ARCANE = Path(__file__).resolve().parents[1]
MODELS = ARCANE / "src/models"
RUNTIME = ARCANE / "include/runtime"

# Only the queue and SYCL value types are simulated. Each padded work-item runs
# the production operator on ordinary CPU memory.
HARNESS = r"""
#include "qwen4_dflash2_host.hpp"
#include <cassert>
#include <iostream>
#include <new>
#include <random>
#include <thread>
#if defined(__x86_64__)
#include <immintrin.h>
#define B70_QDF2_HOST_AVX512 1
#endif

namespace sycl {
using half = _Float16;
using std::bit_cast;
struct alignas(16) uint4 { std::array<uint32_t, 4> words; bool operator==(const uint4&) const = default; };
struct event {};
template<int> struct nd_item {
    size_t index;
    size_t get_global_linear_id() const { return index; }
};
template<int> struct nd_range { size_t global, local; };
struct queue {
    bool is_in_order() const { return true; }
    template<class K> event parallel_for(nd_range<1> range, K k) const {
        assert(range.global % range.local == 0);
        for (size_t i = 0; i < range.global; ++i) k(nd_item<1>{i});
        return {};
    }
};
namespace ext::oneapi::experimental {
struct properties_tag {};
struct properties { template<class... P> explicit properties(P...) {} };
template<int> inline constexpr int sub_group_size = 0;
}
namespace ext::intel::experimental { template<int> inline constexpr int grf_size = 0; }
}
namespace b70 {
inline bool env_flag(const char* name, bool def) {
    const char* value = std::getenv(name);
    return value ? std::string(value) == "1" : def;
}
}
using namespace b70;
using namespace b70::qdf2;

static thread_local bool forbid_allocation = false;
void* operator new(size_t n) {
    if (forbid_allocation) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, size_t) noexcept { std::free(p); }
"""

CHECKS = r"""
void test_merge(std::mt19937& rng) {
    for (int tp : {1, 2, 4}) {
        std::vector<Cand> input(tp * TOPK);
        for (int trial = 0; trial < 128; ++trial) {
            for (int i = 0; i < tp * TOPK; ++i) {
                const float ties[] = {-0.0f, 0.0f, 2.5f, -4.0f, INFINITY, -INFINITY, NAN};
                input[i] = {ties[rng() % std::size(ties)], i};
            }
            std::shuffle(input.begin(), input.end(), rng);
            Cand actual[TOPK], expected[TOPK];
            merge_topk16(input.data(), tp, expected);
            forbid_allocation = true;
            merge_topk16_local(input.data(), tp, actual);
            forbid_allocation = false;
            assert(std::memcmp(actual, expected, sizeof(actual)) == 0);
        }
    }
}

sycl::uint4 row_word(size_t i) {
    const auto x = static_cast<uint32_t>(i);
    return {{x, ~x, x ^ 0x7fc03512u, x ^ 0x80000000u}};
}

void test_strip(int M, int first_sparse, int tp, int width) {
    constexpr int max_rows = 128;
    const size_t stride = width / 4;
    const sycl::uint4 poison{{0xdeadbeef, 42, 13, 0xbadbeef}};
    std::vector<sycl::uint4> dst(M * stride + 256, poison);
    sycl::queue q;
    for (int first = first_sparse; first < M; first += max_rows) {
        const int rows = std::min(M - first, max_rows);
        std::vector<std::vector<sycl::uint4>> src(tp, std::vector<sycl::uint4>(rows * stride + 256, poison));
        std::vector<const float*> pointers(tp);
        // Build each rank's input directly from its row count. Only the strip's
        // intersection with owned rows is initialized, exactly as in staging.
        int next = 0;
        for (int r = 0; r < tp; ++r) {
            const int start = next;
            next += M / tp + (r < M % tp);
            for (int row = std::max(start, first); row < std::min(next, first + rows); ++row)
                for (size_t v = 0; v < stride; ++v)
                    src[r][(row - first) * stride + v] = row_word(row * stride + v);
            std::fill(src[r].end() - 256, src[r].end(), row_word(0xffffffffu));
            pointers[r] = reinterpret_cast<const float*>(src[r].data());
        }
        launch_tp_p2p_qsa_allgather(q, tp, pointers.data(), reinterpret_cast<int32_t*>(dst.data() + first * stride),
                                    first, rows, width, M);
        // Every work-item in the rounded-up tail must leave future rows untouched.
        for (size_t i = (first + rows) * stride; i < (first + rows) * stride + 256; ++i)
            assert(dst[i] == poison);
    }
    for (size_t i = 0; i < dst.size(); ++i)
        assert(dst[i] == (i >= first_sparse * stride && i < M * stride ? row_word(i) : poison));
}

void test_qsa(std::mt19937& rng) {
    for (int tp : {2, 4}) {
        for (int M : {1, 3, 8, 127, 128, 129, 257, 512, 513})
            for (int first : {0, M / tp, M / 2, M - 1, M})
                test_strip(M, first, tp, 512);
        for (int t = 0; t < 80; ++t) {
            const int M = 1 + rng() % 1024;
            test_strip(M, rng() % (M + 1), tp, 4 * (1 + rng() % 33));
        }
    }
}

void test_selector(std::mt19937& rng) {
    Fixture f;
    constexpr int ids = 89;
    const int blocks = ids * (R / GGUF_Q8_BLK);
    std::uniform_real_distribution<float> scale(0.00003f, 0.37f), gate(-1.0f, 1.0f);
    for (auto* book : {&f.h_cb_prev_, &f.h_cb_next_}) {
        book->resize(blocks * GGUF_Q8_BYTES);
        for (int b = 0; b < blocks; ++b) {
            auto* data = book->data() + b * GGUF_Q8_BYTES;
            uint16_t bits = f32_to_f16_bits(scale(rng));
            data[0] = static_cast<uint8_t>(bits);
            data[1] = static_cast<uint8_t>(bits >> 8);
            for (int i = 0; i < GGUF_Q8_BLK; ++i) data[i + 2] = static_cast<uint8_t>(rng());
        }
    }
    for (int n = 1; n <= MAX_DRAFT; ++n) {
        f.h_cands_.resize(n * TOPK);
        for (auto& c : f.h_cands_) c = {gate(rng), static_cast<int32_t>(rng() % ids)};
        f.h_cands_[0].id = -1;
        f.h_cands_[TOPK - 1].id = VOCAB;
        f.h_cands_[1].val = NAN;
        f.h_gate_.resize(n * R);
        for (auto& v : f.h_gate_) v = gate(rng);
        f.h_ids_.resize(n * TOPK);
        f.h_scores_.resize(n * TOPK * TOPK);
        for (int anchor : {2, -1}) {
            f.host_selector_scores(n, anchor);
            const auto baseline = f.h_scores_;
            // Independent scalar reference using the host GGUF reader and a
            // rounded multiply and add for each rr, including invalid IDs.
            for (int s = 0; s < n; ++s) for (int p = 0; p < TOPK; ++p) {
                const int pid = s ? f.h_cands_[(s - 1) * TOPK + p].id : anchor;
                for (int k = 0; k < TOPK; ++k) {
                    const auto c = f.h_cands_[s * TOPK + k];
                    float expected = -INFINITY;
                    if (pid >= 0 && pid < VOCAB && c.id >= 0 && c.id < VOCAB && is_finite_f32(c.val)) {
                        float acc = 0;
                        for (int rr = 0; rr < R; ++rr) {
                            const float prev = read_q8_0_elem(f.h_cb_prev_.data(), pid, rr, R) * f.h_gate_[s * R + rr];
                            acc += prev * read_q8_0_elem(f.h_cb_next_.data(), c.id, rr, R);
                        }
                        expected = c.val + acc;
                    }
                    assert(std::bit_cast<uint32_t>(baseline[(s * TOPK + p) * TOPK + k]) ==
                           std::bit_cast<uint32_t>(expected));
                }
            }
            for (int tp : {2, 4}) {
                std::fill(f.h_scores_.begin(), f.h_scores_.end(), NAN);
                std::fill(f.h_ids_.begin(), f.h_ids_.end(), -999);
                std::vector<std::thread> workers;
                for (int r = 0; r < tp; ++r)
                    workers.emplace_back([&, r] {
                        const int begin = r * (n / tp) + std::min(r, n % tp);
                        const int end = begin + n / tp + (r < n % tp);
                        if (begin == end) return;
                        const int first = std::max(0, begin - 1) * TOPK;
                        std::array<Cand, MAX_DRAFT * TOPK> local;
                        local.fill(make_sentinel_cand());
                        std::copy_n(f.h_cands_.begin() + first, end * TOPK - first, local.begin() + first);
                        f.host_selector_scores_rows(begin, end, anchor, local.data());
                    });
                for (auto& worker : workers) worker.join();
                assert(std::memcmp(baseline.data(), f.h_scores_.data(), baseline.size() * sizeof(float)) == 0);
                for (int i = 0; i < n * TOPK; ++i) assert(f.h_ids_[i] == f.h_cands_[i].id);
            }
        }
    }
}

int main() {
    std::mt19937 rng(0x64327352u);
    test_qsa(rng);
    test_merge(rng);
    test_selector(rng);
    std::cout << "PASS QSA strip gather, allocation-free merge, bit-exact selector (1/2/4 workers)\n";
}
"""


def host_program():
    p2p = (RUNTIME / "tp_p2p_hc_fused.hpp").read_text()
    df2 = (MODELS / "qwen4_dflash2.hpp").read_text()
    graph = (MODELS / "qwen4_graph.hpp").read_text()
    ranks = next(line for line in (RUNTIME / "tp_allreduce.hpp").read_text().splitlines()
                 if line.startswith("inline constexpr int TP_MAX_RANKS ="))
    selector = df2[df2.index("    static float q8_scale_host("):df2.index("    void host_selector_scores_rows(")]
    return "\n".join((
        HARNESS,
        block(p2p, "template <int TP>\nstruct TpP2pQsaAllGatherU4Kernel"),
        method(p2p, "inline sycl::event launch_tp_p2p_qsa_allgather("),
        ranks,
        method(graph, "static void merge_topk16_local("),
        """struct Fixture {
            std::vector<Cand> h_cands_;
            std::vector<int32_t> h_ids_;
            std::vector<float> h_gate_, h_scores_;
            std::vector<uint8_t> h_cb_prev_, h_cb_next_;
        """,
        selector, method(df2, "void host_selector_scores_rows("), "};",
        CHECKS,
    ))


def test_qwen4_p2p_qsa_df2():
    with tempfile.TemporaryDirectory(prefix="qwen4-qsa-df2-cpu-") as tmp:
        exe = Path(tmp) / "probe"
        compiler = shlex.split(os.environ.get("CXX") or "c++")
        flags = ["-std=c++20", "-Wall", "-Wextra", "-Werror", "-fno-fast-math", "-ffp-contract=off", "-pthread"]
        if "clang" in compiler[-1] or "icpx" in compiler[-1]:
            flags.append("-fp-model=precise" if "icpx" in compiler[-1] else "-ffp-model=precise")
            flags.append("-ffp-contract=off")
        subprocess.run([*compiler, *flags, "-I", str(MODELS), "-x", "c++", "-", "-o", str(exe)],
                       input=host_program(), text=True, check=True)
        for avx in ("0", "1"):
            subprocess.run([exe], env={**os.environ, "B70_DF2_AVX512_SELECT": avx}, check=True)


if __name__ == "__main__":
    test_qwen4_p2p_qsa_df2()
