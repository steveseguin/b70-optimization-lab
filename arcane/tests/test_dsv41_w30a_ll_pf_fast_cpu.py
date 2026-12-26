#!/usr/bin/env python3
"""Wave-30A CPU contract gate for deepseek41_lossless_pf_fast.hpp and its graph/slice wiring.

Compiles tiny host-only C++20 harnesses with g++ -O2 -fsanitize=address,undefined -Werror
under B70_SHARED_HOST_ONLY (plus B70_NO_FMA, INK_NO_FMA and B70_XE_LPG variants) and
checks the Python-visible source contracts of the prefill-slice hooks and graph banner.
"""
from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "arcane" / "src" / "models"
PF_HEADER = MODELS / "deepseek41_lossless_pf_fast.hpp"
SLICE_HEADER = MODELS / "deepseek41_lossless_prefill_slice.hpp"
GRAPH_HEADER = MODELS / "deepseek41_graph.hpp"

INCLUDES = [
    "-Iarcane/include",
    "-Iarcane/include/loaders",
    "-Iarcane/include/runtime",
    "-Iarcane/src/models",
]


def extract_braced(text: str, sig: str) -> str:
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
#include "deepseek41_lossless_pf_fast.hpp"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace pf = b70::dsv41_ll_pf_fast;
using pf::Family;
using pf::Range;

namespace b70::dsv41_ll_pf_fast {
__SWIZZLE_STRUCT__
}

static constexpr Family kAll[] = {
    Family::wq_b, Family::wo_b, Family::sh_down, Family::wq_a, Family::wo_a,
    Family::shexp, Family::dual_qkv, Family::q5k_shexp, Family::q5k_sh_down, Family::none,
};

static void test_min_m() {
    const int expected[10] = {17, 17, 17, 32, 17, 64, 32, 32, 64, 0};
    for (int i = 0; i < 10; ++i) assert(pf::min_m(static_cast<Family>(i)) == expected[i]);
}

static void test_q8_multi_family() {
    assert(pf::q8_multi_family(32768, 1280) == Family::wq_b);
    assert(pf::q8_multi_family(5120, 8192) == Family::wo_b);
    assert(pf::q8_multi_family(5120, 2304) == Family::sh_down);
    assert(pf::q8_multi_family(1280, 5120) == Family::wq_a);
    const int bad[][2] = {
        {0, 0}, {-1, 1280}, {1280, -1}, {32768, 5120}, {1280, 1280}, {5120, 5120},
        {5120, 1024}, {8192, 5120}, {2304, 5120}, {5120, 1280}, {5120, 2305}, {1280, 5121},
    };
    for (const auto& s : bad) assert(pf::q8_multi_family(s[0], s[1]) == Family::none);
}

static const void* addr(uintptr_t v) { return reinterpret_cast<const void*>(v); }

static void test_ranges_ok() {
    // All pointers below are opaque integer addresses: ranges_ok never dereferences them.
    constexpr uintptr_t b0 = 0x100000000ULL, b1 = b0 + 0x10000000ULL,
                        b2 = b1 + 0x10000000ULL, b3 = b2 + 0x10000000ULL;
    alignas(64) unsigned char storage[512];
    const Range real[2] = {{storage, 64}, {storage + 64, 64}};
    assert(pf::ranges_ok(real));

    const Range ok3[] = {{addr(b0), 512}, {addr(b1), 512}, {addr(b2), 1024}};
    assert(pf::ranges_ok(ok3));
    const Range adjacent[] = {{addr(b0), 1024}, {addr(b1), 512}};  // [b0, b0+1024) touches b1
    assert(pf::ranges_ok(adjacent));
    const Range single[] = {{addr(b0), 64}};
    assert(pf::ranges_ok(single));

    // Null, zero-size, and non-64B-aligned rejections at every position.
    for (size_t pos = 0; pos < 3; ++pos) {
        Range r[3] = {{addr(b0), 512}, {addr(b1), 512}, {addr(b2), 512}};
        r[pos].p = nullptr;
        assert(!pf::ranges_ok(r));
        r[pos].p = addr(pos == 0 ? b0 : pos == 1 ? b1 : b2);
        r[pos].bytes = 0;
        assert(!pf::ranges_ok(r));
        for (uintptr_t off : {1u, 4u, 32u, 63u}) {
            r[pos].bytes = 512;
            r[pos].p = addr((pos == 0 ? b0 : pos == 1 ? b1 : b2) + off);
            assert(!pf::ranges_ok(r));
        }
    }

    // Address-space end overflow: aligned base UINTPTR_MAX - 63 + 64 bytes wraps past UINTPTR_MAX.
    const uintptr_t top_al = UINTPTR_MAX - 63u;
    const Range ov1[] = {{addr(top_al), 64}};
    assert(!pf::ranges_ok(ov1));
    const Range ov2[] = {{addr(b0), 512}, {addr(top_al), UINTPTR_MAX - top_al + 1u}};
    assert(!pf::ranges_ok(ov2));

    // All-pair overlaps across the 4 ranges in every ordered (i, j) position.
    const uintptr_t bases[4] = {b0, b1, b2, b3};
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            if (i == j) continue;
            // Identical span at every ordered pair (i, j).
            Range r[4] = {{addr(b0), 256}, {addr(b1), 256}, {addr(b2), 256}, {addr(b3), 256}};
            r[j] = r[i];
            assert(!pf::ranges_ok(r));
            // Partial overlap from either side at every ordered pair (i, j).
            r[j] = {addr(bases[i] + 64), 256};
            assert(!pf::ranges_ok(r));
            r[j] = {addr(bases[i] - 64), 256};
            assert(!pf::ranges_ok(r));
        }
    }
    // Direct overlap shapes with 64B-aligned starts.
    const Range right_partial[] = {{addr(b0), 128}, {addr(b0 + 64), 128}};
    const Range left_partial[] = {{addr(b0 + 64), 128}, {addr(b0), 128}};
    const Range contained2[] = {{addr(b0), 256}, {addr(b0 + 64), 64}};
    const Range containing2[] = {{addr(b0 + 64), 64}, {addr(b0), 256}};
    assert(!pf::ranges_ok(right_partial));
    assert(!pf::ranges_ok(left_partial));
    assert(!pf::ranges_ok(contained2));
    assert(!pf::ranges_ok(containing2));

    // Public helpers wire their overlap checks (gate == up, wq == wkv, partial overlaps).
    assert(pf::shexp_ok(true, pf::q8_rb(pf::kEmbd), addr(b0), addr(b1), addr(b2), addr(b3),
                        10.0f, 64, pf::kFf, pf::kEmbd));
    assert(!pf::shexp_ok(true, pf::q8_rb(pf::kEmbd), addr(b0), addr(b0), addr(b2), addr(b3),
                         10.0f, 64, pf::kFf, pf::kEmbd));
    assert(!pf::shexp_ok(true, pf::q8_rb(pf::kEmbd), addr(b0), addr(b0 + 64), addr(b2), addr(b3),
                         10.0f, 64, pf::kFf, pf::kEmbd));

    constexpr uintptr_t kv_out = 0x200000000ULL;
    assert(pf::q8_qkv_ok(true, addr(b0), addr(b1), addr(b2), addr(b3), addr(kv_out), 64));
    assert(!pf::q8_qkv_ok(true, addr(b0), addr(b0), addr(b2), addr(b3), addr(kv_out), 64));  // wq == wkv
    assert(!pf::q8_qkv_ok(true, addr(b0), addr(b0 + 64), addr(b2), addr(b3), addr(kv_out), 64));

    // Multirow wrapper overlaps between w, x, y.
    assert(pf::q8_multi_ok(true, addr(b0), addr(b1), addr(b2), 32, 32768, 1280));
    assert(!pf::q8_multi_ok(true, addr(b0), addr(b0), addr(b2), 32, 32768, 1280));
    assert(!pf::q8_multi_ok(true, addr(b0), addr(b1), addr(b0 + 64), 32, 32768, 1280));
}

static void test_swizzle_bijection() {
    const uint32_t block_cases[] = {1, 2, 3, 4, 7, 8, 15, 16, 31, 32, 64, 160, 257};
    const uint32_t band_cases[] = {1, 2, 3, 4, 7, 8, 16, 64, 1000};
    const uint32_t mtile_cases[] = {1, 2, 3, 4, 7, 9, 16, 32, 64};
    size_t configs = 0, points = 0;
    for (uint32_t blocks : block_cases) {
        for (uint32_t raw_band : band_cases) {
            const uint32_t band = std::min(raw_band, blocks);  // caller clamps BAND to blocks
            for (uint32_t mtiles : mtile_cases) {
                pf::Swizzle sw{mtiles, band, blocks};
                const uint32_t total = blocks * mtiles;
                std::vector<uint8_t> seen(total, 0);
                for (uint32_t g = 0; g < total; ++g) {
                    int block = -1, tile = -1;
                    sw.at(g, block, tile);
                    assert(block >= 0 && uint32_t(block) < blocks);
                    assert(tile >= 0 && uint32_t(tile) < mtiles);
                    const uint32_t idx = uint32_t(block) * mtiles + uint32_t(tile);
                    assert(!seen[idx]);
                    seen[idx] = 1;
                    ++points;
                }
                for (uint8_t v : seen) assert(v == 1);
                ++configs;
            }
        }
    }
    std::printf("SWIZZLE_BIJECTION_OK configs=%zu points=%zu\n", configs, points);
}

static void test_default_selection() {
    assert(pf::env_enabled());
    const int expected[10] = {17, 17, 17, 32, 17, 64, 32, 32, 64, 0};
    for (int i = 0; i < 10; ++i) {
        const Family f = static_cast<Family>(i);
        const int m = expected[i];
        if (m == 0) {
            assert(!pf::selected(f, 512));
            continue;
        }
        assert(!pf::selected(f, m - 1));  // automatic mode honors per-family min_m
        assert(pf::selected(f, m));
        assert(pf::selected(f, 512));
        for (int bad_m : {0, 8, 513, 1024}) assert(!pf::selected(f, bad_m));
        {
            pf::ModeScope s(pf::Mode::on);
            for (int bad_m : {0, 8, 513, 1024}) assert(!pf::selected(f, bad_m));
        }
    }
    // Eligible M=17: wq_b, wo_b, sh_down, wo_a run; M=32 opens wq_a/dual_qkv/q5k_shexp; M=64 opens the rest.
    assert(pf::selected(Family::wq_b, 17) && !pf::selected(Family::wq_a, 17) && !pf::selected(Family::shexp, 17));
    assert(pf::selected(Family::wq_a, 32) && pf::selected(Family::dual_qkv, 32) && pf::selected(Family::q5k_shexp, 32));
    assert(pf::selected(Family::shexp, 64) && pf::selected(Family::q5k_sh_down, 64));

    // ModeScope::off forces off at eligible M, restores on destruction; ModeScope::on overrides min_m/env (nests).
    {
        pf::ModeScope off(pf::Mode::off);
        assert(!pf::selected(Family::wq_b, 512));
        assert(!pf::selected(Family::shexp, 128));
        assert(pf::env_enabled());
        {
            pf::ModeScope on(pf::Mode::on);
            assert(pf::selected(Family::wq_a, 17));
            assert(pf::selected(Family::shexp, 17));
        }
        assert(!pf::selected(Family::wq_b, 512));
    }
    assert(!pf::selected(Family::wq_a, 17));
    assert(pf::selected(Family::wq_b, 17));
}

static void test_env0_selection() {
    assert(!pf::env_enabled());
    for (Family f : kAll) {
        for (int m : {8, 9, 17, 32, 64, 128, 512}) assert(!pf::selected(f, m));
        pf::ModeScope off(pf::Mode::off);
        assert(!pf::selected(f, 512));
    }
}

static void test_disabled_build() {
    assert(!pf::env_enabled());
    for (Family f : kAll) {
        for (int m : {0, 1, 8, 9, 17, 32, 64, 128, 512, 513}) {
            assert(!pf::selected(f, m));
            {
                pf::ModeScope on(pf::Mode::on);
                assert(!pf::env_enabled());
                assert(!pf::selected(f, m));
            }
            {
                pf::ModeScope off(pf::Mode::off);
                assert(!pf::selected(f, m));
            }
            assert(!pf::selected(f, m));
        }
    }
}

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "default";
    test_min_m();
    test_q8_multi_family();
    test_ranges_ok();
    if (mode == "default") {
        test_swizzle_bijection();
        test_default_selection();
        std::printf("DSV41_W30A_PF_FAST_CPP_DEFAULT_OK\n");
    } else if (mode == "env0") {
        test_env0_selection();
        std::printf("DSV41_W30A_PF_FAST_CPP_ENV0_OK\n");
    } else if (mode == "disabled") {
        test_disabled_build();
        std::printf("DSV41_W30A_PF_FAST_CPP_DISABLED_OK\n");
    } else {
        return 2;
    }
    return 0;
}
"""


def q8_only_guard_map(text: str) -> list[bool]:
    """True for each line when B70_DSV41_PF_SLICE_Q8_ONLY being defined excludes that line."""
    macro = "B70_DSV41_PF_SLICE_Q8_ONLY"
    out: list[bool] = []
    # Stack frames: [excluded_in_then_branch, in_else] or None for macro-neutral conditionals.
    stack: list[list[bool] | None] = []

    def frame_excludes(fr: list[bool] | None) -> bool:
        return fr is not None and (fr[0] != fr[1])

    for line in text.splitlines():
        s = line.strip()
        out.append(any(frame_excludes(fr) for fr in stack))
        if re.match(r"#\s*ifndef\s+" + macro + r"\b", s):
            stack.append([True, False])
        elif re.match(r"#\s*ifdef\s+" + macro + r"\b", s):
            stack.append([False, False])
        elif re.match(r"#\s*if\s*!\s*defined\s*\(\s*" + macro + r"\s*\)", s):
            stack.append([True, False])
        elif re.match(r"#\s*if\s*defined\s*\(\s*" + macro + r"\s*\)", s):
            stack.append([False, False])
        elif re.match(r"#\s*(if|ifdef|ifndef)\b", s):
            stack.append(None)
        elif re.match(r"#\s*else\b", s) and stack:
            if stack[-1] is not None:
                stack[-1][1] = not stack[-1][1]
        elif re.match(r"#\s*endif\b", s) and stack:
            stack.pop()
    return out


class DeepSeek41W30ALlPfFastCpuTests(unittest.TestCase):
    def run_compiled(self, extra_defs: list[str], runs: list[tuple[str, dict[str, str]]]) -> None:
        header_text = PF_HEADER.read_text()
        swizzle = extract_braced(header_text, "struct Swizzle") + ";"
        harness = HARNESS.replace("__SWIZZLE_STRUCT__", swizzle)
        with tempfile.TemporaryDirectory(prefix="dsv41-w30a-pffast-") as tmp:
            t = Path(tmp)
            src = t / "test.cpp"
            exe = t / "test"
            src.write_text(harness)
            cmd = [
                "g++", "-std=c++20", "-O2", "-fsanitize=address,undefined", "-Werror",
                "-DB70_SHARED_HOST_ONLY", *extra_defs, *INCLUDES, str(src), "-o", str(exe),
            ]
            comp = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, timeout=120)
            self.assertEqual(comp.returncode, 0, f"compile failed: {' '.join(cmd)}\n{comp.stderr}")
            for arg, env_override in runs:
                env = os.environ.copy()
                env.pop("B70_DSV41_LL_PF_FAST", None)
                env.update(env_override)
                env["UBSAN_OPTIONS"] = "halt_on_error=1:print_stacktrace=1"
                res = subprocess.run([str(exe), arg], cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
                if res.returncode != 0:
                    self.fail(f"mode={arg} defs={extra_defs} rc={res.returncode}\nstdout:\n{res.stdout}\nstderr:\n{res.stderr}")

    def test_host_cpp_contracts_default_and_env0(self):
        self.run_compiled([], [
            ("default", {}),
            ("default", {"B70_DSV41_LL_PF_FAST": "00"}),  # only exact "0" disables
            ("env0", {"B70_DSV41_LL_PF_FAST": "0"}),
        ])

    def test_no_fma_and_lpg_builds_always_disabled(self):
        for define in ("-DB70_NO_FMA", "-DINK_NO_FMA", "-DB70_XE_LPG"):
            with self.subTest(define=define):
                # Even B70_DSV41_LL_PF_FAST=1 and ModeScope(Mode::on) must stay false.
                self.run_compiled([define], [("disabled", {}), ("disabled", {"B70_DSV41_LL_PF_FAST": "1"})])

    def test_source_contract_q5k_hooks_guarded(self):
        text = SLICE_HEADER.read_text()
        excluded = q8_only_guard_map(text)
        lines = text.splitlines()
        self.assertTrue(any(excluded), "expected #ifndef B70_DSV41_PF_SLICE_Q8_ONLY regions")
        for fn in ("try_q5k_dual_shexp", "try_q5k_multirow"):
            hits = [i for i, ln in enumerate(lines) if f"dsv41_ll_pf_fast::{fn}(" in ln]
            self.assertEqual(len(hits), 1, f"expected exactly one {fn} call site, got {hits}")
            i = hits[0]
            start = i
            while start > 0 and not re.search(r"\bif\s*\(", lines[start]):
                start -= 1
            window = lines[start:i + 1]
            joined = " ".join(window)
            self.assertIn("GGML_Q5_K", joined, f"{fn} hook must be a GGML_Q5_K path")
            self.assertIn("pf_fast_q5k()", joined, f"{fn} hook must check pf_fast_q5k()")
            for k in range(start, i + 1):
                self.assertTrue(excluded[k], f"line {k + 1} ({lines[k].strip()}) is not inside #ifndef B70_DSV41_PF_SLICE_Q8_ONLY")

    def test_source_contract_graph_predicate_and_banner(self):
        text = GRAPH_HEADER.read_text()
        body = extract_braced(text, "bool ll_pf_fast_effective() const noexcept")
        compact = re.sub(r"\s+", "", body)
        pos_guard = "#if!defined(B70_SHARED_HOST_ONLY)&&!defined(B70_XE_LPG)&&!defined(B70_NO_FMA)&&!defined(INK_NO_FMA)"
        neg_guard = "#ifdefined(B70_SHARED_HOST_ONLY)||defined(B70_XE_LPG)||defined(B70_NO_FMA)||defined(INK_NO_FMA)"
        if pos_guard in compact:
            guard_ok = True
        elif neg_guard in compact:
            guard_ok = "returnfalse;" in compact.split(neg_guard, 1)[1].split("#else", 1)[0] and "#else" in compact
        else:
            guard_ok = False
        self.assertTrue(guard_ok, "ll_pf_fast_effective() must be guarded against B70_SHARED_HOST_ONLY/B70_XE_LPG/B70_NO_FMA/INK_NO_FMA")

        c_active = re.sub(r"\s+", "", body)
        for needle in ("max_chunk<17", "balanced_mode_", "row_invariant", "dense_xmx_packed_",
                       "lossless_pf_slice_", "lossless_q8_dual_qkv_", "lossless_dual_qkv_"):
            self.assertIn(needle, c_active, f"ll_pf_fast_effective() missing {needle}")
        self.assertRegex(c_active, r"lossless_dual_qkv_&&lossless_q8_dual_qkv_|lossless_q8_dual_qkv_&&lossless_dual_qkv_")

        self.assertIn("ll_pf_fast=%d", text, "startup banner must contain ll_pf_fast=%d")
        self.assertIn("int(ll_pf_fast_effective())", text, "banner must pass ll_pf_fast_effective()")


if __name__ == "__main__":
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(DeepSeek41W30ALlPfFastCpuTests)
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    if result.wasSuccessful():
        print("W30A_LL_PF_FAST_CPU_TEST PASS")
        sys.exit(0)
    sys.exit(1)
