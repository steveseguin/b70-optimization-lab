#!/usr/bin/env python3
"""Wave-23D Track B (#191): CPU + ASan/UBSan + optional Card-4 SYCL gate for Inkling's 1,040-row SWA snapshot tail."""
from __future__ import annotations

import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags

TESTS_DIR = Path(__file__).resolve().parent
ARCANE = TESTS_DIR.parent
REPO = ARCANE.parent
GRAPH = ARCANE / "src/models/inkling2_graph.hpp"
TU = ARCANE / "src/models/inkling2_tu.cpp"
SETVARS = Path("/opt/intel/oneapi/setvars.sh")
NEO = Path("/mnt/fast-ai/neo-26.44/root/usr")
CARD4_BDF = "0000:a3:00.0"
FAULTS = re.compile(
    r"Fault response|CAT error|engine reset|exec queue reset|GPU HANG|"
    r"(?:dev)?coredump(?! has been deleted)|job timed out|timed out job|job timeout",
    re.I,
)

GPU = "--gpu" in sys.argv
while "--gpu" in sys.argv:
    sys.argv.remove("--gpu")

ONEAPI = ["bash", "-c", 'source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; exec "$@"', "w23d"]
RUNTIME = [
    "bash", "-c",
    'source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1; '
    'if [ -n "${W23D_NEO_LIB:-}" ]; then export LD_LIBRARY_PATH="$W23D_NEO_LIB:$LD_LIBRARY_PATH"; fi; '
    'exec "$@"',
    "w23d",
]
HOST_ASAN = ["g++", "-std=c++20", "-O1", "-g", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=address,undefined", "-fno-sanitize-recover=all", "-no-pie"]
SYCL_FLAGS = ["-fsycl", "-O2", "-std=c++20", "-Wall", "-Wextra", "-fp-model=precise", "-ffp-contract=off",
              "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt", "-Wno-overriding-option"]
INCLUDES = [f"-I{ARCANE / 'include'}", f"-I{ARCANE / 'include/runtime'}", f"-I{ARCANE / 'include/loaders'}"] + [
    f"-I{ARCANE / 'include/kernels' / s}" for s in ("dpas", "moe", "attention", "ssm", "norm_hc", "quant", "sampling")
]


def run(args, cwd, env=None, timeout=600):
    r = subprocess.run([str(a) for a in args], cwd=cwd, env=env, text=True,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout)
    print(r.stdout, end="", flush=True)
    if r.returncode:
        raise AssertionError(f"{args[0]} exited {r.returncode}")
    return r.stdout


def brace_block(text: str, start: str) -> str:
    i = text.index(start)
    depth = 0
    for k in range(text.index("{", i), len(text)):
        if text[k] == "{":
            depth += 1
        elif text[k] == "}":
            depth -= 1
            if depth == 0:
                return text[i:k + 1]
    raise AssertionError(f"unbalanced block {start!r}")


def kernel_journal(*args):
    r = subprocess.run(["journalctl", "-k", "-b", "--no-pager", "-o", "cat", *args],
                       text=True, capture_output=True, timeout=60)
    if r.returncode or r.stderr.strip():
        raise AssertionError(f"could not read kernel journal: {r.stderr.strip() or r.returncode}")
    return r.stdout


def kernel_journal_cursor():
    cursors = re.findall(r"^-- cursor: (\S+)$", kernel_journal("-n", "1", "--show-cursor"), re.M)
    if len(cursors) != 1:
        raise AssertionError("expected one kernel journal cursor")
    return cursors[0]


def zebin_sections(raw: bytes):
    out, pos = [], 0
    while (i := raw.find(b"\x7fELF\x02\x01\x01", pos)) >= 0:
        pos = i + 4
        if i + 64 > len(raw) or int.from_bytes(raw[i + 18:i + 20], "little") != 205:
            continue
        shoff = int.from_bytes(raw[i + 40:i + 48], "little")
        shentsize = int.from_bytes(raw[i + 58:i + 60], "little")
        shnum = int.from_bytes(raw[i + 60:i + 62], "little")
        shstrndx = int.from_bytes(raw[i + 62:i + 64], "little")
        if shentsize != 64 or not shnum or shstrndx >= shnum or i + shoff + shnum * 64 > len(raw):
            continue
        sh = lambda k, a, b: int.from_bytes(raw[i + shoff + k * 64 + a:i + shoff + k * 64 + b], "little")
        stro, strs = sh(shstrndx, 24, 32), sh(shstrndx, 32, 40)
        names = raw[i + stro:i + stro + strs]
        for k in range(shnum):
            nm = sh(k, 0, 4)
            if names[nm:names.find(b"\0", nm)] == b".ze_info":
                out.append(raw[i + sh(k, 24, 32):i + sh(k, 24, 32) + sh(k, 32, 40)].decode("utf-8", "replace"))
    return out


def zeinfo_audit(cache: Path, patterns: tuple[str, ...]):
    seen = {}
    for path in sorted(cache.rglob("*.bin")):
        for text in zebin_sections(path.read_bytes()):
            for block in re.split(r"^  - name:\s*", text, flags=re.M)[1:]:
                block = block.split("\0", 1)[0]
                if "execution_env:" not in block:
                    continue
                name = block.split("\n", 1)[0].strip()
                if not any(p in name for p in patterns):
                    continue
                kv = dict(re.findall(r"^\s+(\w+):\s*(\S+)\s*$", block, re.M))
                grf, simd = kv.get("grf_count"), kv.get("simd_size")
                spills = {k: v for k, v in kv.items()
                          if re.search(r"spill|private|scratch", k) and v.isdigit() and int(v)}
                ptmb = "per_thread_memory_buffers" in block
                ok = grf == "128" and simd == "16" and not spills and not ptmb
                seen[name] = (name, ok, f"grf={grf} simd={simd} spill/private/scratch={spills or 0} ptmb={int(ptmb)}")
    return sorted(seen.values())


class Inkling191SwaTailTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="w23d_191_")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_191_source_contracts_and_tu_coupling(self):
        src = GRAPH.read_text(encoding="utf-8")
        self.assertIn("static_assert(rel_width == swa_relpe::SG);", src)
        self.assertIn("static constexpr int swa_snapshot_tail = window + 16;", src)
        hdr_fn = brace_block(src, "ink_state::Header state_header() const {")
        self.assertIn('env_int("B70_INK_SWA_SNAPSHOT_TAIL", 1)', hdr_fn)
        self.assertIn("const bool full = (il % 6 == 5);", hdr_fn)
        self.assertIn("if (!full && compact_swa) keep = std::min(keep, R::swa_snapshot_tail);", hdr_fn)
        out = run([sys.executable, "-B", REPO / "tools/analyze_arcane_tu_coupling.py", "--check"], REPO)
        self.assertRegex(out, r"Boundary violations \(0\)")

        if not SETVARS.is_file():
            print("SKIPPED icpx -fsyntax-only (no /opt/intel/oneapi/setvars.sh)", flush=True)
            return
        env = dict(os.environ, TMPDIR=str(self.root))
        run([*ONEAPI, "icpx", *SYCL_FLAGS, "-fsycl-targets=intel_gpu_bmg_g31", *INCLUDES,
             "-fsyntax-only", ARCANE / "src/models/inkling2_tu.cpp"], ARCANE, env=env, timeout=900)
        print("SYNTAX_OK src/models/inkling2_tu.cpp (intel_gpu_bmg_g31)", flush=True)

    def test_191_host_address_value_fold_and_inkn0002_asan(self):
        graph = GRAPH.read_text(encoding="utf-8")
        state_hdr = brace_block(graph, "ink_state::Header state_header() const {")
        state_geom = brace_block(graph, "ink_state::Geometry state_geometry() const {")
        cpp = self.root / "w23d_191_host.cpp"
        cpp.write_text(
            r"""
#include "inkling2_cache.hpp"
#include "platform.hpp"
#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace b70;
namespace ink_df2 { inline constexpr int WIN = 2048, FCAT = 7680; }

struct Inkling2Rank {
    static constexpr int applications = 48, window = 1024, state_piece = 4096;
    static constexpr int swa_snapshot_tail = window + 16;
    static constexpr int query_heads = 24, kv_heads = 8, head_width = 128;
    static constexpr int kv_width = kv_heads * head_width;
    static constexpr size_t conv_stride = 3 * (2 * kv_width + 2 * 2304);
    struct { int stride = 2048, mask = 2047; } history[48];
    void* tap_ring = nullptr;
};

struct Graph {
    uint64_t model_id = 0x191ULL, arith_id = 0x204ULL;
    int vocab = 65536, capacity = 32768, position = 0;
    Inkling2Rank rk;
    std::array<Inkling2Rank*, 1> ranks{&rk};
    std::vector<ink_state::PictureSlot> fed_pictures;
    int state_tap_rows() const { return rk.tap_ring ? std::min(position, ink_df2::WIN - 1) : 0; }
""" + state_geom + "\n" + state_hdr + r"""
};

static uint16_t fp32_to_fp16(float x) {
    // IEEE-754 round-to-nearest-even finite test converter.
    const uint32_t u = std::bit_cast<uint32_t>(x);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = int((u >> 23) & 0xffu) - 127 + 15;
    uint32_t mant = u & 0x7fffffu;
    if (exp <= 0) return uint16_t(sign);
    if (exp >= 31) return uint16_t(sign | 0x7c00u);
    uint32_t r = sign | (uint32_t(exp) << 10) | (mant >> 13);
    if ((mant & 0x1fffu) > 0x1000u || ((mant & 0x1fffu) == 0x1000u && (r & 1u))) ++r;
    return uint16_t(r);
}

static float fp16_to_fp32(uint16_t h) {
    const uint32_t s = uint32_t(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    if (e == 0) {
        if (m == 0) return std::bit_cast<float>(s);
        return std::ldexp(float(m), -24) * (s ? -1.0f : 1.0f);
    }
    if (e == 31) return std::bit_cast<float>(s | 0x7f800000u | (m << 13));
    return std::bit_cast<float>(s | ((e + 112u) << 23) | (m << 13));
}

int main(int argc, char** argv) {
    assert(argc == 2);
    const std::string out_file = std::string(argv[1]) + "/compact.ink";

    // 1. Exhaustive index span check across positions 1..65,536 and WinDecK / WinTileK step widths.
    int max_prior = 0;
    const int widths[] = {1, 2, 4, 8, 9, 13, 16, 128, 256};
    for (int n = 1; n <= 65536; ++n) {
        for (int m : widths) {
            for (int qb = 0; qb < m; qb += (m <= 8 ? 1 : 4)) {
                const int pf = n + qb;
                const int lof = std::max(0, pf - 1024 + 1);
                const int jb0 = (m <= 8) ? lof : (lof & ~15);
                if (jb0 < n) max_prior = std::max(max_prior, n - jb0);
            }
        }
    }
    assert(max_prior == 1038 && max_prior <= Inkling2Rank::swa_snapshot_tail);

    // 2. IEEE-754 value-fold model (WinTileK jb0 align + FP16 qNaN/Inf poison in omitted ring slots).
    constexpr int RING = 2048, KM = RING - 1, WIN = 1024;
    std::mt19937 rng(191042u);
    std::vector<uint16_t> full_ring(RING), test_ring(RING);
    const auto run_fold = [&](int n, int m, int tail, uint16_t poison, bool& got_nan) -> std::vector<uint32_t> {
        for (int i = 0; i < RING; ++i) full_ring[size_t(i)] = fp32_to_fp16(0.25f * float((i % 17) - 8));
        std::fill(test_ring.begin(), test_ring.end(), poison);
        for (int p = std::max(0, n - tail); p < n; ++p) test_ring[size_t(p & KM)] = full_ring[size_t(p & KM)];
        for (int p = n; p < n + m; ++p) {
            const uint16_t v = fp32_to_fp16(0.125f * float(int((rng() >> 8) % 19u) - 9));
            full_ring[size_t(p & KM)] = v;
            test_ring[size_t(p & KM)] = v;
        }
        auto eval = [&](const std::vector<uint16_t>& ring) {
            std::vector<uint32_t> bits(size_t(m), 0u);
            for (int qb = 0; qb < m; qb += 4) {
                const int tn = std::min(4, m - qb);
                const int pf = n + qb, pl = pf + tn - 1;
                const int jb0 = std::max(0, pf - WIN + 1) & ~15;
                for (int t = 0; t < tn; ++t) {
                    const int p = pf + t, lo = std::max(0, p - WIN + 1);
                    float acc = 0.0f;
                    for (int j = jb0; j <= pl; ++j) {
                        const float w = (j >= lo && j <= p) ? (1.0f / float(p - lo + 1)) : 0.0f;
                        acc += w * fp16_to_fp32(ring[size_t(j & KM)]);
                    }
                    if (!std::isfinite(acc)) got_nan = true;
                    bits[size_t(qb + t)] = std::bit_cast<uint32_t>(acc);
                }
            }
            return bits;
        };
        const auto a = eval(full_ring);
        const auto b = eval(test_ring);
        if (tail == 1040) assert(a == b);
        return b;
    };

    const uint16_t poisons[] = {uint16_t{0x7e00u}, uint16_t{0x7c00u}, uint16_t{0xfc00u}, uint16_t{0x3c00u}};
    int value_cases = 0;
    for (int base : {1023, 2047, 32768}) {
        for (int align = 0; align < 18; ++align) {
            const int n = base + align;
            for (int m : {1, 8, 9, 13, 16, 128, 256}) {
                for (uint16_t p : poisons) {
                    bool got_nan = false;
                    run_fold(n, m, 1040, p, got_nan);
                    assert(!got_nan);
                    ++value_cases;
                }
            }
        }
    }
    bool neg_nan = false;
    run_fold(2062, 13, 1024, uint16_t{0x7e00u}, neg_nan);
    assert(neg_nan);

    // 3. state_header() env behavior + exact byte savings + 24K < 1024 MiB cap + INKN0002 round-trip.
    Graph g;
    for (int il = 0; il < 48; ++il) {
        if (il % 6 == 5) g.rk.history[size_t(il)] = {32768, std::numeric_limits<int>::max()};
        else g.rk.history[size_t(il)] = {2048, 2047};
    }
    g.rk.tap_ring = &g;
    for (int n : {2047, 2048, 2049, 24576, 32768}) {
        g.position = n;
        ::unsetenv("B70_INK_SWA_SNAPSHOT_TAIL");
        const auto h_def = g.state_header();
        ::setenv("B70_INK_SWA_SNAPSHOT_TAIL", "1", 1);
        const auto h_on = g.state_header();
        ::setenv("B70_INK_SWA_SNAPSHOT_TAIL", "0", 1);
        const auto h_off = g.state_header();
        assert(std::memcmp(&h_def, &h_on, sizeof(h_def)) == 0);
        for (int il = 0; il < 48; ++il) {
            if (il % 6 == 5) {
                assert(h_on.count[size_t(il)] == uint64_t(n) && h_off.count[size_t(il)] == uint64_t(n));
            } else {
                assert(h_on.count[size_t(il)] == uint64_t(std::min(n, 1040)));
                assert(h_off.count[size_t(il)] == uint64_t(std::min(n, 2048)));
            }
        }
        auto hb_on = h_on; hb_on.next = 0;
        auto hb_off = h_off; hb_off.next = 0;
        assert(ink_state::header_error(hb_on, g.state_geometry(), 32768u, false).empty());
        assert(ink_state::header_error(hb_off, g.state_geometry(), 32768u, false).empty());
        const uint64_t b_on = ink_state::state_bytes(hb_on);
        const uint64_t b_off = ink_state::state_bytes(hb_off);
        const uint64_t expect_delta = 40ULL * uint64_t(std::min(n, 2048) - std::min(n, 1040)) * 1024ULL * 4ULL;
        assert(b_off - b_on == expect_delta);
        if (n >= 2048) assert(expect_delta == 165150720ULL);
        if (n == 24576) {
            assert(b_on < (1ULL << 30));
            assert(b_off > (1ULL << 30));
        }
    }
    ::unsetenv("B70_INK_SWA_SNAPSHOT_TAIL");

    // Save + reload synthetic compact INKN0002 state at n=2062 (1,040 SWA rows).
    ink_state::State st;
    g.position = 2062;
    st.h = g.state_header();
    st.h.next = 42;
    st.tokens.assign(2062, 5);
    st.logits.resize(size_t(g.vocab));
    st.logits.data()[42] = 9.0f;
    st.conv.resize(48 * Inkling2Rank::conv_stride);
    st.kv.resize(st.kv_halfs());
    std::fill_n(st.kv.data(), st.kv.count, uint16_t{0x3c00u});
    st.taps.resize(size_t(st.h.tap_count) * st.h.fcat);
    const uint64_t written = ink_state::save_file(st, out_file);
    assert(written == st.bytes());
    const ink_state::State loaded = ink_state::load_file(out_file, g.state_geometry(), 32768u);
    assert(loaded.h.n == 2062 && loaded.h.next == 42 && loaded.kv.count == st.kv.count);

    std::printf("HOST_191_PASS max_prior=%d value_cases=%d neg_nan=%d delta=165150720 saved=%llu\n",
                max_prior, value_cases, int(neg_nan), (unsigned long long)written);
    return 0;
}
""",
            encoding="utf-8",
        )
        exe = self.root / "w23d_191_host"
        run([*HOST_ASAN, "-DB70_SHARED_HOST_ONLY=1", f"-I{ARCANE / 'src/models'}", *include_flags(), cpp, "-o", exe],
            self.root)
        out = run([exe, self.root], self.root)
        self.assertIn("HOST_191_PASS max_prior=1038", out)

    @unittest.skipUnless(GPU, "SKIPPED Card 4 SYCL gate (use --gpu)")
    def test_gpu_card4(self):
        cursor = kernel_journal_cursor()
        cache = self.root / "sycl_cache"
        env = dict(os.environ, TMPDIR=str(self.root), ZE_AFFINITY_MASK="4", ZE_ENABLE_PCI_ID_DEVICE_ORDER="1",
                   ONEAPI_DEVICE_SELECTOR="level_zero:0", SYCL_CACHE_PERSISTENT="1", SYCL_CACHE_DIR=str(cache),
                   SYCL_CACHE_MIN_DEVICE_IMAGE_SIZE="0", ZES_ENABLE_SYSMAN="1")
        if (NEO / "lib/x86_64-linux-gnu/libze_intel_gpu.so.1").is_file():
            env["W23D_NEO_LIB"] = f"{NEO}/lib/x86_64-linux-gnu:{NEO}/local/lib"
            env["ZE_ENABLE_ALT_DRIVERS"] = f"{NEO}/lib/x86_64-linux-gnu/libze_intel_gpu.so.1"
        exe = self.root / "w23d_191_gpu"
        run([*ONEAPI, "icpx", *SYCL_FLAGS, "-Werror", "-fsycl-targets=spir64", "-fsycl-device-code-split=per_kernel",
             *INCLUDES, TESTS_DIR / "test_inkling2_w23d_swa_tail_191.cpp", "-o", exe], self.root, env=env, timeout=900)
        out = run([*RUNTIME, "timeout", "900", exe], self.root, env=env, timeout=960)
        dev = re.search(r"^DEVICE name=.* bdf=(\S*) ZE_AFFINITY_MASK=(\S*)$", out, re.M)
        self.assertIsNotNone(dev)
        self.assertEqual(dev.group(1), CARD4_BDF)
        self.assertEqual(dev.group(2), "4")
        self.assertIn("GPU_SWA_TAIL191 PASS tail=1040 cases=160 memcmp=0 neg_tail1024_nan=1", out)
        audit = zeinfo_audit(cache, ("WinDecK", "WinTileK"))
        self.assertGreater(len(audit), 0)
        bad = [a for a in audit if not a[1]]
        print(f"ZEINFO_AUDIT kernels={len(audit)} bad={len(bad)} (grf=128 simd=16 spill=0 private=0 scratch=0 ptmb=0)",
              flush=True)
        self.assertEqual(bad, [])
        faults = [line for line in kernel_journal("--after-cursor", cursor).splitlines() if FAULTS.search(line)]
        print(f"TOTAL_NEW_GPU_FAULTS={len(faults)}", flush=True)
        self.assertEqual(faults, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
