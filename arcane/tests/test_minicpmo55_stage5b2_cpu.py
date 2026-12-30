#!/usr/bin/env python3
"""Wave-75M5B2 Stage 5 Track B: host-only CPU hygiene/unit tests for MiniCPM-o 5.5 Token2Mel.

Zero GPU, zero SYCL runtime, pure Python stdlib + host g++ (-DB70_MINICPMO_CPU_ONLY).
Covers arcane/src/models/minicpmo_token2mel.hpp:
  - Post-Wave-75M5B2 static kernel-hygiene contract (no getenv/env_* calls, dead scores_ removed,
    grf_size<128> and sub_group_size<SG> present, no grf_size<256>, no subgroup shuffle/broadcast ops,
    LayerNorm epsilons and leaky_relu slope intact, Token2Mel public API intact).
  - cosine_t_span, infer_prompt_cache_steps, validate_prompt_cache_att_planes,
    noise_canvas_frames, and noise_window behavior, boundaries and exceptions.
  - Oracle t2w_codes.i32 / t2w_mel_*.f32 byte sizes and BCT layout relationships when fixtures exist.

Does not depend on /tmp/test_w75m5b2_token2mel_gpu.cpp and never touches GPUs or writes build files into the repo.

Run all tests (after Track A static hygiene edits land):
  python3 -B arcane/tests/test_minicpmo55_stage5b2_cpu.py
Run non-static tests only (while Track A edits are still landing):
  python3 -B arcane/tests/test_minicpmo55_stage5b2_cpu.py \
      Stage5B2CPUTests.test_t2m_cpu_math_helpers \
      Stage5B2CPUTests.test_oracle_token2mel_fixture_byte_sizes \
      Stage5B2CPUTests.test_repo_cleanliness_no_leftover_artifacts
"""
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
REPO = ARCANE.parent
TOKEN2MEL_HPP = ARCANE / "src/models/minicpmo_token2mel.hpp"
CXX = os.environ.get("CXX_HOST", "g++")
FIX_DIR = Path("/mnt/fast-ai/ext/mco55-oracle-0f7114f0/tts_fixtures")

FIXTURE_BYTES = {
    "t2w_codes.i32": 300,               # 75 int32 speech tokens
    "t2w_mel_stream_win0.f32": 16000,   # 80 * 50 floats  (BCT [80, 50])
    "t2w_mel_stream.f32": 32000,        # 80 * 100 floats (BCT [80, 100])
    "t2w_mel_final.f32": 16000,         # 80 * 50 floats  (BCT [80, 50])
}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


PROBE_SRC = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "minicpmo_token2mel.hpp"

namespace t2m = b70::minicpmo_token2mel;

#define CHECK(cond, msg) do { if (!(cond)) { throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " + (msg)); } } while (0)

template <typename E, typename F>
static bool throws_type(F&& fn) {
    try { fn(); } catch (const E&) { return true; } catch (...) { return false; }
    return false;
}

static void run_math() {
    CHECK(t2m::kChunkMain == 25 && t2m::kPreLookahead == 3 && t2m::kDt == 28 && t2m::kMelChannels == 80,
          "window/mel constants must match O5");
    CHECK(t2m::kMaxCodeVocab == 6561, "kMaxCodeVocab must be 6561");

    // cosine_t_span: endpoints exact, formula exact, monotonic non-decreasing, 1..16 valid.
    for (int steps : {1, 5, 10, 16}) {
        const auto span = t2m::cosine_t_span(steps);
        CHECK(span.size() == static_cast<size_t>(steps) + 1, "cosine_t_span size must be steps + 1");
        CHECK(span[0] == 0.0f, "cosine_t_span t[0] must be exactly 0");
        CHECK(span[size_t(steps)] == 1.0f, "cosine_t_span t[steps] must be exactly 1");
        constexpr float pi = 3.14159265358979323846f;
        for (int i = 0; i <= steps; ++i) {
            const float expected = 1.0f - std::cos((float(i) / float(steps)) * (pi / 2.0f));
            CHECK(span[size_t(i)] == expected, "cosine_t_span formula mismatch");
            if (i > 0) CHECK(span[size_t(i)] >= span[size_t(i) - 1], "cosine_t_span monotonicity");
        }
    }
    CHECK(throws_type<std::invalid_argument>([] { (void)t2m::cosine_t_span(0); }), "steps=0 must throw");
    CHECK(throws_type<std::invalid_argument>([] { (void)t2m::cosine_t_span(-1); }), "steps=-1 must throw");
    CHECK(throws_type<std::invalid_argument>([] { (void)t2m::cosine_t_span(17); }), "steps=17 must throw");
    CHECK(throws_type<std::invalid_argument>([] { (void)t2m::cosine_t_span(std::numeric_limits<int>::max()); }),
          "steps=INT_MAX must throw");

    // infer_prompt_cache_steps / validate_prompt_cache_att_planes.
    CHECK(t2m::infer_prompt_cache_steps(16) == 1, "ne2=16 -> 1 step");
    CHECK(t2m::infer_prompt_cache_steps(80) == 5, "ne2=80 -> 5 steps");
    CHECK(t2m::infer_prompt_cache_steps(256) == 16, "ne2=256 -> 16 steps");
    CHECK(throws_type<std::invalid_argument>([] { (void)t2m::infer_prompt_cache_steps(0); }), "ne2=0 must throw");
    CHECK(throws_type<std::invalid_argument>([] { (void)t2m::infer_prompt_cache_steps(-16); }), "ne2=-16 must throw");
    CHECK(throws_type<std::invalid_argument>([] { (void)t2m::infer_prompt_cache_steps(81); }), "ne2=81 must throw");
    const int64_t too_many_planes = (int64_t(std::numeric_limits<int>::max()) + 1) * 16;
    CHECK(throws_type<std::invalid_argument>([too_many_planes] { (void)t2m::infer_prompt_cache_steps(too_many_planes); }),
          "ne2 implying steps > INT_MAX must throw");

    t2m::validate_prompt_cache_att_planes(5, 640);  // 5 * 16 * 8
    t2m::validate_prompt_cache_att_planes(1, 128);
    CHECK(throws_type<std::invalid_argument>([] { t2m::validate_prompt_cache_att_planes(5, 639); }), "639 != 640");
    CHECK(throws_type<std::invalid_argument>([] { t2m::validate_prompt_cache_att_planes(5, 641); }), "641 != 640");
    CHECK(throws_type<std::invalid_argument>([] { t2m::validate_prompt_cache_att_planes(4, 640); }), "4 steps != 640");
    CHECK(throws_type<std::invalid_argument>([] { t2m::validate_prompt_cache_att_planes(0, 0); }), "0 steps invalid");

    // noise_canvas_frames: prompt + history(100) + max window(56), exact int overflow guards.
    CHECK(t2m::noise_canvas_frames(0) == 156, "noise_canvas_frames(0) must be 156");
    CHECK(t2m::noise_canvas_frames(302) == 458, "noise_canvas_frames(302) must be 458");
    const int imax = std::numeric_limits<int>::max();
    CHECK(t2m::noise_canvas_frames(imax - 156) == imax, "largest non-overflowing prompt must reach INT_MAX");
    CHECK(throws_type<std::invalid_argument>([imax] { (void)t2m::noise_canvas_frames(imax - 155); }),
          "one above max valid prompt must throw invalid_argument");
    CHECK(throws_type<std::invalid_argument>([] { (void)t2m::noise_canvas_frames(-1); }), "negative prompt must throw");

    // noise_window: channel-major [80][frames] -> time-major [T][80] slice at [first, first+T).
    const int frames = t2m::noise_canvas_frames(302);
    const auto c1 = t2m::make_noise_canvas(42, frames);
    const auto c2 = t2m::make_noise_canvas(42, frames);
    const auto c3 = t2m::make_noise_canvas(43, frames);
    CHECK(c1.size() == size_t(80) * size_t(frames), "canvas size mismatch");
    CHECK(c1 == c2, "same seed noise canvas must be bit-exact");
    CHECK(c1 != c3, "different seed noise canvas must differ");
    for (float v : c1) CHECK(std::isfinite(v), "canvas values must be finite");

    for (auto [off, T] : {std::pair<int,int>{0, 1}, std::pair<int,int>{302, 50},
                          std::pair<int,int>{352, 50}, std::pair<int,int>{402, 56},
                          std::pair<int,int>{frames - 1, 1}}) {
        const auto w = t2m::noise_window(c1, frames, off, T);
        CHECK(w.size() == size_t(T) * 80, "noise_window size mismatch");
        for (int t = 0; t < T; ++t)
            for (int ch = 0; ch < 80; ++ch)
                CHECK(w[size_t(t) * 80 + size_t(ch)] == c1[size_t(ch) * size_t(frames) + size_t(off + t)],
                      "noise_window transpose/offset mismatch");
    }

    CHECK(throws_type<std::invalid_argument>([&] { (void)t2m::noise_window(c1, frames, -1, 1); }), "first=-1 must throw");
    CHECK(throws_type<std::invalid_argument>([&] { (void)t2m::noise_window(c1, frames, 0, 0); }), "T=0 must throw");
    CHECK(throws_type<std::invalid_argument>([&] { (void)t2m::noise_window(c1, frames, frames, 1); }), "first=frames,T=1 must throw");
    CHECK(throws_type<std::invalid_argument>([&] { (void)t2m::noise_window(c1, frames, frames - 1, 2); }), "first+T overrun must throw");
    CHECK(throws_type<std::invalid_argument>([&] { (void)t2m::noise_window(c1, frames + 1, 0, 1); }), "canvas_frames/size mismatch must throw");
    CHECK(throws_type<std::invalid_argument>([&] { (void)t2m::noise_window(c1, 0, 0, 1); }), "canvas_frames=0 must throw");
    CHECK(throws_type<std::invalid_argument>([] { (void)t2m::make_noise_canvas(42, 0); }), "canvas frames=0 must throw");

    std::printf("PASS t2m_math\n");
}

static std::vector<float> read_f32(const std::string& path, size_t expected_floats) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK(bool(f), "cannot open fixture " + path);
    CHECK(f.tellg() == static_cast<std::streamsize>(expected_floats * sizeof(float)),
          "bad byte size for " + path);
    f.seekg(0);
    std::vector<float> v(expected_floats);
    CHECK(bool(f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(expected_floats * 4))),
          "short read for " + path);
    for (float x : v) CHECK(std::isfinite(x), "non-finite fixture value in " + path);
    return v;
}

static void run_fixture(const std::string& dir) {
    {
        std::ifstream f(dir + "/t2w_codes.i32", std::ios::binary | std::ios::ate);
        CHECK(bool(f) && f.tellg() == 300, "t2w_codes.i32 must be 300 bytes");
        f.seekg(0);
        int32_t codes[75];
        CHECK(bool(f.read(reinterpret_cast<char*>(codes), 300)), "short read t2w_codes.i32");
        for (int32_t c : codes) CHECK(c >= 0 && c < t2m::kMaxCodeVocab, "token ID outside [0, 6561)");
    }
    const auto win0 = read_f32(dir + "/t2w_mel_stream_win0.f32", 80 * 50);
    const auto stream = read_f32(dir + "/t2w_mel_stream.f32", 80 * 100);
    const auto final_mel = read_f32(dir + "/t2w_mel_final.f32", 80 * 50);
    (void)final_mel;

    // Channel-major [80, 100] stream holds win0 in columns 0..49 and win1 in columns 50..99.
    for (int c = 0; c < 80; ++c)
        for (int t = 0; t < 50; ++t)
            CHECK(stream[size_t(c) * 100 + t] == win0[size_t(c) * 50 + t],
                  "win0 must equal columns 0..49 of t2w_mel_stream");

    std::printf("PASS fixture (sizes, codes range, BCT win0 slice verified)\n");
}

int main(int argc, char** argv) {
    try {
        CHECK(argc >= 2, "usage: probe <math|fixture> [fix_dir]");
        const std::string mode = argv[1];
        if (mode == "math") run_math();
        else if (mode == "fixture") {
            CHECK(argc == 3, "fixture mode needs <fix_dir>");
            run_fixture(argv[2]);
        } else {
            throw std::runtime_error("unknown mode: " + mode);
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "PROBE FAIL: %s\n", e.what());
        return 1;
    }
}
"""


class Stage5B2CPUTests(unittest.TestCase):
    _tmp = None
    _probe_exe = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="mco55_stage5b2_cpu_")
        cls._tmpdir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._probe_exe = None
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None

    @classmethod
    def ensure_probe(cls) -> Path:
        if cls._probe_exe is not None and cls._probe_exe.is_file():
            return cls._probe_exe
        src = cls._tmpdir / "stage5b2_probe.cpp"
        exe = cls._tmpdir / "stage5b2_probe"
        src.write_text(PROBE_SRC, encoding="utf-8")
        cmd = [
            CXX, "-std=c++20", "-O2",
            "-DB70_MINICPMO_CPU_ONLY",
            f"-I{ARCANE / 'src/models'}",
            str(src), "-o", str(exe),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            if proc.returncode != 0:
                raise AssertionError(
                    "host g++ C++20 CPU-only probe compile failed:\ncmd: " + " ".join(cmd) +
                    "\nstderr:\n" + proc.stderr[-8000:]
                )
        finally:
            if src.exists():
                src.unlink()
        cls._probe_exe = exe
        return exe

    def run_probe(self, *args):
        exe = self.ensure_probe()
        proc = subprocess.run([str(exe), *[str(a) for a in args]],
                              capture_output=True, text=True, timeout=180)
        self.assertEqual(proc.returncode, 0,
                         msg=f"probe {args} failed (rc={proc.returncode}):\n"
                             f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        return proc.stdout

    # ---- 1. Static hygiene on arcane/src/models/minicpmo_token2mel.hpp -------------
    def test_token2mel_static_hygiene(self):
        self.assertTrue(TOKEN2MEL_HPP.is_file(), f"missing header: {TOKEN2MEL_HPP}")
        raw = TOKEN2MEL_HPP.read_text(encoding="utf-8")
        clean = strip_comments(raw)
        nospace = re.sub(r"\s+", "", clean)

        self.assertEqual(len(re.findall(r"^[ \t]*#pragma[ \t]+once\b", raw, flags=re.M)), 1,
                         "minicpmo_token2mel.hpp must have exactly one #pragma once directive")
        first_directive = next(ln.strip() for ln in clean.splitlines() if ln.strip().startswith("#"))
        self.assertEqual(first_directive, "#pragma once", "#pragma once must be the first directive")
        self.assertIn("#ifndef B70_MINICPMO_CPU_ONLY", clean,
                      "GPU section must remain guarded by #ifndef B70_MINICPMO_CPU_ONLY")

        # Zero environment reads or env_* helper calls.
        self.assertIsNone(re.search(r"\bgetenv\s*\(", clean),
                          "minicpmo_token2mel.hpp must not call getenv(")
        self.assertIsNone(re.search(r"\benv_[a-zA-Z0-9_]*\s*\(", clean),
                          "minicpmo_token2mel.hpp must not call env_* helpers")

        # Barrier-free GEMM: no SLM group_barrier allowed in minicpmo_token2mel.hpp.
        self.assertIsNone(re.search(r"\bgroup_barrier\b", clean),
                          "group_barrier must not be used in barrier-free minicpmo_token2mel.hpp")
        # Wave-75M5E promoted ESIMD XMX DPAS GEMM (replacing Wave-75M5B2's 8x4 SIMT tile).
        self.assertTrue(
            "GEMM_RM = 8, GEMM_RN = 4" in clean or "xmx::dpas<8, 8, float>" in clean,
            "8x4 SIMT tile (5B2) or ESIMD xmx::dpas<8, 8, float> (5E) must be configured")

        # SIMD16 + 128-GRF kernel properties present, oversized GRF and group shuffles absent.
        self.assertIn("grf_size<128>", nospace,
                      "grf_size<128> property must be present in minicpmo_token2mel.hpp")
        self.assertIn("sub_group_size<SG>", nospace,
                      "sub_group_size<SG> property must be present in minicpmo_token2mel.hpp")
        self.assertIsNone(re.search(r"grf_size\s*<\s*256\s*>", clean),
                          "grf_size<256> must not be requested in minicpmo_token2mel.hpp")
        for op in ("select_from_group", "group_broadcast", "shift_group_left"):
            self.assertIsNone(re.search(rf"\b{op}\b", clean),
                              f"{op} must not appear in minicpmo_token2mel.hpp")

        # LayerNorm epsilons and leaky_relu 0.01 slope intact.
        for eps in ("1.0e-12f", "1.0e-5f", "1.0e-6f"):
            self.assertIn(eps, nospace, f"LayerNorm epsilon {eps} must remain intact")
        self.assertTrue("leaky_relu" in clean or "LeakyRelu" in clean,
                        "leaky_relu/LeakyRelu activation must remain present")
        self.assertRegex(
            clean,
            r"(?:sycl::fmax\s*\(\s*v\s*,\s*0\.0f\s*\)\s*\+\s*0\.01f\s*\*|"
            r"es::max<float>\s*\(\s*v\s*,\s*0\.0f\s*\)\s*\+\s*negative\s*\*\s*0\.01f)",
            "leaky_relu slope must remain 0.01f")

        # Public Token2Mel API surface used by the decoupled GPU harness stays intact.
        self.assertRegex(clean, r"\bstruct\s+Token2MelPaths\b")
        self.assertRegex(clean, r"\bstruct\s+Token2MelConfig\b")
        self.assertRegex(clean, r"\bclass\s+Token2Mel\b")
        for method in ("load", "begin_turn", "process_window", "vram_bytes", "n_timesteps", "loaded", "free_all"):
            self.assertRegex(clean, rf"\b{method}\s*\(", f"Token2Mel::{method} must remain present")
        for fn in ("cosine_t_span", "infer_prompt_cache_steps", "validate_prompt_cache_att_planes",
                   "noise_canvas_frames", "noise_window", "make_noise_canvas"):
            self.assertRegex(clean, rf"\b{fn}\s*\(", f"{fn} must remain present")
        for name in ("encoder_gguf", "flow_extra_gguf", "flow_matching_gguf", "prompt_cache_gguf",
                     "out_mel_bct", "out_T"):
            self.assertIn(name, clean, f"API identifier {name} must remain present")

    # ---- 2. Host CPU pure-math helpers (g++ C++20 CPU-only) ------------------------
    def test_t2m_cpu_math_helpers(self):
        self.assertIn("PASS t2m_math", self.run_probe("math"))

    # ---- 3. Oracle fixture byte sizes/layout (skips cleanly when absent) + cleanliness ----
    def test_oracle_token2mel_fixture_byte_sizes(self):
        missing = [f for f in FIXTURE_BYTES if not (FIX_DIR / f).is_file()]
        if missing:
            self.skipTest("missing oracle token2mel fixtures in " + str(FIX_DIR) + ": " + ", ".join(missing))
        for name, size in FIXTURE_BYTES.items():
            self.assertEqual((FIX_DIR / name).stat().st_size, size,
                             f"byte size mismatch for {name}")
        out = self.run_probe("fixture", FIX_DIR)
        self.assertIn("PASS fixture", out)

    def test_repo_cleanliness_no_leftover_artifacts(self):
        # Compile all probe artifacts outside the repository.
        self.assertTrue(self.ensure_probe().is_file())
        self.assertFalse(REPO in self._tmpdir.parents or self._tmpdir == REPO,
                         f"probe temp dir must live outside repo, got {self._tmpdir}")

        # No Python bytecode cache or stage5b2 build leftovers inside arcane/tests.
        pycache = ARCANE / "tests" / "__pycache__"
        if pycache.exists():
            leftovers = list(pycache.glob("test_minicpmo55_stage5b2*"))
            self.assertEqual(leftovers, [], f"unexpected __pycache__ artifacts: {leftovers}")
        for suffix in ("*.o", "*.so", "stage5b2_probe*"):
            found = [p for p in (ARCANE / "tests").glob(suffix)
                     if p.name != "test_minicpmo55_stage5b2_cpu.py"]
            self.assertEqual(found, [], f"unexpected build artifacts in arcane/tests: {found}")

        # Ensure no unexpected untracked stage5b2 scratch/binary artifacts exist.
        proc = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"],
                              cwd=str(REPO), capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        allowed = {
            "arcane/tests/test_minicpmo55_stage5b2_cpu.py",
            "results/minicpmo55-stage5b2-token2mel.json",
            "results/minicpmo55-stage5b2-token2mel.md",
        }
        stage5b2_extra = sorted(
            p for p in proc.stdout.splitlines() if "stage5b2" in Path(p).name and p not in allowed
        )
        self.assertEqual(stage5b2_extra, [], f"unexpected stage5b2 untracked files: {stage5b2_extra}")

    # ---- 4. Stage 5B2 receipt arithmetic & wording consistency (#790) ---------------
    def test_stage5b2_receipt_arithmetic_and_wording(self):
        receipt_json = REPO / "results/minicpmo55-stage5b2-token2mel.json"
        receipt_md = REPO / "results/minicpmo55-stage5b2-token2mel.md"
        self.assertTrue(receipt_json.is_file(), f"missing {receipt_json}")
        self.assertTrue(receipt_md.is_file(), f"missing {receipt_md}")

        data = json.loads(receipt_json.read_text(encoding="utf-8"))
        e2e = data["live_card4_full_omni_e2e"]

        # Exact 4-run live TTS_UNIT median computed dynamically from raw array.
        runs = e2e["tts_unit_live_ms_runs"]
        self.assertEqual(len(runs), 4)
        expected_median = round(statistics.median(runs), 3)
        self.assertAlmostEqual(expected_median, 51.915, places=6)
        self.assertAlmostEqual(e2e["tts_unit_live_ms_median"], expected_median, places=6)

        # token2wav 3-call sum vs total (unassigned overhead transparency).
        call_sum = round(sum(e2e["token2wav_ref_call_ms"]), 2)
        total_ms = e2e["token2wav_ref_total_ms"]
        unassigned = round(total_ms - call_sum, 2)
        self.assertAlmostEqual(call_sum, 143.33, places=2)
        self.assertAlmostEqual(unassigned, 10.79, places=2)

        # Standalone ABBA pooled mean/median cross-check from raw arm samples.
        arms = data["standalone_card4_abba"]["arms"]
        base_samples = arms["a1"]["samples_ms"] + arms["a2"]["samples_ms"]
        opt_samples = arms["b1"]["samples_ms"] + arms["b2"]["samples_ms"]
        self.assertAlmostEqual(statistics.mean(base_samples),
                               data["standalone_card4_abba"]["base_combined"]["mean_turn_ms"], places=3)
        self.assertAlmostEqual(statistics.mean(opt_samples),
                               data["standalone_card4_abba"]["opt_combined"]["mean_turn_ms"], places=3)

        # Markdown receipt wording guards (#790).
        md = receipt_md.read_text(encoding="utf-8")
        self.assertIn("estimated serial standalone sum", md.lower())
        self.assertIn("51.915 ms", md)
        self.assertIn("143.33 ms", md)
        self.assertIn("10.79 ms", md)
        self.assertIn("separate from live-generated", md.lower())


if __name__ == "__main__":
    unittest.main(verbosity=2)
