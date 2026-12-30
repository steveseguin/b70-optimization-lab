#!/usr/bin/env python3
"""Wave-75M5B1 Stage 5B1 Track B: host-only CPU hygiene/unit tests for MiniCPM-o 5.5 CausalVocoder.

Zero GPU, zero SYCL runtime, pure Python stdlib + host g++ (-DB70_MINICPMO_CPU_ONLY).
Covers arcane/src/models/minicpmo_vocoder.hpp:
  - Post-Wave-75M5B1 static kernel-hygiene contract (no env reads/calls, dead im2col columns_ removed,
    sub_group_size<16> and grf_size<128> present, no grf_size<256>, no subgroup shuffle ops,
    CausalVocoder public API intact).
  - expected_pcm_samples sizing, bounds and overflow/negative exception behavior.
  - encode_wav_24k_pcm16 RIFF/WAVE header, truncation toward zero, clamping, NaN/Inf->0, null/size throws.
  - Oracle t2w_mel_*.f32 / t2w_pcm_*.f32 byte sizes and layout relationships when fixtures exist.

Does not depend on /tmp/test_w75m5b1_vocoder_gpu.cpp and never touches GPUs or writes build files into the repo.

Run all tests:
  python3 -B arcane/tests/test_minicpmo55_stage5b1_cpu.py
Run non-static tests only (while Track A edits are still landing):
  python3 -B arcane/tests/test_minicpmo55_stage5b1_cpu.py \
      Stage5B1CPUTests.test_expected_pcm_samples_sizing_and_errors \
      Stage5B1CPUTests.test_encode_wav_24k_pcm16_contract \
      Stage5B1CPUTests.test_oracle_vocoder_fixture_byte_sizes \
      Stage5B1CPUTests.test_repo_cleanliness_no_leftover_artifacts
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
VOCODER_HPP = ARCANE / "src/models/minicpmo_vocoder.hpp"
CXX = os.environ.get("CXX_HOST", "g++")
FIX_DIR = Path("/mnt/fast-ai/ext/mco55-oracle-0f7114f0/tts_fixtures")

FIXTURE_BYTES = {
    "t2w_mel_stream.f32": 32000,       # 80 * 100 floats (BCT [80, 100])
    "t2w_mel_stream_win0.f32": 16000,  # 80 * 50 floats  (BCT [80, 50])
    "t2w_mel_final.f32": 16000,        # 80 * 50 floats  (BCT [80, 50])
    "t2w_pcm_stream.f32": 192000,      # 48000 floats (24000 + 24000)
    "t2w_pcm_final.f32": 111360,       # 27840 floats
    "t2w_pcm_24k.f32": 303360,         # 75840 floats (48000 + 27840)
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
#include <vector>

#include "minicpmo_vocoder.hpp"

namespace vc = b70::minicpmo_vocoder;

#define CHECK(cond, msg) do { if (!(cond)) { throw std::runtime_error(std::string("line ") + std::to_string(__LINE__) + ": " + (msg)); } } while (0)

template <typename E, typename F>
static bool throws_type(F&& fn) {
    try { fn(); } catch (const E&) { return true; } catch (...) { return false; }
    return false;
}

static uint16_t rd16(const std::vector<uint8_t>& b, size_t off) {
    return static_cast<uint16_t>(b[off] | (uint16_t(b[off + 1]) << 8));
}

static uint32_t rd32(const std::vector<uint8_t>& b, size_t off) {
    return uint32_t(b[off]) | (uint32_t(b[off + 1]) << 8) |
           (uint32_t(b[off + 2]) << 16) | (uint32_t(b[off + 3]) << 24);
}

static void check_wav_header(const std::vector<uint8_t>& w, size_t n_samples) {
    CHECK(w.size() == 44 + 2 * n_samples, "WAV byte size must be 44 + 2*n");
    CHECK(std::memcmp(w.data(), "RIFF", 4) == 0, "bytes 0..3 must be RIFF");
    CHECK(rd32(w, 4) == uint32_t(36 + 2 * n_samples), "RIFF chunk size must be 36 + data_bytes");
    CHECK(std::memcmp(w.data() + 8, "WAVEfmt ", 8) == 0, "bytes 8..15 must be WAVEfmt ");
    CHECK(rd32(w, 16) == 16, "fmt chunk size must be 16");
    CHECK(rd16(w, 20) == 1, "audio format must be PCM=1");
    CHECK(rd16(w, 22) == 1, "num channels must be mono=1");
    CHECK(rd32(w, 24) == 24000, "sample rate must be 24000");
    CHECK(rd32(w, 28) == 48000, "byte rate must be 48000");
    CHECK(rd16(w, 32) == 2, "block align must be 2");
    CHECK(rd16(w, 34) == 16, "bits per sample must be 16");
    CHECK(std::memcmp(w.data() + 36, "data", 4) == 0, "bytes 36..39 must be data");
    CHECK(rd32(w, 40) == 2 * n_samples, "data chunk size must be 2*n");
}

static void run_sizing() {
    CHECK(vc::kSampleRate == 24000 && vc::kHop == 480 && vc::kMelChannels == 80,
          "sample rate / hop / mel channel constants must match O5 HiFT");
    CHECK(vc::expected_pcm_samples(0, false) == 0, "0 non-final -> 0 samples");
    CHECK(vc::expected_pcm_samples(0, true) == 3840, "0 final -> delay flush 3840 samples");
    CHECK(vc::expected_pcm_samples(50, false) == 24000, "50 non-final -> 24000 samples");
    CHECK(vc::expected_pcm_samples(50, true) == 27840, "50 final -> 27840 samples");
    CHECK(vc::expected_pcm_samples(1, true) == 4320, "1 final -> 4320 samples");
    CHECK(vc::expected_pcm_samples(16, true) == 11520, "16 final -> 11520 samples");
    CHECK(vc::expected_pcm_samples(17, false) == 8160, "17 non-final -> 8160 samples");
    CHECK(vc::expected_pcm_samples(3, true) == 5280, "3 final -> 5280 samples");

    // Negative frame counts throw std::invalid_argument.
    CHECK(throws_type<std::invalid_argument>([] { (void)vc::expected_pcm_samples(-1, false); }),
          "-1 non-final must throw invalid_argument");
    CHECK(throws_type<std::invalid_argument>([] { (void)vc::expected_pcm_samples(-1, true); }),
          "-1 final must throw invalid_argument");
    CHECK(throws_type<std::invalid_argument>([] { (void)vc::expected_pcm_samples(-1000000, true); }),
          "-1000000 final must throw invalid_argument");

    // Exact overflow boundary around INT_MAX for both non-final and final calls.
    const int imax = std::numeric_limits<int>::max();
    const int max_nf = imax / vc::kHop;
    CHECK(vc::expected_pcm_samples(max_nf, false) == max_nf * vc::kHop,
          "largest non-overflowing non-final count must succeed");
    CHECK(throws_type<std::overflow_error>([max_nf] { (void)vc::expected_pcm_samples(max_nf + 1, false); }),
          "max_nf+1 non-final must throw overflow_error");

    const int max_f = imax / vc::kHop - vc::kDelay;
    CHECK(vc::expected_pcm_samples(max_f, true) == (max_f + vc::kDelay) * vc::kHop,
          "largest non-overflowing final count must succeed");
    CHECK(throws_type<std::overflow_error>([max_f] { (void)vc::expected_pcm_samples(max_f + 1, true); }),
          "max_f+1 final must throw overflow_error");
    CHECK(throws_type<std::overflow_error>([imax] { (void)vc::expected_pcm_samples(imax, false); }),
          "INT_MAX non-final must throw overflow_error");
    CHECK(throws_type<std::overflow_error>([imax] { (void)vc::expected_pcm_samples(imax, true); }),
          "INT_MAX final must throw overflow_error");

    std::printf("PASS expected_pcm_samples\n");
}

static void run_wav() {
    // Null + zero length produces a valid 44-byte empty RIFF/WAVE header.
    {
        const auto w = vc::encode_wav_24k_pcm16(nullptr, 0);
        check_wav_header(w, 0);
    }

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    const std::vector<float> pcm = {
        0.0f, 1.0f, -1.0f,
        1.5f, -1.5f, 2.0f, -2.0f,
        0.5f, -0.5f,               // truncation toward zero: 16383.5 -> 16383, not 16384
        0.0002f, -0.0002f,         // 6.5534 -> 6, -6.5534 -> -6
        0.99999f, -0.99999f,       // within (0,1) stays below 32767 after truncation
        nan_v, inf_v, -inf_v       // non-finite inputs -> 0
    };
    const std::vector<int16_t> expected = {
        0, 32767, -32767,
        32767, -32767, 32767, -32767,
        16383, -16383,
        6, -6,
        32766, -32766,
        0, 0, 0
    };
    CHECK(pcm.size() == expected.size(), "internal test vector size mismatch");
    const auto w = vc::encode_wav_24k_pcm16(pcm.data(), pcm.size());
    check_wav_header(w, pcm.size());
    for (size_t i = 0; i < expected.size(); ++i) {
        const int16_t got = static_cast<int16_t>(rd16(w, 44 + 2 * i));
        CHECK(got == expected[i], "PCM16 sample " + std::to_string(i) + " mismatch: got " +
              std::to_string(got) + " expected " + std::to_string(expected[i]));
    }

    // Null with nonzero count throws std::invalid_argument.
    CHECK(throws_type<std::invalid_argument>([] { (void)vc::encode_wav_24k_pcm16(nullptr, 1); }),
          "null PCM with n=1 must throw invalid_argument");
    CHECK(throws_type<std::invalid_argument>([] { (void)vc::encode_wav_24k_pcm16(nullptr, 1024); }),
          "null PCM with n=1024 must throw invalid_argument");

    // Oversized sample counts throw std::length_error before any allocation or dereference.
    float dummy = 0.25f;
    const size_t u32_limit_samples = size_t((std::numeric_limits<uint32_t>::max() - 36u) / 2u);
    const size_t overflow_n = u32_limit_samples + 1;
    CHECK(throws_type<std::length_error>([&] { (void)vc::encode_wav_24k_pcm16(&dummy, overflow_n); }),
          "WAV byte length exceeding uint32 RIFF limit must throw length_error");
    CHECK(throws_type<std::length_error>([&] {
        (void)vc::encode_wav_24k_pcm16(&dummy, std::numeric_limits<size_t>::max());
    }), "SIZE_MAX sample count must throw length_error");
    CHECK(throws_type<std::length_error>([&] {
        (void)vc::encode_wav_24k_pcm16(&dummy, std::numeric_limits<size_t>::max() / 2);
    }), "SIZE_MAX/2 sample count must throw length_error");

    std::printf("PASS encode_wav_24k_pcm16\n");
}

static std::vector<uint8_t> read_bytes(const std::string& path, size_t expected_bytes) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    CHECK(bool(f), "cannot open fixture " + path);
    CHECK(f.tellg() == static_cast<std::streamsize>(expected_bytes),
          "bad byte size for " + path + ": got " + std::to_string(f.tellg()));
    f.seekg(0);
    std::vector<uint8_t> b(expected_bytes);
    CHECK(bool(f.read(reinterpret_cast<char*>(b.data()), static_cast<std::streamsize>(expected_bytes))),
          "short read for " + path);
    return b;
}

static std::vector<float> as_f32(const std::vector<uint8_t>& b) {
    CHECK(b.size() % 4 == 0, "f32 file byte count must be a multiple of 4");
    std::vector<float> v(b.size() / 4);
    std::memcpy(v.data(), b.data(), b.size());
    for (float x : v) CHECK(std::isfinite(x), "non-finite value in fixture");
    return v;
}

static void run_fixture(const std::string& dir) {
    const auto mel_stream = as_f32(read_bytes(dir + "/t2w_mel_stream.f32", 32000));
    const auto mel_win0 = as_f32(read_bytes(dir + "/t2w_mel_stream_win0.f32", 16000));
    const auto mel_final = as_f32(read_bytes(dir + "/t2w_mel_final.f32", 16000));
    const auto pcm_stream = as_f32(read_bytes(dir + "/t2w_pcm_stream.f32", 192000));
    const auto pcm_final = as_f32(read_bytes(dir + "/t2w_pcm_final.f32", 111360));
    const auto pcm_full = as_f32(read_bytes(dir + "/t2w_pcm_24k.f32", 303360));
    (void)mel_final;

    // t2w_mel_stream is channel-major [80, 100]: win0 is the first 50 columns of each channel.
    for (int c = 0; c < 80; ++c)
        for (int t = 0; t < 50; ++t)
            CHECK(mel_stream[size_t(c) * 100 + t] == mel_win0[size_t(c) * 50 + t],
                  "win0 mel must equal first 50 columns of t2w_mel_stream");

    // Full PCM is exactly stream PCM followed by final PCM.
    CHECK(pcm_full.size() == pcm_stream.size() + pcm_final.size(), "full PCM total length mismatch");
    CHECK(std::memcmp(pcm_full.data(), pcm_stream.data(), pcm_stream.size() * sizeof(float)) == 0,
          "pcm_24k prefix must equal t2w_pcm_stream");
    CHECK(std::memcmp(pcm_full.data() + pcm_stream.size(), pcm_final.data(),
                      pcm_final.size() * sizeof(float)) == 0,
          "pcm_24k suffix must equal t2w_pcm_final");

    // Cross-check WAV encoder byte count on the oracle's full PCM length.
    const auto wav = vc::encode_wav_24k_pcm16(pcm_full.data(), pcm_full.size());
    check_wav_header(wav, 75840);
    CHECK(wav.size() == 151724, "encoded oracle PCM WAV size must be 151724 bytes");

    std::printf("PASS fixture (6 exact sizes, BCT win0 slice, PCM concat verified)\n");
}

int main(int argc, char** argv) {
    try {
        CHECK(argc >= 2, "usage: probe <sizing|wav|fixture> [fix_dir]");
        const std::string mode = argv[1];
        if (mode == "sizing") run_sizing();
        else if (mode == "wav") run_wav();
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


class Stage5B1CPUTests(unittest.TestCase):
    _tmp = None
    _probe_exe = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="mco55_stage5b1_cpu_")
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
        src = cls._tmpdir / "stage5b1_probe.cpp"
        exe = cls._tmpdir / "stage5b1_probe"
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

    # ---- 1. Static hygiene on arcane/src/models/minicpmo_vocoder.hpp --------------
    def test_vocoder_static_hygiene(self):
        self.assertTrue(VOCODER_HPP.is_file(), f"missing header: {VOCODER_HPP}")
        raw = VOCODER_HPP.read_text(encoding="utf-8")
        clean = strip_comments(raw)
        nospace = re.sub(r"\s+", "", clean)

        self.assertEqual(len(re.findall(r"^[ \t]*#pragma[ \t]+once\b", raw, flags=re.M)), 1,
                         "minicpmo_vocoder.hpp must have exactly one #pragma once directive")
        first_directive = next(ln.strip() for ln in clean.splitlines() if ln.strip().startswith("#"))
        self.assertEqual(first_directive, "#pragma once", "#pragma once must be the first directive")
        self.assertIn("#ifndef B70_MINICPMO_CPU_ONLY", clean,
                      "GPU section must remain guarded by #ifndef B70_MINICPMO_CPU_ONLY")

        # Zero environment reads or env_* helper calls.
        self.assertIsNone(re.search(r"\bgetenv\s*\(", clean),
                          "minicpmo_vocoder.hpp must not call getenv(")
        self.assertIsNone(re.search(r"\benv_[a-zA-Z0-9_]*\s*\(", clean),
                          "minicpmo_vocoder.hpp must not call env_* helpers")

        # Dead im2col columns_ buffer must be completely removed (member and references).
        self.assertIsNone(re.search(r"\bcolumns_\b", clean),
                          "dead im2col buffer columns_ must be removed from minicpmo_vocoder.hpp")

        # SIMD16 + 128-GRF kernel properties present, oversized GRF and group shuffles absent.
        self.assertIn("sub_group_size<16>", nospace,
                      "sub_group_size<16> property must be present in minicpmo_vocoder.hpp")
        self.assertIn("grf_size<128>", nospace,
                      "grf_size<128> property must be present in minicpmo_vocoder.hpp")
        self.assertIsNone(re.search(r"grf_size\s*<\s*256\s*>", clean),
                          "grf_size<256> must not be requested in minicpmo_vocoder.hpp")
        for op in ("select_from_group", "group_broadcast", "shift_group_left"):
            self.assertIsNone(re.search(rf"\b{op}\b", clean),
                              f"{op} must not appear in minicpmo_vocoder.hpp")

        # Public API surface used by the decoupled GPU harness stays intact.
        self.assertRegex(clean, r"\bclass\s+CausalVocoder\b")
        for method in ("load", "begin_turn", "process_mel", "vram_bytes", "loaded", "free_all"):
            self.assertRegex(clean, rf"\b{method}\s*\(", f"CausalVocoder::{method} must remain present")
        for fn in ("expected_pcm_samples", "encode_wav_24k_pcm16"):
            self.assertRegex(clean, rf"\b{fn}\s*\(", f"{fn} must remain present")

    # ---- 2. Host CPU sizing and WAV helpers (g++ C++20 CPU-only) -------------------
    def test_expected_pcm_samples_sizing_and_errors(self):
        self.assertIn("PASS expected_pcm_samples", self.run_probe("sizing"))

    def test_encode_wav_24k_pcm16_contract(self):
        self.assertIn("PASS encode_wav_24k_pcm16", self.run_probe("wav"))

    # ---- 3. Oracle fixture byte sizes/layout (skips cleanly when absent) + cleanliness ----
    def test_oracle_vocoder_fixture_byte_sizes(self):
        missing = [f for f in FIXTURE_BYTES if not (FIX_DIR / f).is_file()]
        if missing:
            self.skipTest("missing oracle vocoder fixtures in " + str(FIX_DIR) + ": " + ", ".join(missing))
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

        # No Python bytecode cache or stage5b1 build leftovers inside arcane/tests.
        pycache = ARCANE / "tests" / "__pycache__"
        if pycache.exists():
            leftovers = list(pycache.glob("test_minicpmo55_stage5b1*"))
            self.assertEqual(leftovers, [], f"unexpected __pycache__ artifacts: {leftovers}")
        for suffix in ("*.o", "*.so", "stage5b1_probe*"):
            found = [p for p in (ARCANE / "tests").glob(suffix)
                     if p.name != "test_minicpmo55_stage5b1_cpu.py"]
            self.assertEqual(found, [], f"unexpected build artifacts in arcane/tests: {found}")

        # Ensure no unexpected untracked stage5b1 scratch/binary artifacts exist.
        proc = subprocess.run(["git", "ls-files", "--others", "--exclude-standard"],
                              cwd=str(REPO), capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        allowed = {
            "arcane/tests/test_minicpmo55_stage5b1_cpu.py",
            "results/minicpmo55-stage5b1-vocoder.json",
            "results/minicpmo55-stage5b1-vocoder.md",
        }
        stage5b1_extra = sorted(
            p for p in proc.stdout.splitlines() if "stage5b1" in Path(p).name and p not in allowed
        )
        self.assertEqual(stage5b1_extra, [], f"unexpected stage5b1 untracked files: {stage5b1_extra}")


    # ---- 4. Receipt arithmetic & scope distinction check (#790) ---------------
    def test_stage5b1_receipt_arithmetic_and_distinctions(self):
        receipt_path = REPO / "results/minicpmo55-stage5b1-vocoder.json"
        self.assertTrue(receipt_path.is_file(), f"missing receipt: {receipt_path}")
        doc = json.loads(receipt_path.read_text(encoding="utf-8"))

        # Compute arm-pair median averages directly from retained ABBA arm observations.
        abba = doc["standalone_card4_abba"]
        arms = abba["arms"]
        arm_med_means = abba["arm_pair_median_means"]
        base_arm_vals = [arms["base1"]["median_turn_ms"], arms["base2"]["median_turn_ms"]]
        opt_arm_vals = [arms["opt1"]["median_turn_ms"], arms["opt2"]["median_turn_ms"]]
        self.assertAlmostEqual(arm_med_means["base_turn_ms"], statistics.median(base_arm_vals), places=6)
        self.assertAlmostEqual(arm_med_means["opt_turn_ms"], statistics.median(opt_arm_vals), places=6)

        # Window sums match pooled turn_ms within rounding tolerance.
        bm = abba["base_mean"]
        om = abba["opt_mean"]
        self.assertAlmostEqual(bm["win0_ms"] + bm["win1_ms"] + bm["win2_ms"], bm["turn_ms"], delta=0.001)
        self.assertAlmostEqual(om["win0_ms"] + om["win1_ms"] + om["win2_ms"], om["turn_ms"], delta=0.001)

        # Verify explicit non-bit-exact parity, resource, and latency scope distinctions.
        parity = doc["parity_card4"]
        self.assertEqual(parity["parity_scope"], "close_fp32_numerical_agreement_not_bit_exact")
        self.assertGreater(parity["full_75840_rmse"], 0.0)
        self.assertGreater(parity["full_75840_max_abs"], 0.0)
        self.assertEqual(doc["zeinfo_standalone"]["spills"], 0)
        self.assertEqual(doc["zeinfo_full_binary"]["spills"], 6)
        self.assertIn("scope_distinctions", doc)
        for key in ("parity", "resources", "latency"):
            self.assertTrue(doc["scope_distinctions"].get(key))


if __name__ == "__main__":
    unittest.main(verbosity=2)
