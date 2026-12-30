#!/usr/bin/env python3
"""Wave-75M5C Stage 5C Track B: host-only CPU hygiene/unit/proof tests for MiniCPM-o 5.5 CausalVocoder.

Zero GPU, zero SYCL runtime, pure Python stdlib + host g++ (-DB70_MINICPMO_CPU_ONLY).
Never invokes git, icpx, ocloc or GPUs, and never reads pre-existing /tmp artifacts
(the C++ host probe compiles into a self-contained TemporaryDirectory outside the repo
and removes it on teardown).

Covers arcane/src/models/minicpmo_vocoder.hpp:
  - Wave-75M5C static kernel-hygiene contract: B70_MINICPMO_CPU_ONLY guard, zero
    getenv()/env_*(), zero group_barrier/SLM/shuffles (select_from_group/group_broadcast/
    shift_group_left), zero native::/approx/rsqrt/atomic/fast_math, zero reinterpret_cast
    on GPU device code, grf_size<128> + sub_group_size<16> (no grf_size<256>), explicit
    overlap checks (require_disjoint) in convolution/snake/leaky_repeat, Pitch RowSum
    compensated summation + exact ELU intact, CausalVocoder public API intact
    (tolerant of exact ConvKernel template parameter names).
  - Host CPU expected_pcm_samples sizing/bounds/overflow and encode_wav_24k_pcm16
    RIFF/WAVE contract, clamping, truncation, non-finite handling and exception bounds.
  - Oracle t2w_mel_*.f32 / t2w_pcm_*.f32 exact byte sizes and BCT/PCM layout (skips
    cleanly when /mnt/fast-ai is absent).
  - Independent pure-Python proof: fused win2_final (fresh=50, final=true in one block,
    kSourceCapacity >= 89) vs two-block (50, false) + (0, true) excite() lead phase-reset
    cadence and worst-case emission sizing (58 PCM frames = 27,840 samples), plus edge
    schedules and a deterministic 10,000-schedule randomized sweep.
  - Header capacity bounds parsed from header constants (kSourceCapacity >= 89,
    pcm_ arena slice and istft count bound >= 58*kHop, simulated mel/source/steps bounds).

Run all tests (once Track A edits land):
  python3 -B arcane/tests/test_minicpmo55_stage5c_cpu.py
Run Track-A-independent tests only (while Track A edits are still landing):
  python3 -B arcane/tests/test_minicpmo55_stage5c_cpu.py \
      Stage5C5CPUTests.test_expected_pcm_samples_sizing_and_errors
"""
import ast
import json
import math
import os
from pathlib import Path
import random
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
RECEIPT_JSON = REPO / "results/minicpmo55-stage5c-vocoder.json"

FIXTURE_BYTES = {
    "t2w_mel_stream.f32": 32000,       # 80 * 100 floats (BCT [80, 100])
    "t2w_mel_stream_win0.f32": 16000,  # 80 * 50 floats  (BCT [80, 50])
    "t2w_mel_final.f32": 16000,        # 80 * 50 floats  (BCT [80, 50])
    "t2w_pcm_stream.f32": 192000,      # 48000 floats (24000 + 24000)
    "t2w_pcm_final.f32": 111360,       # 27840 floats
    "t2w_pcm_24k.f32": 303360,         # 75840 floats (48000 + 27840)
}

STAGE5C_ALLOWLIST = {
    "arcane/tests/test_minicpmo55_stage5c_cpu.py",
    "results/minicpmo55-stage5c-vocoder.json",
    "results/minicpmo55-stage5c-vocoder.md",
}


def strip_comments(text: str) -> str:
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.S)
    return re.sub(r"//[^\n]*", "", text)


def balance_block(text: str, open_brace_pos: int) -> str:
    assert text[open_brace_pos] == "{"
    depth = 0
    for i in range(open_brace_pos, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_pos + 1:i]
    raise AssertionError("unbalanced braces in header body extraction")


def extract_after(clean: str, pattern: str) -> str:
    m = re.search(pattern, clean)
    if not m:
        raise AssertionError(f"pattern not found in header: {pattern}")
    brace = clean.find("{", m.end())
    if brace < 0:
        raise AssertionError(f"no body opening brace after {pattern}")
    return balance_block(clean, brace)


def eval_int_expr(expr: str, table: dict) -> int:
    """Evaluate a pure integer arithmetic C++ constant expression safely."""
    def visit(node):
        if isinstance(node, ast.Expression):
            return visit(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
            return int(node.value)
        if isinstance(node, ast.Name):
            if node.id not in table:
                raise KeyError(f"unknown constant {node.id} in expression {expr!r}")
            return int(table[node.id])
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            v = visit(node.operand)
            return +v if isinstance(node.op, ast.UAdd) else -v
        if isinstance(node, ast.BinOp):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add):
                return a + b
            if isinstance(node.op, ast.Sub):
                return a - b
            if isinstance(node.op, ast.Mult):
                return a * b
            if isinstance(node.op, ast.FloorDiv):
                return a // b
            if isinstance(node.op, ast.Div):
                return int(a / b)  # C++ constexpr integer division truncates toward zero
            if isinstance(node.op, ast.Mod):
                return a % b
        raise ValueError(f"unsupported construct in constant expression {expr!r}: {node!r}")

    return int(visit(ast.parse(expr, mode="eval")))


def header_int_constants(clean: str) -> dict:
    table = {}
    decls = re.findall(r"\bconstexpr\s+(?:int|size_t|std::size_t|uint32_t)\s+([^;]+);", clean)
    pending = []
    for body in decls:
        for part in body.split(","):
            part = part.strip()
            if not part or "[" in part or "{" in part:
                continue
            m = re.fullmatch(r"([A-Za-z_]\w*)\s*=\s*(.+)", part, flags=re.S)
            if m:
                pending.append((m.group(1), m.group(2).strip()))
    for _ in range(20):
        progress = False
        for name, expr in pending:
            if name in table:
                continue
            try:
                table[name] = eval_int_expr(expr, table)
                progress = True
            except (KeyError, ValueError, SyntaxError):
                pass
        if not progress:
            break
    return table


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
    CHECK(vc::kDelay == 8 && vc::kBlockFrames > 0, "delay/block constants sane");
    CHECK(vc::kZeroPrefixSamples == vc::kDelay * vc::kHop, "zero prefix must be kDelay*kHop");
    CHECK(vc::expected_pcm_samples(0, false) == 0, "0 non-final -> 0 samples");
    CHECK(vc::expected_pcm_samples(0, true) == 3840, "0 final -> delay flush 3840 samples");
    CHECK(vc::expected_pcm_samples(50, false) == 24000, "50 non-final -> 24000 samples");
    CHECK(vc::expected_pcm_samples(50, true) == 27840, "50 final -> 27840 samples");
    CHECK(vc::expected_pcm_samples(1, true) == 4320, "1 final -> 4320 samples");
    CHECK(vc::expected_pcm_samples(16, true) == 11520, "16 final -> 11520 samples");
    CHECK(vc::expected_pcm_samples(17, false) == 8160, "17 non-final -> 8160 samples");
    CHECK(vc::expected_pcm_samples(3, true) == 5280, "3 final -> 5280 samples");

    CHECK(throws_type<std::invalid_argument>([] { (void)vc::expected_pcm_samples(-1, false); }),
          "-1 non-final must throw invalid_argument");
    CHECK(throws_type<std::invalid_argument>([] { (void)vc::expected_pcm_samples(-1, true); }),
          "-1 final must throw invalid_argument");
    CHECK(throws_type<std::invalid_argument>([] { (void)vc::expected_pcm_samples(-1000000, true); }),
          "-1000000 final must throw invalid_argument");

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
    {
        const auto w = vc::encode_wav_24k_pcm16(nullptr, 0);
        check_wav_header(w, 0);
    }

    const float nan_v = std::numeric_limits<float>::quiet_NaN();
    const float inf_v = std::numeric_limits<float>::infinity();
    const std::vector<float> pcm = {
        0.0f, 1.0f, -1.0f,
        1.5f, -1.5f, 2.0f, -2.0f,
        0.5f, -0.5f,
        0.0002f, -0.0002f,
        0.99999f, -0.99999f,
        nan_v, inf_v, -inf_v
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

    CHECK(throws_type<std::invalid_argument>([] { (void)vc::encode_wav_24k_pcm16(nullptr, 1); }),
          "null PCM with n=1 must throw invalid_argument");
    CHECK(throws_type<std::invalid_argument>([] { (void)vc::encode_wav_24k_pcm16(nullptr, 1024); }),
          "null PCM with n=1024 must throw invalid_argument");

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

    for (int c = 0; c < 80; ++c)
        for (int t = 0; t < 50; ++t)
            CHECK(mel_stream[size_t(c) * 100 + t] == mel_win0[size_t(c) * 50 + t],
                  "win0 mel must equal first 50 columns of t2w_mel_stream");

    CHECK(pcm_full.size() == pcm_stream.size() + pcm_final.size(), "full PCM total length mismatch");
    CHECK(std::memcmp(pcm_full.data(), pcm_stream.data(), pcm_stream.size() * sizeof(float)) == 0,
          "pcm_24k prefix must equal t2w_pcm_stream");
    CHECK(std::memcmp(pcm_full.data() + pcm_stream.size(), pcm_final.data(),
                      pcm_final.size() * sizeof(float)) == 0,
          "pcm_24k suffix must equal t2w_pcm_final");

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


_F0_TABLE = [50.0 + ((i * 131) % 480) + 7.0 * math.sin(i * 0.913) for i in range(60000)]


def _simulate_schedule(calls, policy, k):
    """Independent pure-Python model of process_mel/block/retain/excite.

    k carries hop, delay, f0_right, decoder_right, decoder_history, block_frames,
    long_block, phase_frames and mel_cap/src_cap capacities.
    policy == "two_block" emits non-final blocks then a separate (0, True) drain.
    policy == "fused" folds the final drain into the last <= block_frames block.
    Returns per-call PCM sample counts, per-frame harmonic phase fractions for
    the excite() stream, and max observed (mel, source, pcm_frames, stft_steps).
    """
    hop = k["hop"]
    mel_frames = src_frames = emitted = 0
    first_chunk = True
    harmonics = (1, 2, 3, 5, 7, 9)
    phase = [((h * 0.17320508) + 0.041) % 1.0 for h in harmonics]
    g_src = 0
    max_mel = max_src = max_pcm_frames = max_steps = 0

    f0_table = _F0_TABLE

    def excite(phase_in, g_start, frames, lead, tail=-1):
        initials = list(phase_in)
        sums = [0.0] * len(harmonics)
        fracs = [0.0] * len(harmonics)
        restart = lead
        restarts = []
        rows = []
        for t in range(frames):
            if t == restart or t == tail:
                restarts.append(t)
                initials = list(fracs)
                sums = [0.0] * len(harmonics)
                restart = t + k["phase_frames"]
            row = []
            for j, h in enumerate(harmonics):
                inc = (f0_table[g_start + t] * float(h)) * (1.0 / 24000.0)
                sums[j] += inc - math.floor(inc)
                cyc = sums[j] * float(hop) + initials[j]
                fracs[j] = cyc - math.floor(cyc)
                row.append(fracs[j])
            rows.append(row)
        return (list(fracs) if frames else list(phase_in)), rows, tuple(restarts)

    turn_outs = []
    per_turn_fracs = []
    block_records = []
    for (T, is_final) in calls:
        available = (mel_frames - emitted) + T
        frames_target = max(0, available - (0 if is_final else k["delay"]))
        prefix = k["delay"] * hop if (first_chunk and frames_target and not is_final) else 0
        expected_turn_out = frames_target * hop + prefix
        out_n = prefix

        bspec = []
        pos = 0
        if policy == "two_block":
            while pos < T:
                rem = T - pos
                fresh = k["long_block"] if rem > k["block_frames"] else rem
                bspec.append((fresh, False))
                pos += fresh
            if is_final:
                bspec.append((0, True))
        elif policy == "fused":
            while pos < T:
                rem = T - pos
                if is_final and rem <= k["block_frames"]:
                    bspec.append((rem, True))
                    pos += rem
                else:
                    fresh = k["long_block"] if rem > k["block_frames"] else rem
                    bspec.append((fresh, False))
                    pos += fresh
            if is_final and T == 0:
                bspec.append((0, True))
        else:
            raise ValueError(f"unknown policy {policy}")

        turn_fracs = []
        for (fresh, fin) in bspec:
            received = mel_frames + fresh
            source = max(src_frames, received - (0 if fin else k["f0_right"]))
            added = source - src_frames
            em = max(emitted, source - (0 if fin else k["decoder_right"]))
            samples = (em - emitted) * hop
            lead = mel_frames + k["phase_frames"] - k["f0_right"] - src_frames
            tail_raw = received - k["f0_right"] - src_frames
            tail = tail_raw if (policy == "fused" and fin and tail_raw > 0) else -1
            restarts = ()
            if added:
                phase, rows, restarts = excite(phase, g_src, added, lead, tail)
                turn_fracs.extend(rows)
            g_src += added
            # STFT spectral steps (kStride = 4).
            steps = source * hop // 4 + 1 - (0 if fin else hop)
            if steps > 0:
                max_steps = max(max_steps, steps)
            max_mel = max(max_mel, received)
            max_src = max(max_src, source)
            max_pcm_frames = max(max_pcm_frames, samples // hop)
            if received > k["mel_cap"] or source > k["src_cap"]:
                raise AssertionError(
                    f"capacity exceeded under {policy}: received={received}/{k['mel_cap']} "
                    f"source={source}/{k['src_cap']} for fresh={fresh} final={fin} T={T}")
            drop = max(0, em - k["decoder_history"])
            mel_frames = received - drop
            src_frames = source - drop
            emitted = em - drop
            out_n += samples
            block_records.append({
                "fresh": fresh, "final": fin, "added": added, "lead": lead,
                "restarts": restarts, "pcm_frames": samples // hop, "steps": steps,
            })

        if out_n != expected_turn_out:
            raise AssertionError(f"PCM length mismatch for {calls}: {out_n} != {expected_turn_out}")
        if out_n:
            first_chunk = False
        turn_outs.append(out_n)
        per_turn_fracs.append(turn_fracs)
    return turn_outs, per_turn_fracs, (max_mel, max_src, max_pcm_frames, max_steps), block_records


STAGE5C_MODEL = {
    "hop": 480, "delay": 8, "f0_right": 3, "decoder_right": 5, "decoder_history": 31,
    "block_frames": 50, "long_block": 48, "phase_frames": 16, "mel_cap": 92, "src_cap": 89,
}


class Stage5CCPUTests(unittest.TestCase):
    _tmp = None
    _tmpdir = None
    _probe_exe = None

    @classmethod
    def setUpClass(cls):
        cls._tmp = tempfile.TemporaryDirectory(prefix="mco55_stage5c_cpu_")
        cls._tmpdir = Path(cls._tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls._probe_exe = None
        if cls._tmp is not None:
            cls._tmp.cleanup()
            cls._tmp = None
            cls._tmpdir = None

    @classmethod
    def ensure_probe(cls) -> Path:
        if cls._probe_exe is not None and cls._probe_exe.is_file():
            return cls._probe_exe
        src = cls._tmpdir / "stage5c_probe.cpp"
        exe = cls._tmpdir / "stage5c_probe"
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
        ns = re.sub(r"\s+", "", clean)

        self.assertEqual(len(re.findall(r"^[ \t]*#pragma[ \t]+once\b", raw, flags=re.M)), 1,
                         "minicpmo_vocoder.hpp must have exactly one #pragma once directive")
        first_directive = next(ln.strip() for ln in clean.splitlines() if ln.strip().startswith("#"))
        self.assertEqual(first_directive, "#pragma once", "#pragma once must be the first directive")
        self.assertIn("#ifndef B70_MINICPMO_CPU_ONLY", clean,
                      "GPU section must remain guarded by #ifndef B70_MINICPMO_CPU_ONLY")
        self.assertRegex(raw.split("#ifndef B70_MINICPMO_CPU_ONLY", 1)[1],
                         r"(?m)^[ \t]*#endif\b[^\n]*B70_MINICPMO_CPU_ONLY",
                         "B70_MINICPMO_CPU_ONLY guard must have a matching endif")

        gpu_section = clean.split("#ifndef B70_MINICPMO_CPU_ONLY", 1)[1]

        # Environment reads forbidden everywhere.
        self.assertIsNone(re.search(r"\bgetenv\s*\(", clean), "must not call getenv(")
        self.assertIsNone(re.search(r"\benv_[a-zA-Z0-9_]*\s*\(", clean), "must not call env_* helpers")

        # Dead im2col columns_ buffer stays removed.
        self.assertIsNone(re.search(r"\bcolumns_\b", clean), "dead im2col columns_ must stay removed")

        # Zero group barriers, SLM and subgroup shuffles/broadcasts.
        for pat, label in [
            (r"\bgroup_barrier\b", "group_barrier"),
            (r"\bbarrier\s*\(", "explicit barrier("),
            (r"\blocal_accessor\b", "local_accessor (SLM)"),
            (r"\blocal_space\b", "local_space (SLM)"),
            (r"address_space\s*::\s*local\b", "address_space::local (SLM)"),
            (r"\bsycl\s*::\s*local\b", "sycl::local (SLM)"),
            (r"\bselect_from_group\b", "select_from_group"),
            (r"\bgroup_broadcast\b", "group_broadcast"),
            (r"\bshift_group_left\b", "shift_group_left"),
        ]:
            self.assertIsNone(re.search(pat, clean), f"{label} must not appear in minicpmo_vocoder.hpp")

        # Zero fast-math / native intrinsics / approximations / atomics.
        for pat, label in [
            (r"native\s*::", "native:: intrinsics"),
            (r"\bapprox\b", "approx"),
            (r"\b\w*approx\w*\s*\(", "approx* function call"),
            (r"\brsqrt\b", "rsqrt"),
            (r"\batomic\w*", "atomic*"),
            (r"fast_math", "fast_math"),
            (r"fast-math", "fast-math flag"),
        ]:
            self.assertIsNone(re.search(pat, gpu_section), f"{label} must not appear in GPU code")

        # Zero reinterpret_cast on GPU buffer pointers (entire GPU section is pointer-clean).
        self.assertIsNone(re.search(r"\breinterpret_cast\b", gpu_section),
                          "GPU section must use sycl::vec load/store + address_space_cast, not reinterpret_cast")

        # SIMD16 + GRF128 properties present; every grf_size must be 128.
        self.assertIn("sub_group_size<16>", ns, "sub_group_size<16> must be present")
        self.assertIn("grf_size<128>", ns, "grf_size<128> must be present")
        grf_vals = [int(v) for v in re.findall(r"grf_size\s*<\s*(\d+)\s*>", clean)]
        self.assertTrue(grf_vals, "grf_size<128> must be present")
        self.assertEqual(set(grf_vals), {128}, f"only grf_size<128> allowed, found {grf_vals}")
        self.assertIn("sycl::fma", ns, "sycl::fma accumulation must remain in use")

        # ConvKernel struct and public CausalVocoder API (template params intentionally unconstrained).
        self.assertRegex(clean, r"\bstruct\s+ConvKernel\b")
        self.assertRegex(clean, r"\bclass\s+CausalVocoder\b")
        for method in ("load", "begin_turn", "process_mel", "vram_bytes", "loaded", "free_all"):
            self.assertRegex(clean, rf"\b{method}\s*\(", f"CausalVocoder::{method} must remain present")
        for fn in ("expected_pcm_samples", "encode_wav_24k_pcm16"):
            self.assertRegex(clean, rf"\b{fn}\s*\(", f"{fn} must remain present")

        # Explicit address-range overlap checks intact in all three helper families.
        rd_body = extract_after(clean, r"\bvoid\s+require_disjoint\s*\(")
        self.assertIn("throw", rd_body, "require_disjoint must throw on overlap")
        self.assertIn("std::logic_error", rd_body, "require_disjoint must throw std::logic_error")
        self.assertIn("overlaps its input", rd_body, "overlap error message must remain intact")
        for sig in (r"\bView\s+convolution\s*\(", r"\bView\s+snake\s*\(", r"\bView\s+leaky_repeat\s*\("):
            m = re.search(sig, clean)
            self.assertIsNotNone(m, f"{sig} must exist")
            body = clean[m.start():m.start() + 1800]
            self.assertIn("require_disjoint(", re.sub(r"\s+", "", body),
                          f"{sig} must call require_disjoint overlap guard")
        m_conv = re.search(r"\bView\s+convolution\s*\(", clean)
        self.assertIn("std::logic_error", clean[m_conv.start():m_conv.start() + 1800],
                      "convolution must retain explicit logic_error guards")

        # Pitch compensated RowSum summation and exact ELU (expm1) intact.
        rs_body = extract_after(clean, r"\bstruct\s+RowSum\b")
        rs_ns = re.sub(r"\s+", "", rs_body)
        self.assertIn("residual", rs_ns, "RowSum must carry a compensation residual field")
        self.assertIn("residual+=", rs_ns, "RowSum.add must accumulate the compensation residual")
        self.assertIn("sum+residual", rs_ns, "RowSum.value() must return sum + residual")
        self.assertRegex(clean, r"\baccumulate\s*\(\s*RowSum\s*&",
                         "RowSum accumulate overload must remain intact")
        self.assertGreaterEqual(clean.count("RowSum"), 3,
                                "RowSum must be actively used beyond its definition")
        self.assertIn("expm1", clean, "exact ELU (expm1) for Pitch F0 path must remain intact")

    # ---- 2. Host CPU sizing and WAV helpers (g++ C++20 CPU-only) -------------------
    def test_expected_pcm_samples_sizing_and_errors(self):
        self.assertIn("PASS expected_pcm_samples", self.run_probe("sizing"))

    def test_encode_wav_24k_pcm16_contract(self):
        self.assertIn("PASS encode_wav_24k_pcm16", self.run_probe("wav"))

    # ---- 3. Oracle fixtures (skip cleanly when absent) -----------------------------
    def test_oracle_vocoder_fixture_byte_sizes(self):
        missing = [f for f in FIXTURE_BYTES if not (FIX_DIR / f).is_file()]
        if missing:
            self.skipTest("missing oracle vocoder fixtures in " + str(FIX_DIR) + ": " + ", ".join(missing))
        for name, size in FIXTURE_BYTES.items():
            self.assertEqual((FIX_DIR / name).stat().st_size, size,
                             f"byte size mismatch for {name}")
        out = self.run_probe("fixture", FIX_DIR)
        self.assertIn("PASS fixture", out)

    # ---- 4. Pure-Python independent fused win2_final cadence & sizing proof --------
    def test_fused_win2_excite_lead_and_emission_python_proof(self):
        k = dict(STAGE5C_MODEL)

        # (a) Canonical O5 turn: win0(50,F), win1(50,F), win2(50,T) fused vs two-block.
        o5 = [(50, False), (50, False), (50, True)]
        r2b = _simulate_schedule(o5, "two_block", k)
        rfus = _simulate_schedule(o5, "fused", k)
        self.assertEqual(r2b[0], [24000, 24000, 27840])
        self.assertEqual(rfus[0], [24000, 24000, 27840])

        # Worst-case single-block emission for fresh=50, final=true is 58 PCM frames.
        self.assertEqual(rfus[2][2], 58, "worst-case fused block PCM emission must be 58 frames")
        self.assertEqual(58 * k["hop"], 27840)
        self.assertEqual(rfus[2][2] * k["hop"], 27840)

        # Exact excite() lead and phase-reset positions on the final window.
        last_2b = [b for b in r2b[3] if b["fresh"] == 50 or b["final"]][-2:]
        b_nonfinal, b_drain = last_2b
        self.assertEqual((b_nonfinal["added"], b_nonfinal["lead"], b_nonfinal["restarts"]),
                         (50, 16, (16, 32, 48)))
        self.assertEqual((b_drain["added"], b_drain["lead"], b_drain["restarts"]),
                         (3, 16, ()))

        last_fus = rfus[3][-1]
        self.assertEqual((last_fus["fresh"], last_fus["final"]), (50, True))
        self.assertEqual((last_fus["added"], last_fus["lead"]), (53, 16))
        # Fused restarts inside [0, added) match Block A's (16, 32, 48) plus the tail
        # boundary restart at 50, which matches the two-block drain block starting with sum=0.
        self.assertEqual(last_fus["restarts"], (16, 32, 48, 50))
        next_restart = max(last_fus["restarts"]) + k["phase_frames"]
        self.assertGreaterEqual(next_restart, last_fus["added"])
        # General drain-only theorem: (0, true) block has added = mel-source diff and
        # lead = diff + 13, so lead - added == 13 and its restart is never reached.
        for blk in r2b[3]:
            if blk["fresh"] == 0 and blk["final"]:
                self.assertEqual(blk["lead"] - blk["added"], k["phase_frames"] - k["f0_right"])
                self.assertGreaterEqual(blk["lead"], blk["added"])
                self.assertEqual(blk["restarts"], ())

        # Phase-trajectory equivalence across all harmonics (mod-1 congruence; only tiny
        # floating-point re-anchoring differences allowed, never a restart cadence jump).
        self.assertLess(self._max_frac_diff(r2b[1], rfus[1]), 1e-9)

        # (b) Named edge schedules: exact process_mel PCM counts + cadence equivalence.
        edge_cases = [
            ("final_only_1", [(1, True)], [480]),
            ("final_only_16", [(16, True)], [16 * 480]),
            ("final_only_50", [(50, True)], [50 * 480]),
            ("final_only_0", [(0, True)], [0]),
            ("nonfinal_17_plus_final_3", [(17, False), (3, True)], [8160, 5280]),
            ("nonfinal_51_plus_final_1", [(51, False), (1, True)], [24480, 4320]),
            ("final_only_51_chunked", [(51, True)], [24480]),
            ("final_only_100_chunked", [(100, True)], [48000]),
            ("nonfinal_50_plus_final_50", [(50, False), (50, True)], [24000, 27840]),
            ("tiny_nonfinal_1_final_1", [(1, False), (1, True)], [0, 960]),
            ("tiny_nonfinal_2_final_1", [(2, False), (1, True)], [0, 1440]),
        ]
        for name, calls, expected in edge_cases:
            with self.subTest(case=name):
                a = _simulate_schedule(calls, "two_block", k)
                b = _simulate_schedule(calls, "fused", k)
                self.assertEqual(a[0], expected, f"two_block {name} sample counts")
                self.assertEqual(b[0], expected, f"fused {name} sample counts")
                self.assertLess(self._max_frac_diff(a[1], b[1]), 1e-9, f"phase cadence {name}")
                self.assertLessEqual(b[2][0], k["mel_cap"], f"mel capacity {name}")
                self.assertLessEqual(b[2][1], k["src_cap"], f"source capacity {name}")

        # (c) Deterministic 10,000-schedule randomized sweep.
        rng = random.Random(20261230)
        widths = [0, 1, 2, 3, 4, 5, 8, 12, 15, 16, 17, 31, 32, 33, 48, 49, 50, 51, 52, 63, 64, 65, 80, 99, 100, 120]
        fwidths = [0, 1, 2, 3, 4, 15, 16, 17, 48, 49, 50, 51, 64, 99, 100]
        worst_diff = 0.0
        for _ in range(10000):
            ncalls = rng.randint(1, 4)
            calls = [(rng.choice(widths), False) for _ in range(ncalls - 1)]
            calls.append((rng.choice(fwidths), True))
            a = _simulate_schedule(calls, "two_block", k)
            b = _simulate_schedule(calls, "fused", k)
            self.assertEqual(a[0], b[0], f"sample count mismatch on {calls}")
            self.assertLessEqual(b[2][0], k["mel_cap"])
            self.assertLessEqual(b[2][1], k["src_cap"])
            self.assertLessEqual(b[2][2], 58, f"single-block PCM exceeded 58 frames on {calls}")
            worst_diff = max(worst_diff, self._max_frac_diff(a[1], b[1], fail_fast=1e-9))
        self.assertLess(worst_diff, 1e-9, f"sweep worst phase diff {worst_diff}")

    @staticmethod
    def _max_frac_diff(a_turns, b_turns, fail_fast=None):
        limit = fail_fast if fail_fast is not None else float("inf")
        worst = 0.0
        for a, b in zip(a_turns, b_turns):
            if len(a) != len(b):
                return float("inf")
            for ra, rb in zip(a, b):
                for x, y in zip(ra, rb):
                    d = abs(x - y)
                    if d > worst:
                        worst = d
                        if worst > limit:
                            return worst
        return worst

    # ---- 5. Header-derived capacity & buffer bounds (Track A target state) ---------
    def test_stage5c_header_capacity_and_buffer_bounds(self):
        clean = strip_comments(VOCODER_HPP.read_text(encoding="utf-8"))
        table = header_int_constants(clean)
        for required in ("kHop", "kDelay", "kF0Right", "kDecoderRight", "kDecoderHistory",
                         "kBlockFrames", "kLongBlock", "kPhaseFrames", "kSourceCapacity",
                         "kMelCapacity", "kMaxSteps", "kStride"):
            self.assertIn(required, table, f"failed to resolve constexpr {required}")

        self.assertGreaterEqual(table["kSourceCapacity"], 89,
                                "fused win2_final requires kSourceCapacity >= 89")
        self.assertGreaterEqual(table["kMelCapacity"], table["kSourceCapacity"],
                                "kMelCapacity must cover kSourceCapacity")

        # pcm_ arena slice capacity must hold the 58*kHop worst-case single-block output.
        m_pcm = re.search(r"\bpcm_\s*=\s*take\s*\(([^;]+)\)\s*;", clean)
        self.assertIsNotNone(m_pcm, "pcm_ arena allocation take(...) must exist")
        pcm_floats = eval_int_expr(m_pcm.group(1), table)
        self.assertGreaterEqual(pcm_floats, 58 * table["kHop"],
                                f"pcm_ capacity {pcm_floats} must hold at least {58 * table['kHop']} floats")

        # istft count bound must permit at least 58*kHop emitted samples.
        istft_body = extract_after(clean, r"\bvoid\s+istft\s*\(")
        bounds = []
        for raw_b in re.findall(r"count\s*>\s*([^|;&]+)", istft_body):
            try:
                bounds.append(eval_int_expr(raw_b.strip(), table))
            except (KeyError, ValueError, SyntaxError):
                continue
        self.assertTrue(bounds, "istft must retain an explicit count upper-bound check")
        self.assertGreaterEqual(max(bounds), 58 * table["kHop"],
                                f"istft count upper bound {bounds} rejects 58*kHop output")

        # Simulate using header's own geometry constants to prove buffer extents hold.
        sim_k = {
            "hop": table["kHop"], "delay": table["kDelay"], "f0_right": table["kF0Right"],
            "decoder_right": table["kDecoderRight"], "decoder_history": table["kDecoderHistory"],
            "block_frames": table["kBlockFrames"], "long_block": table["kLongBlock"],
            "phase_frames": table["kPhaseFrames"], "mel_cap": table["kMelCapacity"],
            "src_cap": table["kSourceCapacity"],
        }
        for calls in (
            [(50, False), (50, False), (50, True)],
            [(1, True)], [(16, True)], [(50, True)], [(0, True)],
            [(17, False), (3, True)], [(51, False), (1, True)],
            [(51, True)], [(120, True)], [(50, False), (100, True)],
        ):
            out_counts, _, maxima, _ = _simulate_schedule(calls, "fused", sim_k)
            self.assertLessEqual(maxima[0], table["kMelCapacity"])
            self.assertLessEqual(maxima[1], table["kSourceCapacity"])
            self.assertLessEqual(maxima[3], table["kMaxSteps"],
                                 f"STFT steps {maxima[3]} exceed kMaxSteps {table['kMaxSteps']}")
            self.assertTrue(all(c >= 0 for c in out_counts))

    # ---- 6. Cleanliness & optional receipt sanity ----------------------------------
    def test_repo_cleanliness_no_leftover_artifacts(self):
        # Probe binary and sources live outside the repo and are cleaned up.
        exe = self.ensure_probe()
        self.assertTrue(exe.is_file())
        self.assertFalse(REPO in self._tmpdir.parents or self._tmpdir == REPO,
                         f"probe temp dir must live outside repo, got {self._tmpdir}")

        # Self-contained: PROBE_SRC never references pre-existing /tmp files.
        self.assertNotIn("/tmp", PROBE_SRC)

        pycache = ARCANE / "tests" / "__pycache__"
        if pycache.exists():
            leftovers = list(pycache.glob("test_minicpmo55_stage5c*"))
            self.assertEqual(leftovers, [], f"unexpected __pycache__ artifacts: {leftovers}")
        for pattern in ("*.o", "*.so", "stage5c_probe*", "*stage5c*.o"):
            found = [p for p in (ARCANE / "tests").glob(pattern)
                     if p.name != "test_minicpmo55_stage5c_cpu.py"]
            self.assertEqual(found, [], f"unexpected build artifacts in arcane/tests: {found}")

        # Allowlist check without invoking git: only the test and permitted receipt files.
        candidates = list(REPO.glob("*stage5c*")) + list((REPO / "results").glob("*stage5c*"))
        candidates += list((ARCANE / "tests").glob("*stage5c*"))
        unexpected = sorted(
            str(p.relative_to(REPO)) for p in candidates
            if str(p.relative_to(REPO)) not in STAGE5C_ALLOWLIST
        )
        self.assertEqual(unexpected, [], f"unexpected stage5c scratch files outside allowlist: {unexpected}")

    def test_stage5c_receipt_consistency_if_present(self):
        if not RECEIPT_JSON.is_file():
            self.skipTest("stage5c receipt not written yet: " + str(RECEIPT_JSON))
        doc = json.loads(RECEIPT_JSON.read_text(encoding="utf-8"))
        if "mean_turn_ms" in doc and "turn_ms_samples" in doc:
            samples = doc["turn_ms_samples"]
            self.assertTrue(samples)
            self.assertAlmostEqual(doc["mean_turn_ms"], statistics.mean(samples), places=6)
            self.assertAlmostEqual(doc["median_turn_ms"], statistics.median(samples), places=6)
            self.assertAlmostEqual(doc["min_turn_ms"], min(samples), places=6)
            self.assertAlmostEqual(doc["max_turn_ms"], max(samples), places=6)
            self.assertAlmostEqual(doc["ms_per_unit"], doc["mean_turn_ms"] / 3.0, places=6)
            self.assertAlmostEqual(doc["rtf"], doc["mean_turn_ms"] / (75840.0 / 24.0), places=6)
            self.assertGreater(doc["vram_bytes"], 0)
        for key in ("win0_ms", "win1_ms", "win2_ms", "median_turn_ms", "mean_turn_ms",
                    "min_turn_ms", "max_turn_ms", "ms_per_unit", "rtf", "vram_bytes"):
            self.assertIn(key, doc)


if __name__ == "__main__":
    unittest.main(verbosity=2)
