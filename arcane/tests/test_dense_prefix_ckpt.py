#!/usr/bin/env python3
"""Issue #416 gate: opt-in exact-prefix disk checkpoints for Dense --serve workers.

Runs offline C++ Store/Session unit tests by default. Pass --live (or set
ARCANE_TEST_CKPT_LIVE=1) after building arcane/build/b70_engine to exercise
the full Card-0 cross-process Qwen2.5-0.5B + SmolLM2-135M live hardware matrix.
"""

from __future__ import annotations

import os
from pathlib import Path
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import unittest

TESTS_DIR = Path(__file__).resolve().parent
ARCANE_DIR = TESTS_DIR.parent
REPO_ROOT = ARCANE_DIR.parent
DEFAULT_ENGINE = ARCANE_DIR / "build" / "b70_engine"
DEFAULT_QWEN25 = Path(
    "/media/steve/extended-ssd/llm-models/canary-bench-p2/qwen2.5-coder-0.5b-instruct-q4_k_m.gguf"
)
DEFAULT_SMOLLM2 = Path(
    "/media/steve/extended-ssd/llm-models/canary-bench-p2/SmolLM2-135M-Instruct-Q8_0.gguf"
)

LIVE_REQUESTED = False

CPP_UNIT_SRC = r"""
#define B70_SHARED_HOST_ONLY 1
#include "dense_prefix_ckpt.hpp"

#include <cassert>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

namespace pc = b70::pckpt;
namespace fs = std::filesystem;

struct FakeGraph final : pc::GraphOps {
    int pos = 0;
    int ctx = 2048;
    int vocab = 32000;
    uint32_t flags = pc::kFlagEsimdHcUp;
    std::string block;
    std::string tag = "test/engine v1";
    std::vector<int32_t> hist;
    bool is_armed = false;
    uint32_t armed_pos = 0;
    std::vector<int32_t> armed_tokens;
    b70::PageAlignedBuffer<uint8_t> armed_payload;
    double armed_io_ms = 0.0;

    static constexpr uint64_t kLayers = 2, kKvHeads = 2, kHeadDim = 16;

    std::string runtime_block() const override { return block; }
    int current_pos() const override { return pos; }
    int max_ctx() const override { return ctx; }
    int vocab_size() const override { return vocab; }
    size_t history_size() const override { return hist.size(); }
    uint32_t prefill_flags() const override { return flags; }
    std::string engine_tag() const override { return tag; }
    uint64_t payload_bytes(uint32_t positions) override {
        return 4ull * positions * kLayers * kKvHeads * kHeadDim;
    }
    void snapshot(uint32_t positions, std::vector<int32_t>& tokens,
                  b70::PageAlignedBuffer<uint8_t>& payload) override {
        assert(positions > 0 && positions <= hist.size());
        tokens.assign(hist.begin(), hist.begin() + positions);
        const uint64_t bytes = payload_bytes(positions);
        payload.resize(bytes);
        for (uint64_t i = 0; i < bytes; ++i) {
            payload.data()[i] = static_cast<uint8_t>((i * 131u + positions * 17u) & 0xffu);
        }
    }
    void arm(uint32_t positions, std::vector<int32_t>&& tokens,
             b70::PageAlignedBuffer<uint8_t>&& payload, double io_ms) override {
        is_armed = true;
        armed_pos = positions;
        armed_tokens = std::move(tokens);
        armed_payload = std::move(payload);
        armed_io_ms = io_ms;
    }
    void disarm() noexcept override {
        is_armed = false;
        armed_pos = 0;
        armed_tokens.clear();
        armed_payload.reset();
    }
    bool armed() const noexcept override { return is_armed; }
};

static pc::Identity make_id(uint64_t seed) {
    pc::Identity id{};
    id.weights.file_size = 123456789ull + seed;
    id.weights.sample.fill(static_cast<uint8_t>(seed & 0xffu));
    id.weights.arch = "qwen2";
    id.weights.dims = {2, 64, 128, 4, 2, 16, 16, 32000, 32768, 32768, 0};
    id.weights.float_bits = {0x358637bdu, 0x49742400u, 0x3f800000u};
    id.tokenizer.has_tokenizer = 1;
    id.tokenizer.tokenizer.fill(static_cast<uint8_t>((seed + 11) & 0xffu));
    id.tokenizer.has_gguf_meta = 1;
    id.tokenizer.gguf_meta.fill(static_cast<uint8_t>((seed + 29) & 0xffu));
    return id;
}

int main() {
    // 1. Strict id validation
    assert(pc::id_error("chat_01.v2-a").empty());
    for (const char* bad : {"", ".", "..", "../x", "a/b", "a\\b", "a b", "a:b"}) {
        assert(!pc::id_error(bad).empty());
    }
    assert(!pc::id_error(std::string(65, 'a')).empty());
    assert(pc::id_error(std::string(64, 'a')).empty());

    const fs::path root = fs::temp_directory_path() / "arcane_pckpt_unit_test";
    fs::remove_all(root);
    fs::create_directories(root);
    // Unrelated file must survive PC purge and LRU eviction.
    const fs::path keep_file = root / "notes.txt";
    { std::ofstream f(keep_file); f << "keep-me\n"; }

    // 2. Round-trip save -> unload -> fresh Session load -> exact payload
    const pc::Identity base_id = make_id(1);
    const uint64_t per_pos_bytes = 4ull * 2 * 2 * 16; // 256 B/pos
    uint64_t one_file_bytes = 0;
    {
        auto fg = std::make_unique<FakeGraph>();
        auto* raw = fg.get();
        raw->pos = 11;
        for (int i = 0; i < 11; ++i) raw->hist.push_back(100 + i);
        pc::Session sess({root, 4096}, base_id, std::move(fg));

        // Too short (< 2) rejected
        raw->pos = 1;
        raw->hist = {100};
        assert(sess.handle({"PC", "save", "too_short"}, {}).line.rfind("@@ERR bad_request PC:", 0) == 0);
        raw->pos = 11;
        raw->hist.resize(11);
        for (int i = 0; i < 11; ++i) raw->hist[size_t(i)] = 100 + i;

        // Invalid states rejected
        assert(sess.handle({"PC", "save", "../escape"}, {}).line.rfind("@@ERR bad_request PC:", 0) == 0);
        assert(sess.handle({"PC", "save", "x"}, {true, -1, false}).line == "@@ERR needs_reset");
        assert(sess.handle({"PC", "save", "x"}, {false, -1, true}).line.rfind("@@ERR bad_request PC:", 0) == 0);

        const auto rep = sess.handle({"PC", "save", "sess_a"}, {});
        assert(rep.line.rfind("@@PCOK save sess_a positions=10 ", 0) == 0);
        one_file_bytes = sess.store().total_bytes();
        assert(one_file_bytes > 10 * per_pos_bytes + 40);
    }

    // Load in fresh session, verify 1-short positions=10 & exact payload bytes
    {
        auto fg = std::make_unique<FakeGraph>();
        auto* raw = fg.get();
        pc::Session sess({root, 4096}, base_id, std::move(fg));
        assert(sess.handle({"PC", "load", "missing_id"}, {}).line.rfind("@@PCMISS not_found ", 0) == 0);
        assert(!raw->armed());

        const auto rep = sess.handle({"PC", "load", "sess_a"}, {});
        assert(rep.line.rfind("@@PCOK load sess_a positions=10 ", 0) == 0);
        assert(raw->armed() && raw->armed_pos == 10 && raw->armed_tokens.size() == 10);
        assert(raw->armed_tokens[0] == 100 && raw->armed_tokens[9] == 109);
        assert(raw->armed_payload.count == 10 * per_pos_bytes);
        for (uint64_t i = 0; i < raw->armed_payload.count; ++i) {
            assert(raw->armed_payload.data()[i] == static_cast<uint8_t>((i * 131u + 10u * 17u) & 0xffu));
        }

        // ctx_too_small check
        raw->disarm();
        raw->pos = 0;
        raw->ctx = 10;
        assert(sess.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS ctx_too_small ", 0) == 0);
        assert(!raw->armed() && raw->pos == 0);
    }

    // 3. Mismatch & corruption checks
    {
        auto fg1 = std::make_unique<FakeGraph>();
        pc::Identity bad_w = base_id; bad_w.weights.file_size += 1;
        pc::Session sw({root, 4096}, bad_w, std::move(fg1));
        assert(sw.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS model_mismatch ", 0) == 0);

        auto fg2 = std::make_unique<FakeGraph>();
        pc::Identity bad_t = base_id; bad_t.tokenizer.tokenizer[0] ^= 0xffu;
        pc::Session st({root, 4096}, bad_t, std::move(fg2));
        assert(st.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS tokenizer_mismatch ", 0) == 0);

        auto fg3 = std::make_unique<FakeGraph>();
        fg3->flags = 0;
        pc::Session so({root, 4096}, base_id, std::move(fg3));
        assert(so.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS option_mismatch ", 0) == 0);
    }

    // Corrupt trailer bit-flip & truncation
    const fs::path ckpt_a = root / pc::entry_file_name("sess_a");
    {
        std::vector<uint8_t> orig;
        {
            std::ifstream f(ckpt_a, std::ios::binary);
            orig.assign((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        }
        auto flip = orig;
        flip[orig.size() - 50] ^= 0x01u;
        { std::ofstream f(ckpt_a, std::ios::binary | std::ios::trunc); f.write(reinterpret_cast<const char*>(flip.data()), flip.size()); }
        pc::Session s({root, 4096}, base_id, std::make_unique<FakeGraph>());
        assert(s.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS corrupt ", 0) == 0);

        // Truncate
        { std::ofstream f(ckpt_a, std::ios::binary | std::ios::trunc); f.write(reinterpret_cast<const char*>(orig.data()), orig.size() - 10); }
        assert(s.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS corrupt ", 0) == 0);

        // Restore
        { std::ofstream f(ckpt_a, std::ios::binary | std::ios::trunc); f.write(reinterpret_cast<const char*>(orig.data()), orig.size()); }
    }

    // 4. Max-bytes too-large guard + LRU eviction + delete + purge
    {
        auto fg = std::make_unique<FakeGraph>();
        auto* raw = fg.get();
        raw->pos = 11;
        for (int i = 0; i < 11; ++i) raw->hist.push_back(200 + i);
        // Budget fits 1 entry cleanly, rejects > budget, evicts 1 when saving a 2nd.
        pc::Session slim({root, one_file_bytes + 64}, base_id, std::move(fg));
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        const auto ev = slim.handle({"PC", "save", "sess_b"}, {});
        assert(ev.line.find("evicted=1") != std::string::npos);
        raw->pos = 0; raw->hist.clear();
        assert(slim.handle({"PC", "load", "sess_a"}, {}).line.rfind("@@PCMISS not_found ", 0) == 0);

        // Too-large entry does not touch sess_b
        pc::Session tiny({root, one_file_bytes - 1}, base_id, std::make_unique<FakeGraph>());
        auto* raw2 = new FakeGraph();
        raw2->pos = 11; raw2->hist.assign(11, 5);
        pc::Session tiny2({root, one_file_bytes - 1}, base_id, std::unique_ptr<pc::GraphOps>(raw2));
        assert(tiny2.handle({"PC", "save", "sess_c"}, {}).line.rfind("@@ERR prefix_ckpt_too_large ", 0) == 0);

        assert(slim.handle({"PC", "delete", "sess_b"}, {}).line == "@@PCOK delete sess_b removed=1");
        assert(slim.handle({"PC", "delete", "sess_b"}, {}).line == "@@PCOK delete sess_b removed=0");
        raw->pos = 11; raw->hist.assign(11, 200);
        assert(slim.handle({"PC", "save", "sess_d"}, {}).line.rfind("@@PCOK save sess_d ", 0) == 0);
        assert(slim.handle({"PC", "purge"}, {}).line == "@@PCOK purge removed=1");
        assert(fs::exists(keep_file));
    }

    fs::remove_all(root);
    std::puts("PASS C++ host dense_prefix_ckpt unit tests");
    return 0;
}
"""


def parse_kv_tokens(line: str) -> dict[str, str]:
    out = {}
    for tok in line.strip().split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


class DenseWorker:
    def __init__(self, engine: Path, model: Path, extra_args: list[str], card: int = 0):
        env = os.environ.copy()
        # Keep in-memory host cache off unless explicitly overridden so disk PC is isolated.
        env.setdefault("B70_HOST_CACHE", "0")
        cmd = [
            str(engine),
            "--model",
            str(model),
            "--card",
            str(card),
            "--ctx",
            "2048",
            "--serve",
            *extra_args,
        ]
        self.t_start = time.monotonic()
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        self._q: queue.Queue[str | None] = queue.Queue()
        self._stderr_lines: list[str] = []
        self._out_thread = threading.Thread(target=self._pump_stdout, daemon=True)
        self._err_thread = threading.Thread(target=self._pump_stderr, daemon=True)
        self._out_thread.start()
        self._err_thread.start()
        self.cap_line = self._read_until("@@CAP", timeout=120.0)
        self.ready_line = self._read_until("@@READY", timeout=120.0)
        self.t_ready = time.monotonic()

    def _pump_stdout(self) -> None:
        assert self.proc.stdout is not None
        try:
            for line in self.proc.stdout:
                self._q.put(line)
        finally:
            self._q.put(None)

    def _pump_stderr(self) -> None:
        assert self.proc.stderr is not None
        for line in self.proc.stderr:
            self._stderr_lines.append(line.rstrip())

    def _readline(self, timeout: float = 60.0) -> str | None:
        try:
            return self._q.get(timeout=timeout)
        except queue.Empty:
            err = "\n".join(self._stderr_lines[-30:])
            raise TimeoutError(f"Worker timed out after {timeout:.1f}s; stderr:\n{err}")

    def _read_until(self, prefix: str, timeout: float = 120.0) -> str:
        deadline = time.monotonic() + timeout
        while True:
            rem = max(0.1, deadline - time.monotonic())
            line = self._readline(timeout=rem)
            if line is None:
                err = "\n".join(self._stderr_lines[-30:])
                raise RuntimeError(f"Worker exited while waiting for {prefix}; stderr:\n{err}")
            s = line.strip()
            if s.startswith(prefix):
                return s
            if s.startswith("@@ERR"):
                raise RuntimeError(f"Worker error waiting for {prefix}: {s}")

    def cmd(self, line: str, timeout: float = 60.0) -> str:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()
        reply = self._readline(timeout=timeout)
        if reply is None:
            err = "\n".join(self._stderr_lines[-30:])
            raise RuntimeError(f"EOF after {line!r}; stderr:\n{err}")
        return reply.strip()

    def tokenize(self, text: str) -> list[int]:
        rep = self.cmd("E " + text.encode("utf-8").hex())
        if rep == "@@IDS":
            return []
        if not rep.startswith("@@IDS "):
            raise RuntimeError(f"Unexpected E reply: {rep}")
        return [int(x) for x in rep.split()[1:]]

    def feed(self, toks: list[int]) -> tuple[dict[str, str], float]:
        t0 = time.monotonic()
        rep = self.cmd("F " + " ".join(str(t) for t in toks), timeout=120.0)
        wall_ms = (time.monotonic() - t0) * 1000.0
        if not rep.startswith("@@FED "):
            raise RuntimeError(f"Unexpected F reply: {rep}")
        parts = rep.split()
        info = {"count": parts[1], "next_tok": parts[2], "ms": parts[3]}
        info.update(parse_kv_tokens(" ".join(parts[4:])))
        return info, wall_ms

    def gen(self, max_toks: int = 24) -> tuple[list[int], float]:
        assert self.proc.stdin is not None
        t0 = time.monotonic()
        t_first = None
        out: list[int] = []
        self.proc.stdin.write(f"G {max_toks}\n")
        self.proc.stdin.flush()
        deadline = time.monotonic() + 120.0
        while True:
            rem = max(0.1, deadline - time.monotonic())
            line = self._readline(timeout=rem)
            if line is None:
                err = "\n".join(self._stderr_lines[-30:])
                raise RuntimeError(f"EOF in G; stderr:\n{err}")
            s = line.strip()
            if s.startswith("@@TOK "):
                if t_first is None:
                    t_first = time.monotonic()
                out.append(int(s.split()[1]))
            elif s.startswith("@@EOS "):
                if t_first is None:
                    t_first = time.monotonic()
                out.append(int(s.split()[1]))
            elif s.startswith("@@DONE "):
                break
            elif s.startswith("@@ERR"):
                raise RuntimeError(f"Error in G: {s}")
        first_ms = ((t_first or time.monotonic()) - t0) * 1000.0
        return out, first_ms

    def close(self) -> None:
        try:
            if self.proc.stdin and not self.proc.stdin.closed:
                self.proc.stdin.write("Q\n")
                self.proc.stdin.flush()
            self.proc.wait(timeout=10)
        except Exception:
            self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass
        finally:
            for stream in (self.proc.stdout, self.proc.stderr, self.proc.stdin):
                if stream:
                    try:
                        stream.close()
                    except Exception:
                        pass
            self._out_thread.join(timeout=1.0)
            self._err_thread.join(timeout=1.0)


class DensePrefixCkptOfflineTests(unittest.TestCase):
    def test_cpp_host_store_and_session(self) -> None:
        compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("icpx")
        if not compiler:
            self.skipTest("No C++20 compiler available")
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "test_pckpt.cpp"
            exe = Path(td) / "test_pckpt"
            src.write_text(CPP_UNIT_SRC, encoding="utf-8")
            subprocess.run(
                [
                    compiler,
                    "-std=c++20",
                    "-O2",
                    f"-I{ARCANE_DIR / 'include' / 'runtime'}",
                    str(src),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            res = subprocess.run([str(exe)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, msg=f"stderr={res.stderr}\nstdout={res.stdout}")
            self.assertIn("PASS C++ host dense_prefix_ckpt unit tests", res.stdout)


class DensePrefixCkptLiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        if not (LIVE_REQUESTED or os.environ.get("ARCANE_TEST_CKPT_LIVE") == "1"):
            raise unittest.SkipTest("Set ARCANE_TEST_CKPT_LIVE=1 or pass --live for live GPU tests")
        if not DEFAULT_ENGINE.is_file():
            raise RuntimeError(f"Missing engine binary: {DEFAULT_ENGINE}")
        if not DEFAULT_QWEN25.is_file() or not DEFAULT_SMOLLM2.is_file():
            raise RuntimeError("Missing Qwen2.5-0.5B or SmolLM2-135M GGUF for #416 live test")

    def test_live_prefix_checkpoint_roundtrip_and_guards(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            cdir = Path(td) / "pckpt"

            # 1. Default launch (no --prefix-cache-dir): prefix_ckpt=0 and zero files
            w0 = DenseWorker(DEFAULT_ENGINE, DEFAULT_QWEN25, [])
            try:
                self.assertIn("prefix_ckpt=0", w0.cap_line)
                self.assertEqual(w0.cmd("PC purge"), "@@ERR no_prefix_ckpt")
            finally:
                w0.close()

            # 2. Ineligible launch (--kv q8_0 with --prefix-cache-dir): prefix_ckpt=0
            wq8 = DenseWorker(DEFAULT_ENGINE, DEFAULT_QWEN25, ["--kv", "q8_0", "--prefix-cache-dir", str(cdir)])
            try:
                self.assertIn("prefix_ckpt=0", wq8.cap_line)
                self.assertEqual(wq8.cmd("PC save a"), "@@ERR no_prefix_ckpt")
            finally:
                wq8.close()

            # 3. Unsaved session leaves 0 files; eligible session saves ~570 tok A, runs B, exits
            w1 = DenseWorker(DEFAULT_ENGINE, DEFAULT_QWEN25, ["--prefix-cache-dir", str(cdir)])
            try:
                self.assertIn("prefix_ckpt=1", w1.cap_line)
                base_para = (
                    "Review this deterministic Python compiler optimization snippet and explain how "
                    "constant propagation avoids redundant branch checks inside tight loops. "
                )
                toks_a: list[int] = []
                i = 0
                while len(toks_a) < 570:
                    toks_a = w1.tokenize(base_para * (20 + i))
                    i += 1
                toks_a = toks_a[:570]
                toks_b = w1.tokenize("Briefly list three prime numbers smaller than twenty.")
                toks_suf = w1.tokenize(" Continue with two concise bullet points on loop unrolling.")[:17]
                toks_a_plus = toks_a + toks_suf
                toks_changed = toks_a[:300] + w1.tokenize(" Completely different continuation branch.")

                # Golden greedy & seeded outputs on w1
                fed_a_cold, wall_cold_a_ms = w1.feed(toks_a)
                self.assertEqual(int(fed_a_cold["restored"]), 0)
                self.assertEqual(int(fed_a_cold["eval"]), len(toks_a))
                gen_a_cold, _ = w1.gen(24)

                # Unsaved session check: R and verify cdir empty
                self.assertEqual(w1.cmd("R"), "@@OK")
                self.assertFalse(cdir.exists() and any(cdir.iterdir()))

                # Now save exact A (stores len(A)-1 = 569 positions), switch to B, get cold A+17 and seeded
                fed_a_save, _ = w1.feed(toks_a)
                save_rep = w1.cmd("PC save sess_a")
                self.assertIn(f"positions={len(toks_a) - 1} ", save_rep)
                self.assertEqual(w1.cmd("R"), "@@OK")
                w1.feed(toks_b)
                w1.gen(12)

                self.assertEqual(w1.cmd("R"), "@@OK")
                fed_ap_cold, _ = w1.feed(toks_a_plus)
                gen_ap_cold, _ = w1.gen(24)

                self.assertEqual(w1.cmd("R"), "@@OK")
                self.assertEqual(w1.cmd("S seed=42 temp=0.7 top_k=40"), "@@OK")
                w1.feed(toks_a_plus)
                gen_ap_seeded_cold, _ = w1.gen(24)
            finally:
                w1.close()

            # Full cold reload baseline wall (process start -> model load -> F(A) -> first token)
            t_cold_proc0 = time.monotonic()
            wcold = DenseWorker(DEFAULT_ENGINE, DEFAULT_QWEN25, [])
            try:
                wcold.feed(toks_a)
                cold_gen, _ = wcold.gen(1)
                cold_start_to_first_ms = (time.monotonic() - t_cold_proc0) * 1000.0
                self.assertEqual(cold_gen[0], gen_a_cold[0])
            finally:
                wcold.close()

            # 4. Fresh process after unloading worker: PC load sess_a -> F(A), F(A+17) greedy & seeded, changed
            t_res_proc0 = time.monotonic()
            w2 = DenseWorker(DEFAULT_ENGINE, DEFAULT_QWEN25, ["--prefix-cache-dir", str(cdir)])
            try:
                self.assertTrue(w2.cmd("PC save ../bad").startswith("@@ERR bad_request"))
                load_rep = w2.cmd("PC load sess_a")
                self.assertTrue(load_rep.startswith(f"@@PCOK load sess_a positions={len(toks_a) - 1} "), load_rep)
                fed_res_a, wall_res_a_ms = w2.feed(toks_a)
                gen_res_a, _ = w2.gen(24)
                res_start_to_first_ms = (time.monotonic() - t_res_proc0) * 1000.0

                self.assertEqual(int(fed_res_a["restored"]), len(toks_a) - 1)
                self.assertEqual(int(fed_res_a["eval"]), 1)
                self.assertEqual(gen_res_a, gen_a_cold)

                # Replay A + 17 greedy
                self.assertEqual(w2.cmd("R"), "@@OK")
                self.assertTrue(w2.cmd("PC load sess_a").startswith("@@PCOK load "))
                fed_res_ap, wall_res_ap_ms = w2.feed(toks_a_plus)
                gen_res_ap, _ = w2.gen(24)
                self.assertEqual(int(fed_res_ap["restored"]), len(toks_a) - 1)
                self.assertEqual(int(fed_res_ap["eval"]), len(toks_a_plus) - (len(toks_a) - 1))
                self.assertEqual(gen_res_ap, gen_ap_cold)

                # Replay A + 17 seeded (exact deterministic parity across process unload)
                self.assertEqual(w2.cmd("R"), "@@OK")
                self.assertTrue(w2.cmd("PC load sess_a").startswith("@@PCOK load "))
                self.assertEqual(w2.cmd("S seed=42 temp=0.7 top_k=40"), "@@OK")
                fed_res_seed, _ = w2.feed(toks_a_plus)
                gen_res_seed, _ = w2.gen(24)
                self.assertEqual(int(fed_res_seed["restored"]), len(toks_a) - 1)
                self.assertEqual(gen_res_seed, gen_ap_seeded_cold)

                # Changed prompt falls back cleanly to cold replay (restored=0)
                self.assertEqual(w2.cmd("R"), "@@OK")
                self.assertEqual(w2.cmd("S temp=0"), "@@OK")
                self.assertTrue(w2.cmd("PC load sess_a").startswith("@@PCOK load "))
                fed_chg, _ = w2.feed(toks_changed)
                self.assertEqual(int(fed_chg["restored"]), 0)
                self.assertEqual(int(fed_chg["eval"]), len(toks_changed))

                # Corrupt checkpoint -> @@PCMISS corrupt, clean cold replay still succeeds
                ckpt_files = list(cdir.glob("ckpt_*.arcpckp"))
                self.assertEqual(len(ckpt_files), 1)
                orig_bytes = ckpt_files[0].read_bytes()
                ckpt_files[0].write_bytes(orig_bytes[:-16])
                self.assertEqual(w2.cmd("R"), "@@OK")
                self.assertTrue(w2.cmd("PC load sess_a").startswith("@@PCMISS corrupt "))
                fed_after_corrupt, _ = w2.feed(toks_b)
                self.assertEqual(int(fed_after_corrupt["restored"]), 0)
                ckpt_files[0].write_bytes(orig_bytes)

                # Save file size for eviction test below
                ckpt_size = len(orig_bytes)
            finally:
                w2.close()

            # 5. Different model (SmolLM2-135M) hits model_mismatch and replays cleanly
            w_other = DenseWorker(DEFAULT_ENGINE, DEFAULT_SMOLLM2, ["--prefix-cache-dir", str(cdir)])
            try:
                miss_rep = w_other.cmd("PC load sess_a")
                self.assertTrue(miss_rep.startswith("@@PCMISS model_mismatch "), miss_rep)
                sm_toks = w_other.tokenize("Hello from SmolLM2.")
                fed_sm, _ = w_other.feed(sm_toks)
                self.assertEqual(int(fed_sm["restored"]), 0)
                w_other.gen(8)
            finally:
                w_other.close()

            # 6. Delete, max-bytes LRU eviction & purge
            w3 = DenseWorker(
                DEFAULT_ENGINE,
                DEFAULT_QWEN25,
                ["--prefix-cache-dir", str(cdir), "--prefix-cache-max-bytes", str(ckpt_size + 4096)],
            )
            try:
                self.assertEqual(w3.cmd("PC delete sess_a"), "@@PCOK delete sess_a removed=1")
                self.assertTrue(w3.cmd("PC load sess_a").startswith("@@PCMISS not_found "))
                w3.feed(toks_a)
                self.assertTrue(w3.cmd("PC save evict_1").startswith("@@PCOK save evict_1 "))
                self.assertEqual(w3.cmd("R"), "@@OK")
                time.sleep(0.05)
                w3.feed(toks_a)
                ev2 = w3.cmd("PC save evict_2")
                self.assertIn("evicted=1", ev2)
                self.assertEqual(w3.cmd("R"), "@@OK")
                self.assertTrue(w3.cmd("PC load evict_1").startswith("@@PCMISS not_found "))
                self.assertEqual(w3.cmd("PC purge"), "@@PCOK purge removed=1")
            finally:
                w3.close()

            print(
                f"LIVE_CKPT_REPORT tokens={len(toks_a)} restored={len(toks_a)-1} "
                f"cold_feed_ms={fed_a_cold['ms']} res_feed_ms={fed_res_a['ms']} "
                f"restore_h2d_ms={fed_res_a.get('restore_ms')} res_ap17_ms={fed_res_ap['ms']} "
                f"cold_start_to_first_ms={cold_start_to_first_ms:.1f} "
                f"res_start_to_first_ms={res_start_to_first_ms:.1f} load_rep={load_rep!r}",
                flush=True,
            )


if __name__ == "__main__":
    if "--live" in sys.argv:
        LIVE_REQUESTED = True
        sys.argv.remove("--live")
    unittest.main(verbosity=2)
