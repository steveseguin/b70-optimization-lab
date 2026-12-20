#!/usr/bin/env python3
"""Issue #524: fail-closed LoopRes / Sabi-Noema refusal guard CPU & ASan/UBSan tests."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arcane_include import include_flags


CPP = r"""
#define B70_GGUF_METADATA_ONLY
#include "loopres_guard.hpp"
#include "muse_spec_policy.hpp"
#include <cassert>
#include <cstdio>
#include <string>

static bool refuses(const char* mode, const std::string& path) {
    try {
        if (std::string(mode) == "pre") b70::loopres_guard::check_path_pre_dispatch(path);
        else if (std::string(mode) == "st") b70::loopres_guard::check_safetensors_dir(path);
        else if (std::string(mode) == "hdr") b70::loopres_guard::check_gguf_header_file(path);
        else if (std::string(mode) == "gguf") {
            b70::GGUFFile g(path, b70::GGUFFile::SingleFileOnly{});
            b70::loopres_guard::check_gguf(g, path);
        } else return false;
        return false;
    } catch (const std::invalid_argument& e) {
        const std::string msg(e.what());
        assert(msg.find("LoopRes") != std::string::npos);
        assert(msg.find("#524") != std::string::npos);
        return true;
    }
}

int main(int argc, char** argv) {
    if (argc == 1) {
        // Smoke-check host-only default_muse_dflash_spec symbol.
        assert(b70::default_muse_dflash_spec(b70::QualityMode::Lossless) == 3);
        return 0;
    }
    if (argc != 4) return 2;
    const bool expect_refuse = std::string(argv[3]) == "refuse";
    const bool got_refuse = refuses(argv[1], argv[2]);
    if (got_refuse != expect_refuse) {
        std::fprintf(stderr, "MISMATCH mode=%s path=%s expected=%d got=%d\n",
                     argv[1], argv[2], int(expect_refuse), int(got_refuse));
        return 1;
    }
    return 0;
}
"""


def gstr(s: str) -> bytes:
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def write_gguf(path: Path, kv: list[tuple[str, int, bytes]], tensors: list[str]) -> Path:
    body = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(kv)))
    for k, t, v in kv:
        body += gstr(k) + struct.pack("<I", t) + v
    offset = 0
    for name in tensors:
        body += gstr(name) + struct.pack("<IQIQ", 1, 4, 0, offset)
        offset += 32
    pad = (-len(body)) % 32
    body += bytes(pad + offset)
    path.write_bytes(bytes(body))
    return path


class LoopResRefusalTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        cls.exe = cls.root / "loopres_guard_test"
        env = os.environ.copy()
        cxx = env.get("CXX_HOST", "g++")
        subprocess.run(
            [cxx, "-std=c++20", "-O2", "-Wall", "-Wextra", "-Werror",
             "-fsanitize=address,undefined", "-fno-sanitize-recover=all",
             "-DB70_SHARED_HOST_ONLY", *include_flags(), "-x", "c++", "-", "-o", str(cls.exe)],
            input=CPP, text=True, check=True,
        )

    def run_case(self, mode: str, path: Path, expect: str, cwd: Path | None = None):
        env = os.environ.copy()
        env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
        env.pop("B70_MUSE_DEPTH_ADAPT", None)
        env.pop("B70_MUSE_BAL_SPEC", None)
        p = subprocess.run([str(self.exe), mode, str(path), expect],
                           capture_output=True, text=True, timeout=10, env=env, cwd=cwd)
        self.assertEqual(p.returncode, 0, f"{mode} {path} {expect}: {p.stderr}")

    def test_host_policy_symbol(self):
        env = os.environ.copy()
        env.setdefault("ASAN_OPTIONS", "detect_leaks=0")
        env.pop("B70_MUSE_DEPTH_ADAPT", None)
        env.pop("B70_MUSE_BAL_SPEC", None)
        p = subprocess.run([str(self.exe)], capture_output=True, text=True, timeout=10, env=env)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_missing_fake_path_allowed(self):
        self.run_case("pre", self.root / "does_not_exist_fake.gguf", "allow")

    def test_clean_gguf_negative_controls(self):
        for arch in ("qwen35", "qwen4exp", "muse-glimmer"):
            p = write_gguf(
                self.root / f"clean_{arch}.gguf",
                [("general.architecture", 8, gstr(arch)),
                 ("general.name", 8, gstr(f"Clean-{arch}-27B"))],
                ["token_embd.weight", "blk.0.attn_q.weight"],
            )
            self.run_case("pre", p, "allow")
            self.run_case("hdr", p, "allow")
            self.run_case("gguf", p, "allow")

    def test_gguf_metadata_and_name_and_tensor_refused(self):
        cases = [
            ("meta_key", [("general.architecture", 8, gstr("qwen35")),
                          ("qwen35.loopres.num_passes", 4, struct.pack("<I", 2))],
             ["token_embd.weight"]),
            ("general_name", [("general.architecture", 8, gstr("qwen35")),
                              ("general.name", 8, gstr("Sabi-Noema-1.5-27B"))],
             ["token_embd.weight"]),
            ("tensor_name", [("general.architecture", 8, gstr("qwen35")),
                             ("general.name", 8, gstr("Custom-27B"))],
             ["token_embd.weight", "loopres_adapter.proj.weight"]),
            ("arch_name", [("general.architecture", 8, gstr("qwen35_loopres")),
                           ("general.name", 8, gstr("Custom-27B"))],
             ["token_embd.weight"]),
            ("array_skip_then_key", [("general.architecture", 8, gstr("qwen35")),
                                     ("tokenizer.ggml.tokens", 9, struct.pack("<IQ", 8, 2) + gstr("a") + gstr("b")),
                                     ("qwen35.num_loop_passes", 4, struct.pack("<I", 2))],
             ["token_embd.weight"]),
        ]
        for label, kv, tensors in cases:
            with self.subTest(label=label):
                p = write_gguf(self.root / f"bad_{label}.gguf", kv, tensors)
                self.run_case("pre", p, "refuse")
                self.run_case("hdr", p, "refuse")
                self.run_case("gguf", p, "refuse")

    def test_sibling_adapter_dir_refused(self):
        d = self.root / "gguf_with_adapter"
        d.mkdir()
        (d / "loopres_adapter").mkdir()
        p = write_gguf(d / "model.gguf", [("general.architecture", 8, gstr("qwen35"))], ["token_embd.weight"])
        self.run_case("pre", p, "refuse")
        self.run_case("gguf", p, "refuse")
        # Bare relative filename in CWD must also detect ./loopres_adapter.
        self.run_case("pre", Path("model.gguf"), "refuse", cwd=d)
        self.run_case("hdr", Path("model.gguf"), "refuse", cwd=d)

    def test_native_inkling2_allowed(self):
        # Put inkling2.num_loops before general.architecture to verify order independence.
        p = write_gguf(
            self.root / "clean_inkling2.gguf",
            [("inkling2.num_loops", 4, struct.pack("<I", 2)),
             ("general.architecture", 8, gstr("inkling2")),
             ("general.name", 8, gstr("Inkling-2-Mini"))],
            ["token_embd.weight", "loop_res_query.weight", "loop_kv_res_query.weight"],
        )
        self.run_case("pre", p, "allow")
        self.run_case("hdr", p, "allow")
        self.run_case("gguf", p, "allow")

        real = Path("/mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF/Inkling-2-Mini-UD-IQ4_XS.gguf")
        if real.exists():
            self.run_case("pre", real, "allow")
            self.run_case("hdr", real, "allow")

    def test_deeply_nested_gguf_array_safe(self):
        nested = struct.pack("<IQ", 4, 0)
        for _ in range(12):
            nested = struct.pack("<IQ", 9, 1) + nested
        p = write_gguf(
            self.root / "nested_array.gguf",
            [("general.architecture", 8, gstr("qwen35")),
             ("evil.nested", 9, nested)],
            ["token_embd.weight"],
        )
        self.run_case("pre", p, "allow")
        self.run_case("hdr", p, "allow")

    def test_safetensors_dir_refused_and_clean_allowed(self):
        clean = self.root / "st_clean"
        clean.mkdir()
        (clean / "config.json").write_text(json.dumps({"model_type": "qwen4_moe", "num_hidden_layers": 40}))
        self.run_case("pre", clean, "allow")
        self.run_case("st", clean, "allow")

        for label, cfg in (
            ("cfg_loopres", {"model_type": "qwen3_5", "loopres": {"start": 16, "end": 48}}),
            ("cfg_noema", {"model_type": "qwen3_5", "_name_or_path": "sabicap/sabi-noema-1.5"}),
            ("cfg_passes", {"model_type": "qwen3_5", "num_loop_passes": 2}),
        ):
            d = self.root / f"st_{label}"
            d.mkdir()
            (d / "config.json").write_text(json.dumps(cfg))
            self.run_case("pre", d, "refuse")
            self.run_case("st", d, "refuse")

        ad = self.root / "st_adapter_dir"
        ad.mkdir()
        (ad / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
        (ad / "loopres_adapter").mkdir()
        self.run_case("pre", ad, "refuse")
        self.run_case("st", ad, "refuse")


if __name__ == "__main__":
    unittest.main()
