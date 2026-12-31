#!/usr/bin/env python3
"""CPU-only loader regressions and checks of the actual build.sh cache helpers."""
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile
import unittest

ARCANE = Path(__file__).resolve().parents[1]
BUILD = (ARCANE / "scripts/build.sh").read_text()
DEP_PARSER = BUILD.split("\nDEP_PARSER='", 1)[1].split("\n'", 1)[0]


# Interpose only the test descriptor. Force a short read, EINTR, then a successful retry.
HOST = r"""
#include "safetensors.hpp"
#include <cassert>

static int test_fd = -1, calls = 0;
extern "C" ssize_t __real_pread(int, void*, size_t, off_t);
extern "C" ssize_t __wrap_pread(int fd, void* dst, size_t n, off_t off) {
    if (fd == test_fd) {
        ++calls;
        if (calls == 1) return __real_pread(fd, dst, 1, off);
        assert(off == 2 && n == 2);
        if (calls == 2) { errno = EINTR; return -1; }
    }
    return __real_pread(fd, dst, n, off);
}

int main(int, char** argv) try {
    const std::string mode = argv[1];
    if (mode == "gguf") {
        b70::GGUFFile file(argv[2]);
    } else if (mode == "ple") {
        b70::SafetensorsSet model(argv[2], argv[3]);
        int idx;
        uint64_t off;
        assert(model.ple_sharded.resolve_row(0, idx, off));
        assert(model.ple_sharded.file_paths.at(idx) == argv[4]);
        b70::MappedFile shard(model.ple_sharded.file_paths.at(idx));
        assert(off == shard.size - model.ple_sharded.row_bytes && std::memcmp(shard.data + off, "DATA", 4) == 0);
    } else if (mode == "resize") {
        b70::PageAlignedBuffer<uint32_t> buf;
        buf.resize(2);
        auto* old = buf.data();
        buf[0] = 123;
        for (size_t n : {(SIZE_MAX - 4095) / sizeof(uint32_t) + 1, SIZE_MAX / sizeof(uint32_t) + 1}) {
            try { buf.resize(n); assert(false); } catch (const std::bad_array_new_length&) {}
            assert(buf.data() == old && buf.count == 2 && buf[0] == 123);
        }
    } else if (mode == "read") {
        b70::MappedFile file(argv[2]);
        test_fd = file.fd;
        char bytes[3] = {};
        file.read_at(bytes, sizeof(bytes), 1);
        assert(calls == 3 && std::memcmp(bytes, "GUF", 3) == 0);
    } else if (mode == "json") {
        assert(b70::parse_json("4.0").as_int() == 4);
        assert(b70::parse_json("-9223372036854775808.0").as_int() == INT64_MIN);
        assert(b70::parse_json("9223372036854775807").as_int() == INT64_MAX);
        for (const char* token : {"1.5", "1e+", "1e999", "9223372036854775808.0", "-1e20"}) {
            try { b70::parse_json(token).as_int(); assert(false); } catch (const std::runtime_error&) {}
        }
        b70::JsonVal v;
        v.kind = b70::JsonVal::Double;
        for (double d : {std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
            v.d = d;
            try { v.as_int(); assert(false); } catch (const std::runtime_error&) {}
        }
    } else return 2;
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
"""


def gguf(arch="qwen35", interval=4, dtype=None, payload=b""):
    def string(s):
        return struct.pack("<Q", len(s)) + s.encode()

    header = (struct.pack("<4sIQQ", b"GGUF", 3, int(dtype is not None), 3)
              + string("general.architecture") + struct.pack("<I", 8) + string(arch)
              + string(arch + ".block_count") + struct.pack("<II", 4, 1)
              + string(arch + ".full_attention_interval") + struct.pack("<Iq", 11, interval))
    if dtype is not None:
        header += string("per_layer_token_embd.weight") + struct.pack("<IQQIQ", 2, 256, 1, dtype, 32)
    return header + bytes(-len(header) % 32) + (bytes(32) + payload if dtype is not None else b"")


class SafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory(prefix="arcane-safety-")
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        cls.src = cls.root / "host test.cpp"
        cls.src.write_text(HOST)
        cls.exe = cls.root / "host test"
        cls.dep = cls.root / "host.d"
        inc = ARCANE / "include"
        subprocess.run([os.environ.get("CXX_HOST", "g++"), "-std=c++20", "-DB70_SHARED_HOST_ONLY",
                        "-Wall", "-Wextra", "-Werror", f"-I{inc / 'runtime'}", f"-I{inc / 'loaders'}",
                        "-MMD", "-MQ", cls.exe, "-MF", cls.dep, cls.src, "-Wl,--wrap=pread", "-o", cls.exe],
                       check=True, timeout=120)

    def host(self, *args, error=None):
        run = subprocess.run([self.exe, *args], capture_output=True, text=True, timeout=10)
        self.assertEqual(run.returncode, 1 if error else 0, run.stderr)
        if error:
            self.assertIn(error, run.stderr)

    def test_real_mmd_output(self):
        deps = subprocess.check_output([sys.executable, "-c", DEP_PARSER, self.dep, self.exe, self.src],
                                       text=True).splitlines()
        self.assertIn(str(self.src), deps)
        self.assertIn(str(ARCANE / "include/loaders/gguf.hpp"), deps)

    def test_reject_bad_dependencies(self):
        dep = self.root / "bad.d"
        for rule in ("wrong.o: s.cpp", "t.o: s.cpp \\", "t.o: s.cpp \\\n", "t.o: header.hpp",
                     ": s.cpp", "t.o: header.hpp\nother.o: s.cpp", "t.o s.cpp"):
            with self.subTest(rule=rule):
                dep.write_text(rule)
                run = subprocess.run([sys.executable, "-c", DEP_PARSER, dep, "t.o", "s.cpp"])
                self.assertEqual(run.returncode, 1)

    def test_cache_publication(self):
        # Exercise the helpers in isolation with a stub compiler. Never execute the build or linker.
        helpers = BUILD[BUILD.index("obj_stamp() {"):BUILD.index("\nTUS=(")]
        subprocess.run(["bash", "-ec", helpers + r"""
            COMMON_FLAGS=() INCLUDE_FLAGS=() TOOLCHAIN_ID=test B70_REUSE_OBJ=1
            touch src.cpp
            icpx() { echo new > t.o.tmp; echo 't.o: src.cpp' > t.o.d.tmp; }
            (compile_one test src.cpp t.o test.log)
            test "$(cat test.log.rc)" = 0
            obj_is_fresh src.cpp t.o
            if TOOLCHAIN_ID=changed obj_is_fresh src.cpp t.o; then exit 1; fi
            : > t.o
            if obj_is_fresh src.cpp t.o; then exit 1; fi
            echo old > t.o
            echo 't.o: src.cpp' > t.o.d.tmp
            icpx() { echo partial > t.o.tmp; }
            (compile_one test src.cpp t.o test.log)
            test "$(cat test.log.rc)" != 0
            test "$(cat t.o)" = old
            test ! -e t.o.stamp
            icpx() { echo new > t.o.tmp; echo 't.o: src.cpp' > t.o.d.tmp; }
            obj_stamp() { echo partial; return 1; }
            (compile_one test src.cpp t.o test.log)
            test "$(cat test.log.rc)" != 0
            test ! -e t.o.stamp
        """], cwd=self.root, check=True)

    def test_gguf_runtime_layouts(self):
        path = self.root / "weights.gguf"
        for code in (1008, 1009, 1012, 1013, 1014, 1040, 1041, 1042):
            with self.subTest(code=code):
                path.write_bytes(gguf(dtype=code, payload=bytes(512)))
                self.host("gguf", path, error=f"Runtime-only GGUF tensor type {code}")

    def test_gguf_interval(self):
        path = self.root / "interval.gguf"
        for arch in ("qwen35", "qwen35moe", "qwen4exp", "llama"):
            with self.subTest(arch=arch):
                path.write_bytes(gguf(arch))
                self.host("gguf", path)
                path.write_bytes(gguf(arch, 0))
                self.host("gguf", path, error="full_attention_interval")

    def test_safetensors_interval_and_sibling_ple(self):
        first = self.root / "ple-00001-of-00002.gguf"
        second = self.root / "ple-00002-of-00002.gguf"
        first.write_bytes(gguf())
        second.write_bytes(gguf(dtype=30, payload=b"DATA" + bytes(508)))
        names = ["key_proj.weight", "ple_embedding.layer_multipliers",
                 "ple_embedding.ngram_heads_offsets", "ple_embedding.ngram_heads_vocab_sizes"]
        tensors = {"model.language_model.layers.0.ple." + name:
                   dict(dtype="I64", shape=[1], data_offsets=[8*i, 8*i+8]) for i, name in enumerate(names)}
        hdr = json.dumps(tensors).encode()
        (self.root / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + struct.pack("<4q", 1, 1, 0, 1))
        cfg = dict(num_hidden_layers=1, hidden_size=8, num_attention_heads=1, num_key_value_heads=1,
                   head_dim=8, vocab_size=2, split_ngram_parts=256, ngram_size=2, heads_per_ngram=1)
        for interval in (0, -1, 2**32 + 1, 4):
            with self.subTest(interval=interval):
                cfg["full_attention_interval"] = interval
                (self.root / "config.json").write_text(json.dumps(cfg))
                self.host("ple", self.root, first, second, error=None if interval == 4 else "full_attention_interval")

    def test_json_integer_conversion(self):
        self.host("json")

    def test_resize_overflow(self):
        self.host("resize")

    def test_retry_eintr_after_short_read(self):
        path = self.root / "read.gguf"
        path.write_bytes(gguf())
        self.host("read", path)

    def test_unified_engine_link_embeds_origin_rpath(self):
        """Wave GS: unified b70_engine embeds $ORIGIN/../lib RUNPATH matching arcane_ltx25 and arcane_minimax_h3."""
        marker = "Linking unified b70_engine ->"
        self.assertIn(marker, BUILD)
        unified_block = BUILD.split(marker, 1)[1].split("\nfi\n", 1)[0]
        self.assertIn("'-Wl,-rpath,$ORIGIN/../lib'", unified_block)
        # All 3 standalone/unified SYCL executables in build.sh share the same portable $ORIGIN/../lib RUNPATH.
        self.assertGreaterEqual(BUILD.count("'-Wl,-rpath,$ORIGIN/../lib'"), 3)


if __name__ == "__main__":
    unittest.main()
