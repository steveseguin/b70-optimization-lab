#!/usr/bin/env python3
"""CPU only. Run in a patched copy or set ARCANE_WINDOWS_PATCH to the external diff."""
import importlib.util
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
ARCANE = ROOT / "arcane"
RUNTIME = ARCANE / "include/runtime"
WINDOWS = sys.platform == "win32"


def compile_host(work, name, code, *flags, runtime=RUNTIME):
    src = work / (name + ".cpp")
    src.write_text(code, encoding="utf-8")
    exe = work / (name + (".exe" if WINDOWS else ""))
    if WINDOWS:
        command = ["icx", "/nologo", "/std:c++20", "/EHsc", "/W4", "/WX", "/I" + str(runtime),
                   "/Fe:" + str(exe), str(src)]
    else:
        command = [os.environ.get("CXX_HOST", "g++"), "-std=c++20", "-Wall", "-Wextra", "-Werror",
                   "-pthread", "-I", str(runtime), str(src), "-o", str(exe), *flags, "-ldl"]
    subprocess.run(command, cwd=work, check=True, timeout=90)
    return exe


class BuildTests(unittest.TestCase):
    def test_actual_translation_units(self):
        script = (ARCANE / "scripts/build.sh").read_text(encoding="utf-8")
        cmake = (ARCANE / "CMakeLists.txt").read_text(encoding="utf-8")
        ps = (ARCANE / "scripts/build_windows.ps1").read_text(encoding="utf-8")
        tus = script.split("\nTUS=(\n")[1].split("\n)")[0]
        rows = re.findall(r'\|\$HERE/([^|]+)\|\$OBJ_DIR/([^|]+)\.o\|', tus)
        sources = [src for src, obj in rows]
        self.assertEqual(len(set(sources)), 7)
        self.assertEqual(len(rows), 7)
        self.assertIn(("tools/b70_engine.cpp", "b70_engine_main"), rows)
        cm_sources = cmake.split("set(engine_sources")[1].split(")")[0]
        ps_sources = ps.split("$engineSources = @(")[1].split(")")[0]
        self.assertEqual(re.findall(r"^\s*([^\s#]+\.cpp)", cm_sources, re.M), sources)
        self.assertEqual(re.findall(r"^\s*'([^']+\.cpp)'", ps_sources, re.M), sources)
        self.assertIn("add_executable(b70_engine ${engine_sources})", cmake)
        self.assertIn("compile_commands.json", ps)
        self.assertIn("Compare-Object", ps)
        sidecar = re.search(r'TOK_SRC="\$HERE/(.+?)"', script)[1]
        self.assertIn("add_executable(arcane_tokenizer " + sidecar + ")", cmake)
        self.assertIn("$tokenizerSource = '" + sidecar + "'", ps)
        self.assertIn("arcane_tokenizer PRIVATE B70_SHARED_HOST_ONLY=1", cmake)

    def test_compile_and_device_link(self):
        cmake = (ARCANE / "CMakeLists.txt").read_text(encoding="utf-8")
        ps = (ARCANE / "scripts/build_windows.ps1").read_text(encoding="utf-8")
        for target in ("intel_gpu_bmg_g31", "intel_gpu_bmg_g21", "spir64"):
            self.assertIn(target, cmake)
            self.assertIn(target, ps)
        for flag in ("-fp-model=precise", "/fp:precise", "/clang:-ffp-contract=off",
                     "-foffload-fp32-prec-div", "-foffload-fp32-prec-sqrt", "-fsycl-targets=${B70_AOT_TARGET}"):
            self.assertIn(flag, cmake)
        self.assertIn("target_compile_options(b70_engine PRIVATE ${host_flags} ${sycl_flags})", cmake)
        self.assertIn("target_link_options(b70_engine PRIVATE ${sycl_flags} -fsycl-device-code-split=per_source", cmake)
        self.assertIn("-DB70_AOT_TARGET=$B70_AOT_TARGET", ps)

    def test_loader_without_device_init(self):
        # Interpose the Linux loader. No installed ZE SDK or GPU is needed.
        code = r"""
#include "ze_dyn_loader.hpp"
#include <cassert>
#include <cstring>
using Fn = int(*)(unsigned);
static_assert(!std::is_copy_constructible_v<b70::ZeDynLoader>);
#ifndef _WIN32
int handles = 0;
bool available = true;
int fake(unsigned x) { return x + 1; }
extern "C" void* __wrap_dlopen(const char* path, int) {
    assert(std::strcmp(path, "libze_loader.so.1") == 0);
    if (!available) return nullptr;
    ++handles;
    return &handles;
}
extern "C" void* __wrap_dlsym(void* h, const char* name) {
    assert(h == &handles && handles > 0);
    return std::strcmp(name, "zeInit") == 0 ? reinterpret_cast<void*>(&fake) : nullptr;
}
extern "C" int __wrap_dlclose(void* h) {
    assert(h == &handles && --handles == 0);
    return 0;
}
#endif
int main() {
    {
        const b70::ZeDynLoader lib;
        assert(lib && lib.symbol<Fn>("zeInit"));
        assert(!lib.symbol<Fn>(nullptr) && !lib.symbol<Fn>(""));
        assert(!lib.symbol<Fn>("arcane_no_such_export"));
#ifndef _WIN32
        assert(lib.symbol<Fn>("zeInit")(41) == 42);
#endif
    }
#ifndef _WIN32
    assert(handles == 0);
    available = false;
    const b70::ZeDynLoader missing;
    assert(!missing && !missing.symbol<Fn>("zeInit"));
#endif
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = compile_host(Path(tmp), "loader", code, "-Wl,--wrap=dlopen,--wrap=dlsym,--wrap=dlclose")
            subprocess.run([exe], check=True, timeout=10)


# Simulate immediate completion, a pending short read, EOF and I/O failure.
# Compile the real _WIN32 path on Linux instead of reimplementing its offset math.
WIN32 = r"""
#pragma once
#include <cassert>
#include <cstdlib>
#include <cstdint>
using DWORD = uint32_t;
using HANDLE = void*;
struct LARGE_INTEGER { int64_t QuadPart; };
struct OVERLAPPED { DWORD Offset, OffsetHigh; HANDLE hEvent; DWORD count; };
constexpr int TRUE=1, FALSE=0, GENERIC_READ=1, FILE_SHARE_READ=2, OPEN_EXISTING=3;
constexpr int PAGE_READONLY=4, FILE_MAP_READ=5, FILE_FLAG_OVERLAPPED=8, ERROR_IO_PENDING=997;
constexpr int FILE_FLAG_RANDOM_ACCESS=16, FILE_FLAG_SEQUENTIAL_SCAN=32, _O_BINARY=64;
constexpr HANDLE INVALID_HANDLE_VALUE=nullptr;
int file, mapping, event, modes=0, events=0, calls=0, scenario=0;
int _fileno(FILE* stream) { return stream == stdin ? 0 : 1; }
int _setmode(int fd, int mode) { assert(mode == _O_BINARY); modes |= 1 << fd; return 0; }
void* _aligned_malloc(size_t n, size_t a) { return std::aligned_alloc(a,n); }
void _aligned_free(void* p) { std::free(p); }
HANDLE CreateFileA(const char*,int,int,void*,int,DWORD flags,void*) {
    assert(flags & FILE_FLAG_OVERLAPPED);
    return &file;
}
bool GetFileSizeEx(HANDLE, LARGE_INTEGER* sz) { sz->QuadPart = 1LL << 40; return true; }
HANDLE CreateFileMappingA(HANDLE,void*,int,int,int,void*) { return &mapping; }
void* MapViewOfFile(HANDLE,int,int,int,int) { return &mapping; }
void UnmapViewOfFile(const void*) {}
HANDLE CreateEventW(void*,int manual,int initial,void*) {
    assert(manual && !initial && !events);
    ++events;
    return &event;
}
void CloseHandle(HANDLE h) { if (h == &event) --events; }
DWORD GetLastError() { return scenario == 1 ? 5 : ERROR_IO_PENDING; }
bool ReadFile(HANDLE h, void* dst, DWORD n, DWORD*, OVERLAPPED* op) {
    assert(h == &file && op->hEvent == &event && events == 1);
    ++calls;
    if (scenario == 1) return false;
    op->count = scenario == 2 ? 0 : (n > 2 ? 2 : n);
    uint64_t pos = (uint64_t(op->OffsetHigh) << 32) | op->Offset;
    for (DWORD i=0; i<op->count; ++i) static_cast<char*>(dst)[i] = char((pos+i) >> 32);
    return calls % 2 == 0;
}
bool GetOverlappedResult(HANDLE, OVERLAPPED* op, DWORD* got, int wait) {
    assert(wait && events == 1);
    *got = op->count;
    return scenario != 3;
}
"""

IO_CHECK = r"""
#include <cstdio>
#include "platform.hpp"
#include <cassert>
#include <cstring>
#include <thread>
int main(int argc, char** argv) {
    assert(b70::set_binary_stdio());
    b70::PageAlignedBuffer<unsigned> buf;
    buf.resize(3);
    assert(buf.data() && reinterpret_cast<uintptr_t>(buf.data()) % 4096 == 0);
    buf.reset();
#ifdef _WIN32
    for (uint64_t off : {0ULL, 0xffffffffULL, 0x100000000ULL, 0x12345678abcdef01ULL}) {
        const auto op = b70::MappedFile::read_position(off, nullptr);
        assert(((uint64_t(op.OffsetHigh) << 32) | op.Offset) == off);
    }
#endif
    assert(argc == 2);
    b70::MappedFile f(argv[1], true);
    char bytes[6]{};
    f.read_at(nullptr, 0, 0);
#ifdef SIMULATED_WIN32
    assert(modes == 3 && !events && !calls);
    f.read_at(bytes, 6, 0xfffffffeULL);
    assert(calls == 3 && !events && !std::memcmp(bytes, "\0\0\1\1\1\1", 6));
    for (scenario = 1; scenario <= 3; ++scenario) {
        try { f.read_at(bytes, 1, 42); assert(false); }
        catch (const std::runtime_error&) { assert(!events); }
    }
    const int before = calls;
    try { f.read_at(bytes, 2, UINT64_MAX); assert(false); }
    catch (const std::runtime_error&) { assert(calls == before && !events); }
#else
    auto check = [&](uint64_t off) {
        for (int i=0; i<64; ++i) {
            char block[6];
            f.read_at(block, sizeof(block), off);
            assert(!std::memcmp(f.data + off, block, sizeof(block)));
        }
    };
    std::thread a(check, 1), b(check, f.size-6);
    a.join();
    b.join();
    assert(std::fread(bytes, 1, 6, stdin) == 6);
    assert(std::fwrite(bytes, 1, 6, stdout) == 6);
#endif
}
"""


class PortTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.work = Path(tmp.name)
        cls.root = ROOT
        diff = os.environ.get("ARCANE_WINDOWS_PATCH")
        if diff:
            cls.root = cls.work / "copy"
            for path in (RUNTIME / "platform.hpp", RUNTIME / "tp_allreduce.hpp", RUNTIME / "tp_p2p_ink.hpp",
                         RUNTIME / "xe2_vmm_kv.hpp", ARCANE / "tools/b70_engine.cpp",
                         ARCANE / "tools/arcane_tokenizer.cpp", ROOT / "cli/b70_cli/hardware.py"):
                dest = cls.root / path.relative_to(ROOT)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
            subprocess.run(["patch", "-p1", "--batch", "--fuzz=0", "-i", str(Path(diff).resolve())],
                           cwd=cls.root, check=True, timeout=10)
        cls.runtime = cls.root / "arcane/include/runtime"
        if not diff and "set_binary_stdio(" not in (cls.runtime / "platform.hpp").read_text(encoding="utf-8"):
            raise unittest.SkipTest("SKIPPED Wave-17C integration. Set ARCANE_WINDOWS_PATCH or test the patched copy.")

    def test_offsets_and_binary_stdio(self):
        exe = compile_host(self.work, "native", IO_CHECK, runtime=self.runtime)
        fixture = self.work / "tiny.bin"
        raw = b"\x00\r\n\x1a\xff\n"
        fixture.write_bytes(raw * 3)
        source = os.environ.get("ARCANE_TEST_FILE", str(fixture))
        if "ARCANE_TEST_FILE" in os.environ:
            self.assertGreater(Path(source).stat().st_size, 2**32 + 6)
        self.assertEqual(subprocess.check_output([exe, source], input=raw, timeout=30), raw)
        if not WINDOWS:
            (self.work / "windows.h").write_text(WIN32, encoding="utf-8")
            (self.work / "io.h").write_text("", encoding="utf-8")
            exe = compile_host(self.work, "overlapped", IO_CHECK, "-D_WIN32", "-DSIMULATED_WIN32",
                               "-I", str(self.work), runtime=self.runtime)
            subprocess.run([exe, fixture], check=True, timeout=10)

    def test_integration(self):
        for name in ("b70_engine", "arcane_tokenizer"):
            text = (self.root / f"arcane/tools/{name}.cpp").read_text(encoding="utf-8")
            self.assertRegex(text, r"int main\([^)]*\)\s*\{\s*if \(!b70::set_binary_stdio\(\)\)")
        for name in ("tp_allreduce", "tp_p2p_ink", "xe2_vmm_kv"):
            text = (self.runtime / (name + ".hpp")).read_text(encoding="utf-8")
            self.assertIn('#include "ze_dyn_loader.hpp"', text)
            self.assertIn("ZeDynLoader", text)
            self.assertNotRegex(text, r"\b(?:dlopen|dlsym|dlclose)\(")

    def test_windows_inventory_without_sysfs(self):
        spec = importlib.util.spec_from_file_location("win_hw", self.root / "cli/b70_cli/hardware.py")
        hw = importlib.util.module_from_spec(spec)
        with mock.patch.dict(sys.modules, {"win_hw": hw, "fcntl": None, "msvcrt": mock.Mock()}), \
                mock.patch.object(sys, "platform", "win32"):
            spec.loader.exec_module(hw)
        ids = "PCI\\VEN_8086&DEV_E223&SUBSYS_1234\\1\nPCI\\VEN_1234&DEV_E223\\2\n"
        with mock.patch.object(subprocess, "check_output", return_value=ids):
            cards = hw.detect_intel_gpus(self.work, include_bars=True)
            self.assertEqual([(g.is_b70, g.full_bar) for g in cards], [(True, None)])
        with mock.patch.object(subprocess, "check_output", side_effect=OSError):
            self.assertEqual(hw.detect_intel_gpus(self.work), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
