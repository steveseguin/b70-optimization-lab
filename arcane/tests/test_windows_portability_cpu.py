#!/usr/bin/env python3
"""Host-only checks for the integrated Windows build, loader, I/O and inventory."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
ARCANE = ROOT / "arcane"
INSTALLER = ARCANE / "windows/installer"
RUNTIME = ARCANE / "include/runtime"
LOADERS = ARCANE / "include/loaders"
WINDOWS = sys.platform == "win32"


def compile_host(work, name, code, *flags):
    src = work / (name + ".cpp")
    src.write_text(code, encoding="utf-8")
    exe = work / (name + (".exe" if WINDOWS else ""))
    if WINDOWS:
        command = ["icx", "/nologo", "/std:c++20", "/EHsc", "/W4", "/WX", "/D_CRT_SECURE_NO_WARNINGS", "/I" + str(RUNTIME),
                   "/I" + str(LOADERS), "/Fe:" + str(exe), str(src)]
    else:
        command = [os.environ.get("CXX_HOST", "g++"), "-std=c++20", "-O2", "-ffp-contract=off", "-Wall", "-Wextra", "-Werror",
                   "-pthread", "-I", str(RUNTIME), "-I", str(LOADERS), str(src), "-o", str(exe), *flags, "-ldl"]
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
        self.assertEqual(len(set(sources)), 9)
        self.assertEqual(len(rows), 9)
        self.assertIn(("tools/b70_engine.cpp", "b70_engine_main"), rows)
        cm_sources = cmake.split("set(engine_sources")[1].split(")")[0]
        ps_sources = ps.split("$engineSources = @(")[1].split(")")[0]
        self.assertEqual(re.findall(r"^\s*([^\s#]+\.cpp)", cm_sources, re.M), sources)
        self.assertEqual(re.findall(r"^\s*'([^']+\.cpp)'", ps_sources, re.M), sources)
        self.assertIn("add_executable(b70_engine ${engine_sources})", cmake)
        self.assertIn("set_target_properties(b70_engine PROPERTIES OUTPUT_NAME arcane)", cmake)
        self.assertIn("-E create_hardlink", cmake)
        self.assertIn("$<TARGET_FILE_DIR:b70_engine>/b70_engine.exe", cmake)
        for name in ("arcane.exe", "b70_engine.exe"):
            self.assertIn(f"'{name}'", ps)
        self.assertIn("compile_commands.json", ps)
        self.assertIn("Compare-Object", ps)
        sidecar = re.search(r'TOK_SRC="\$HERE/(.+?)"', script)[1]
        self.assertIn("add_executable(arcane_tokenizer " + sidecar + ")", cmake)
        self.assertIn("$tokenizerSource = '" + sidecar + "'", ps)
        self.assertIn("arcane_tokenizer PRIVATE B70_SHARED_HOST_ONLY=1", cmake)

    def test_xe_lpg_translation_units(self):
        cmake = (ARCANE / "CMakeLists.txt").read_text(encoding="utf-8")
        ps = (ARCANE / "scripts/build_windows.ps1").read_text(encoding="utf-8")
        expected = ["src/models/other_models_tu.cpp", "src/models/lfm3_tu.cpp",
                    "src/models/muse_tu.cpp", "tools/b70_engine.cpp"]
        lpg = cmake.split("if(B70_XE_LPG)", 1)[1].split("add_executable(b70_engine", 1)[0]
        self.assertIn('B70_AOT_TARGET STREQUAL "spir64"', lpg)
        self.assertEqual(re.search(r"set\(engine_sources\s+([^)]+)\)", lpg)[1].split(), expected)
        self.assertIn("$activeEngineSources = $engineSources", ps)
        selected = re.search(r"if\s*\(\$XeLpg\)\s*\{\s*\$activeEngineSources\s*=\s*@\(([^)]+)\)", ps)
        self.assertIsNotNone(selected)
        self.assertEqual(re.findall(r"""['"]([^'"]+\.cpp)['"]""", selected[1].replace("\\", "/")), expected)
        self.assertIn("$activeEngineSources + $tokenizerSource", ps)
        self.assertIn("-DB70_XE_LPG=$($XeLpg.IsPresent)", ps)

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
        self.assertIn("target_link_options(b70_engine PRIVATE ${sycl_flags} -fsycl-device-code-split=${device_split}", cmake)
        self.assertIn("set(device_split per_source)", cmake)
        win_xe2 = cmake.split("if(WIN32 AND NOT B70_XE_LPG)")[1].split("endif()")[0]
        self.assertRegex(cmake, r"if\(WIN32\)\s*(?:#[^\n]*\s*)*set\(device_split per_kernel\)")
        self.assertIn("target_link_libraries(b70_engine PRIVATE clang_rt.builtins-x86_64)", win_xe2)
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


class XeLpgTests(unittest.TestCase):
    @staticmethod
    def preprocess(path, *, windows=True):
        # Evaluate real platform guards without a oneAPI SDK. Keep active include
        # names as ordinary text so the test also detects Xe2-only headers.
        source = (ARCANE / path).read_text(encoding="utf-8").replace("#pragma once", "")
        source = re.sub(r"(?m)^[ \t]*#\s*include\s+", "included ", source)
        platform = "_WIN32" if windows else "__linux__"
        defines = f"#undef _WIN32\n#undef __linux__\n#define {platform} 1\n#define B70_XE_LPG 1\n"
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "guards.cpp"
            src.write_text(defines + source, encoding="utf-8")
            cmd = (["icx", "/nologo", "/EP", "/utf-8"] if WINDOWS
                   else [os.environ.get("CXX_HOST", "g++"), "-E", "-P"])
            return subprocess.check_output([*cmd, src], cwd=tmp, timeout=30, encoding="utf-8")

    def test_vision_handoff(self):
        for windows in (True, False):
            with self.subTest(windows=windows):
                cli = self.preprocess("tools/b70_engine.cpp", windows=windows)
                factory = self.preprocess("src/models/lfm3_tu.cpp", windows=windows)
                self.assertRegex(cli, r"\b_putenv_s\(" if windows else r"\bsetenv\(")
                self.assertIn("_putenv_s(" if windows else "unsetenv(", factory)
                self.assertRegex(cli, r'detected_arch\s*!=\s*"lfm2"\s*\)\s*\{[^}]*--vision')
                handoff = cli.split("struct VisionPath", 1)[1].split("UniversalEngine eng", 1)[0]
                self.assertIn('"B70_LFM_VISION_PATH"', handoff)
                self.assertIn('"lfm2"', handoff)
                self.assertRegex(handoff, r"set_env_var\(\s*handoff\.key,\s*vision_path\.c_str\(\)")
                self.assertIn('getenv("B70_LFM_VISION_PATH")', factory)
                self.assertIn("attach_vision(", factory)
                gemma = self.preprocess("src/models/other_models_tu.cpp", windows=windows)
                self.assertIn('detected_arch != "gemma4" && detected_arch != "lfm2"', cli)
                self.assertIn('"B70_GEMMA4_VISION_PATH"', handoff)
                self.assertIn('getenv("B70_GEMMA4_VISION_PATH")', gemma)
                self.assertIn("attach_vision(", gemma)

    def test_simd_graphs(self):
        engine = self.preprocess("src/engine.hpp")
        targets = engine.split("check_xe_lpg_target(", 1)[1].split("}", 1)[0]
        for arch in ("gemma4", "lfm2", "muse-glimmer"):
            self.assertIn(f'"{arch}"', targets)
        for arch in ("lfm2moe", "lfm3", "qwen4exp"):
            self.assertNotIn(f'"{arch}"', targets)
        self.assertIn("make_gemma4_graph(", engine)
        self.assertIn("make_muse_glimmer_graph(", engine)
        self.assertIn("cfg.expert_count > 0", engine)
        self.assertIn("make_lfm3_graph(", self.preprocess("src/models/other_models_tu.cpp"))
        gemma = self.preprocess("src/models/gemma4_graph.hpp")
        self.assertLess(gemma.index("cfg(checked_xe_lpg_config("), gemma.index("dev(open_devices("))
        self.assertLess(gemma.index("forward_multimodal("), gemma.index("hc_glue::prefill("))
        self.assertLess(gemma.index("Incomplete Gemma4 image span"), gemma.index("run_layers<true>"))
        self.assertRegex(gemma, r"supports_mtp\(\)\s*const\s*override\s*\{\s*return false;")
        for required in ("gemma4_vision.hpp", "picture_swa", "return bool(vision_)", "if (has_ple) throw"):
            self.assertIn(required, gemma)
        for forbidden in ("gemma4_mtp.hpp", "xe2_gemma4_moe_esimd.hpp",
                          "xe2_q8p_dpas_m8.hpp", "xe2_f32_smalln.hpp", "Gemma4Mtp",
                          "launch_moe_ffn", "launch_moe_route"):
            self.assertNotIn(forbidden, gemma)
        lfm = self.preprocess("src/models/lfm3_graph.hpp")
        self.assertRegex(lfm, r'cfg\.arch\s*!=\s*"lfm2"\s*\|\|\s*cfg\.expert_count')
        for graph in (gemma, lfm):
            self.assertNotRegex(graph, r"repack_(?:q8_0|kquant)_dev_weight\(")
        vision = self.preprocess("src/models/lfm3_vision.hpp")
        self.assertNotIn("xe2_vit_ops.hpp", vision)
        self.assertNotIn("vit_xe2::", vision)
        self.assertIn("detail::Gemm", vision)
        self.assertIn("detail::Attention", vision)

    def test_xe_lpg_gemma_policy(self):
        source = ARCANE / "tests/test_xe_lpg_gemma_policy.cpp"
        with tempfile.TemporaryDirectory() as tmp:
            compile_host(Path(tmp), "gemma_policy", f'#include "{source.as_posix()}"\n')

    def test_gemma4_preflight_and_ple(self):
        # Exercise the actual graph helpers and GGUF directory without a SYCL context.
        graph = (ARCANE / "src/models/gemma4_graph.hpp").read_text(encoding="utf-8")
        code = r"""
#define B70_SHARED_HOST_ONLY 1
#define B70_XE_LPG 1
#include "gguf.hpp"
#include "../kernels/dpas/xe2_gemv.hpp"
#include <cassert>
using namespace b70;
"""
        for name in ("check_xe_lpg_weight_type", "checked_xe_lpg_config", "decode_ple_row"):
            method = re.search(rf"^    static [^\n]*\b{name}\(.*?^    \}}", graph, re.M | re.S)
            self.assertIsNotNone(method, name)
            code += method[0] + "\n"
        code += r"""
int main(int argc, char** argv) {
    assert(argc == 2);
    GGUFFile g(argv[1], GGUFFile::SingleFileOnly{});
    g.cfg.arch = "gemma4";
    g.cfg.vocab_size = 262144;
    g.cfg.n_layers = 2;
    g.cfg.shared_kv_layers = 1;
    g.cfg.n_embd_per_layer = 256;
    auto reject = [&](std::vector<int> cards, int slots, const std::string& reason) {
        try { checked_xe_lpg_config(g, cards, slots); assert(false); }
        catch (const std::invalid_argument& e) {
            assert(std::string(e.what()).find(reason) != std::string::npos);
        }
    };
    // No tensors exist yet. Invalid configs must fail before even the first lookup.
    reject({}, 1, "single-GPU");
    reject({0, 1}, 1, "single-GPU");
    reject({0}, 0, "single-GPU");
    reject({0}, 2, "single-GPU");
    g.cfg.arch = "llama";
    reject({0}, 1, "single-GPU");
    g.cfg.arch = "gemma4";
    g.cfg.expert_count = 128;
    reject({0}, 1, "single-GPU");
    g.cfg.expert_count = 0;
    for (auto name : {"token_embd.weight", "output.weight", "per_layer_token_embd.weight",
                      "per_layer_model_proj.weight", "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                      "blk.0.attn_v.weight", "blk.0.attn_output.weight", "blk.0.ffn_gate.weight",
                      "blk.0.ffn_up.weight", "blk.0.ffn_down.weight", "blk.0.inp_gate.weight", "blk.0.proj.weight",
                      "blk.1.attn_q.weight", "blk.1.attn_output.weight", "blk.1.ffn_gate.weight", "blk.1.ffn_up.weight",
                      "blk.1.ffn_down.weight", "blk.1.inp_gate.weight", "blk.1.proj.weight"}) {
        auto& ti = g.tensors[name];
        ti.name = name;
        ti.type = GGML_Q8_0;
    }
    checked_xe_lpg_config(g, {0}, 1);
    for (auto& [name, ti] : g.tensors) {
        ti.type = GGML_Q8_0_P;
        reject({0}, 1, name);
        ti.type = GGML_Q6_K_P;
        reject({0}, 1, "Q6_K_P");
        ti.type = GGML_Q8_0;
    }
    g.tensors.erase("output.weight");  // tied head
    g.tensors.erase("blk.0.attn_v.weight");  // K also supplies V
    g.tensors.at("token_embd.weight").type = GGML_IQ3_S;
    reject({0}, 1, "IQ3_S");  // legal embedding lookup, unsupported as an Xe-LPG projection
    uint8_t row[256 * sizeof(float)]{};
    float out[256]{};
    for (auto type : {GGML_F32, GGML_F16, GGML_BF16, GGML_Q8_0, GGML_Q4_0, GGML_Q5_0,
                      GGML_Q2_K, GGML_Q3_K, GGML_Q4_K, GGML_Q5_K, GGML_Q6_K,
                      GGML_IQ4_NL, GGML_IQ4_XS, GGML_MXFP4}) {
        g.tensors.at("token_embd.weight").type = type;
        checked_xe_lpg_config(g, {0}, 1);
        assert(is_embed_lookup_supported(type));
        decode_ple_row(type, row, out, 256);
    }
    // Two Q5_0 blocks, scale 1, high bits at opposite ends of each block.
    row[1] = row[23] = 0x3c;
    row[2] = 1;
    row[27] = 0x80;
    decode_ple_row(GGML_Q5_0, row, out, 64);
    for (int i = 0; i < 64; ++i) assert(out[i] == (i == 0 || i == 63 ? 0.f : -16.f));
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            header = work / "empty.gguf"
            header.write_bytes(b"GGUF\x03" + bytes(27))
            exe = compile_host(work, "gemma4_preflight", code)
            subprocess.run([exe, header], check=True, timeout=10)

    def test_xe_lpg_docs(self):
        for name in ("windows-port-and-validation-plan.md", "intel-gpu-support-matrix.md"):
            doc = (ROOT / "docs" / name).read_text(encoding="utf-8")
            for term in ("-XeLpg", "#385", "gemma4", "E4B", "12B", "--slots 1", "MoE", "MTP",
                         "F32", "F16", "BF16", "Q8_0", "Q4_0", "Q5_0", "Q4_K", "Q5_K", "Q6_K", "#417", "lfm2",
                         "LFM2-VL-1.6B-Q8_0.gguf", "mmproj-LFM2-VL-1.6B-F16.gguf", "--serve --vision",
                         "@@CAP", "vision=1", "SIMT", "lfm2moe", "lfm3", "NVFP4"):
                with self.subTest(document=name, term=term):
                    self.assertIn(term, doc)
            for command in "IFR":
                self.assertRegex(doc, rf"`{command}[` ]")


class InstallerPathTests(unittest.TestCase):
    def test_path_ownership_and_smoke_coverage(self):
        helper = (INSTALLER / "SetupHelper.cs").read_text(encoding="utf-8")
        method = helper.split("static void SetPath(")[1].split("\n    }")[0]
        enable, disable = method.split("else if (!enable && owned != 0)")
        for check in ("RegistryValueOptions.DoNotExpandEnvironmentNames", 'env.GetValueKind("Path")',
                      "parts.FindLastIndex(SameFolder)", "enable && index < 0",
                      'state.SetValue("PathOwned", raw == null ? 2 : 1)',
                      'state.SetValue("PathAddedEntry", Folder, RegistryValueKind.String)'):
            self.assertIn(check, enable)
        self.assertNotIn("SameFolder", disable)
        self.assertIn('state.GetValue("PathAddedEntry", Folder) as string ?? Folder', disable)
        self.assertIn("string.Equals(parts[i], added, StringComparison.Ordinal)", disable)
        remove, cleanup = disable.split("if (matches.Count == 1) {")[1].split("}", 1)
        self.assertIn("parts.RemoveAt(matches[0])", remove)
        self.assertIn('if (owned == 2 && parts.Count == 0) env.DeleteValue("Path")', remove)
        self.assertIn('env.SetValue("Path", string.Join(";", parts), kind)', remove)
        for key in ("PathOwned", "PathAddedEntry"):
            self.assertIn(f'state.DeleteValue("{key}", false)', cleanup)

        smoke = (INSTALLER / "test.ps1").read_text(encoding="utf-8")
        for check in ("foreach ($action in 'preferences-off','uninstall')", "foreach ($case in $pathCases)",
                      "-Name PathEnabled -Value 0", 'Invoke-SetupTest "$dest\\Uninstall.exe"',
                      "DoNotExpandEnvironmentNames", "GetValueKind('Path')", "$dest.ToLowerInvariant()",
                      "%ARCANE_SMOKE_ROOT%\\Arcane", "%USERPROFILE%", "$longPath.Length -le 2048",
                      'Edited="$plain;$dest;$aliasEntry"', 'Edited="$plain;$aliasEntry"',
                      'Edited="$plain;$lower"', 'Edited="$plain;$dest;$dest"'):
            self.assertIn(check, smoke)
        self.assertEqual(smoke.count("Assert-TestPath $case.Expected"), 2)

    def test_path_removal(self):
        local = r"C:\Users\Test\AppData\Local"
        folder = local + r"\Programs\Arcane"
        alias = r"%LOCALAPPDATA%\Programs\Arcane"

        def set_path(raw, state, enable):
            parts = (raw or "").split(";")
            if enable:
                expanded = (part.strip().strip('"').replace("%LOCALAPPDATA%", local).rstrip("\\") for part in parts)
                if any(path.casefold() == folder.casefold() for path in expanded):
                    return raw
                state.update(PathOwned=2 if raw is None else 1, PathAddedEntry=folder)
                return raw + ";" + folder if raw else folder
            owned = state.pop("PathOwned", 0)
            added = state.pop("PathAddedEntry", folder)
            if owned and parts.count(added) == 1:
                parts.remove(added)
                return None if owned == 2 and not parts else ";".join(parts)
            return raw

        plain = r"C:\first;;C:\last"
        long_path = r"%USERPROFILE%\bin;" + r"C:\example\path;" * 160 + r"C:\other"
        self.assertGreater(len(long_path), 2048)
        initial = f"{plain};{folder}"
        preexisting = f"{plain};{alias}"
        changed = f"{plain};{folder.lower()}"
        duplicate = f"{initial};{folder}"
        cases = [
            ("normal", plain, None, plain),
            ("pre-existing alias", preexisting, None, preexisting),
            ("alias appended", plain, f"{initial};{alias}", preexisting),
            ("alias substituted", plain, preexisting, preexisting),
            ("case changed", plain, changed, changed),
            ("exact duplicates", plain, duplicate, duplicate),
            ("long PATH", long_path, fr"{long_path};{folder};C:\new", fr"{long_path};C:\new"),
        ]
        smoke = (INSTALLER / "test.ps1").read_text(encoding="utf-8")
        for name, before, edited, expected in cases:
            self.assertIn(f"Name='{name}'", smoke)
            for action in ("preferences-off", "uninstall"):
                with self.subTest(case=name, action=action):
                    state = {}
                    installed = set_path(before, state, True)
                    if name == "pre-existing alias":
                        self.assertEqual(installed, before)
                        self.assertEqual(state, {})
                    else:
                        self.assertEqual(installed, f"{before};{folder}")
                        self.assertEqual(state, {"PathOwned": 1, "PathAddedEntry": folder})
                    current = installed if edited is None else edited
                    if action == "preferences-off":
                        current = set_path(current, state, False)
                        self.assertEqual(current, expected)
                        self.assertEqual(state, {})
                    self.assertEqual(set_path(current, state, False), expected)
                    self.assertEqual(state, {})
        # Legacy installs have only PathOwned. Distinguish an absent PATH from an empty one.
        for before in (None, ""):
            state = {}
            installed = set_path(before, state, True)
            del state["PathAddedEntry"]
            self.assertEqual(set_path(installed, state, False), before)


class PackagingTests(unittest.TestCase):
    def test_windows_build_provenance(self):
        build = (ARCANE / "scripts/build_windows.ps1").read_text(encoding="utf-8")
        package = (INSTALLER / "build.ps1").read_text(encoding="utf-8")
        writer = build.split('throw "Empty executable $output"')[1].split("if ($StageRuntime)")[0]
        self.assertIn("if (!$TokenizerOnly) {", writer)
        for field in ("aot_target = $B70_AOT_TARGET", "xe_lpg = [bool]$XeLpg.IsPresent",
                      "gemma4uv = $true", "muse_glimmer = $true",
                      "arcane_exe_sha256 = $exeHash", "ConvertTo-Json | Set-Content",
                      "Join-Path $BuildDir 'arcane-build-provenance.json'"):
            self.assertIn(field, writer)
        installer = (INSTALLER / "Arcane.nsi").read_text(encoding="utf-8")
        self.assertIn(r'File "${BIN}\arcane-build-provenance.json"', installer)
        self.assertEqual(installer.count(r'Delete "$INSTDIR\arcane-build-provenance.json"'), 2)
        gate, compiler = package.split("& $csc ")
        hash_command = r'$exeHash = (Get-FileHash -Algorithm SHA256 -LiteralPath "{}\arcane.exe").Hash.ToLowerInvariant()'
        self.assertIn(hash_command.format("$BuildDir"), writer)
        self.assertIn(hash_command.format("$Bin"), gate)
        for check in ("$ErrorActionPreference = 'Stop'", "Join-Path $Bin 'arcane-build-provenance.json'",
                      "if (Test-Path -LiteralPath $provPath)", "Get-Content -Raw -LiteralPath $provPath",
                      "ConvertFrom-Json", "$prov.xe_lpg -isnot [bool]",
                      "$hashMatches = $prov.arcane_exe_sha256 -ceq $exeHash", "Join-Path $Bin 'CMakeCache.txt'",
                      "if ($Target -eq 'b70' -and (Test-Path -LiteralPath $cache))",
                      "--help", "'Xe-LPG SIMD'", "$help[0] -notmatch $signature",
                      "Verified target=$Target arcane.exe sha256=$exeHash"):
            self.assertIn(check, gate)
        self.assertRegex(gate, r"elseif \(\$Target -eq 'b70'\) \{\s*throw ")
        for condition in ("targetMatches", "hashMatches"):
            self.assertRegex(gate, rf"if \(!\${condition}\) \{{\s*throw ")
        self.assertIn("& $MakeNSIS ", compiler)
        self.assertIn("Get-FileHash -LiteralPath $setup", compiler)

    def test_windows_provenance_matrix(self):
        # Exercise the predicates from the installer without a Windows toolchain.
        package = (INSTALLER / "build.ps1").read_text(encoding="utf-8")
        gate = package.split("$targetMatches = if ($Target -eq 'b70')")[1].split("$help =")[0]
        target_checks = re.findall(r"\$prov\.aot_target -ceq '([^']+)' -and \$prov\.xe_lpg -eq \$(true|false)", gate)
        self.assertEqual(target_checks, [("intel_gpu_bmg_g31", "false"), ("spir64", "true")])
        targets = dict(zip(("b70", "xe-lpg"), target_checks))
        require, reject = re.findall(r"-Pattern '([^']+)'", gate)
        self.assertEqual(require, "^B70_AOT_TARGET:STRING=intel_gpu_bmg_g31$")
        self.assertEqual(reject, "^B70_XE_LPG:BOOL=(ON|TRUE|1)$")

        def accepts(target, prov, exe, cache):
            if prov is None:
                return target == "xe-lpg"
            aot, xe = targets[target]
            if (prov["aot_target"] != aot or prov["xe_lpg"] is not (xe == "true") or
                    prov["arcane_exe_sha256"] != hashlib.sha256(exe).hexdigest()):
                return False
            if target == "b70" and cache is not None:
                return bool(re.search(require, cache, re.M) and not re.search(reject, cache, re.M | re.I))
            return True

        exe = b"fixture arcane.exe"
        g31 = dict(aot_target="intel_gpu_bmg_g31", xe_lpg=False, arcane_exe_sha256=hashlib.sha256(exe).hexdigest())
        g21 = dict(g31, aot_target="intel_gpu_bmg_g21")
        spir = dict(g31, aot_target="spir64")
        xe = dict(spir, xe_lpg=True)
        cache = "B70_AOT_TARGET:STRING=intel_gpu_bmg_g31\nB70_XE_LPG:BOOL=OFF\n"
        cases = [
            ("valid G31", "b70", g31, exe, cache, True),
            ("G21", "b70", g21, exe, None, False),
            ("spir64", "b70", spir, exe, None, False),
            ("cacheless missing provenance", "b70", None, exe, None, False),
            ("swapped executable", "b70", g31, b"another arcane.exe", cache, False),
            ("mismatched cache", "b70", g31, exe, cache.replace("g31", "g21"), False),
            ("valid Xe-LPG", "xe-lpg", xe, exe, None, True),
            ("mismatched Xe-LPG provenance", "xe-lpg", spir, exe, None, False),
        ]
        for name, target, prov, binary, cmake, expected in cases:
            with self.subTest(case=name):
                self.assertEqual(accepts(target, prov, binary, cmake), expected)
        for enabled in ("ON", "TRUE", "1"):
            self.assertFalse(accepts("b70", g31, exe, cache.replace("OFF", enabled)))

    def test_release_server_files(self):
        script = (ARCANE / "scripts/make-release.sh").read_text(encoding="utf-8")
        staging, verify = script.split('UNP="$VDIR/$PKG"')
        self.assertIn('mkdir -p "$STAGE/serve/examples"', staging)
        for name in ("audio_helper_server.py", "tts_helper_server.py"):
            rel = "serve/" + name
            self.assertIn(f'if [[ -f "$ENG_ROOT/{rel}" ]]; then', staging)
            self.assertIn(f'cp -p "$ENG_ROOT/{rel}" "$STAGE/{rel}"', staging)
            self.assertIn(f'chmod 0755 "$STAGE/{rel}"', staging)
        self.assertIn('for ex in tts_browser_demo.html arcane-studio.example.json arcane-studio.phase3.example.json; do', staging)
        self.assertIn('if [[ -f "$ENG_ROOT/serve/examples/$ex" ]]; then', staging)
        self.assertIn('cp -p "$ENG_ROOT/serve/examples/$ex" "$STAGE/serve/examples/$ex"', staging)
        self.assertIn('chmod 0644 "$STAGE/serve/examples/$ex"', staging)
        for name in ("universal_server.py", "audio_helper_server.py", "tts_helper_server.py"):
            self.assertIn(f'python3 -m py_compile "$UNP/serve/{name}"', verify)

    @unittest.skipIf(WINDOWS, "Linux tarball needs Bash and GNU coreutils")
    def test_release_tarball_with_and_without_helpers(self):
        # Run the real packager with empty stand-ins for the Intel libraries and engine.
        harness = r'''
cp() {
    if [[ $1 == -L && $2 == /opt/intel/oneapi/* ]]; then
        : > "$3"
    else
        command cp "$@"
    fi
}
export PATH="$(dirname "$0"):$PATH"
source "$0"
'''
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            script = root / "scripts/make-release.sh"
            script.parent.mkdir()
            (script.parent / "ldd").symlink_to("/bin/true")
            script.write_bytes((ARCANE / "scripts/make-release.sh").read_bytes())
            (root / "serve/examples").mkdir(parents=True)
            engine = root / "b70_engine"
            engine.touch()
            entry = "serve/universal_server.py"
            demo = "serve/examples/tts_browser_demo.html"
            helpers = {"audio_helper": "serve/audio_helper_server.py", "tts_helper": "serve/tts_helper_server.py"}
            for present in (False, True):
                files = [entry, *helpers.values(), demo] if present else [entry]
                for rel in files:
                    (root / rel).write_bytes((ARCANE / rel).read_bytes())
                out = root / str(present)
                subprocess.run(["bash", "-c", harness, str(script), "--engine-bin", str(engine), "--out-dir", str(out)],
                               check=True, stdout=subprocess.PIPE, timeout=30)
                archive, = out.glob("*.tar.gz")
                with tarfile.open(archive) as tar:
                    prefix = archive.name.removesuffix(".tar.gz") + "/"
                    server = json.load(tar.extractfile(prefix + "manifest.json"))["server"]
                    for key, rel in helpers.items():
                        self.assertEqual(key in server, present)
                        self.assertEqual(prefix + rel in tar.getnames(), present)
                        if present:
                            data = (ARCANE / rel).read_bytes()
                            self.assertEqual(tar.getmember(prefix + rel).mode, 0o755)
                            self.assertEqual(tar.extractfile(prefix + rel).read(), data)
                            self.assertEqual(server[key], {"path": rel, "bytes": len(data),
                                                           "sha256": hashlib.sha256(data).hexdigest()})
                    self.assertEqual(prefix + demo in tar.getnames(), present)
                    if present:
                        self.assertEqual(tar.getmember(prefix + demo).mode, 0o644)
                        self.assertEqual(tar.extractfile(prefix + demo).read(), (ARCANE / demo).read_bytes())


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
inline int _putenv_s(const char*, const char*) { return 0; }
inline DWORD GetModuleFileNameA(HANDLE, char*, DWORD) { return 0; }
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

    def test_offsets_and_binary_stdio(self):
        exe = compile_host(self.work, "native", IO_CHECK)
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
                               "-I", str(self.work))
            subprocess.run([exe, fixture], check=True, timeout=10)

    def test_integration(self):
        for name in ("b70_engine", "arcane_tokenizer"):
            text = (ROOT / f"arcane/tools/{name}.cpp").read_text(encoding="utf-8")
            self.assertRegex(text, r"int main\([^)]*\)\s*\{\s*if \(!b70::set_binary_stdio\(\)\)")
        for name in ("tp_allreduce", "tp_p2p_ink", "xe2_vmm_kv"):
            text = (RUNTIME / (name + ".hpp")).read_text(encoding="utf-8")
            self.assertIn('#include "ze_dyn_loader.hpp"', text)
            self.assertIn("ZeDynLoader", text)
            self.assertNotRegex(text, r"\b(?:dlopen|dlsym|dlclose)\(")

    def test_windows_inventory_without_sysfs(self):
        spec = importlib.util.spec_from_file_location("b70_cli.win_hw", ROOT / "cli/b70_cli/hardware.py")
        hw = importlib.util.module_from_spec(spec)
        with mock.patch.object(sys, "path", [str(ROOT / "cli"), *sys.path]), \
                mock.patch.dict(sys.modules, {spec.name: hw, "fcntl": None, "msvcrt": mock.Mock()}), \
                mock.patch.object(sys, "platform", "win32"):
            spec.loader.exec_module(hw)
        ids = "PCI\\VEN_8086&DEV_E223&SUBSYS_1234\\1\nPCI\\VEN_1234&DEV_E223\\2\n"
        with mock.patch.object(subprocess, "check_output", side_effect=[FileNotFoundError(), ids]):
            cards = hw.detect_intel_gpus(self.work, include_bars=True)
            self.assertEqual([(g.is_b70, g.full_bar) for g in cards], [(True, None)])
        with mock.patch.object(subprocess, "check_output", side_effect=OSError):
            self.assertEqual(hw.detect_intel_gpus(self.work), [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
