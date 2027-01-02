#!/usr/bin/env python3
"""Host-only build, sanitizer, freestanding, co-include, and coupling gates for Wave 13 Track 13A oracles.

All generated vectors (*.ikcvec), objects, and binaries are produced exclusively inside
tempfile.TemporaryDirectory() sandboxes and removed automatically on exit. No binary vectors
or build artifacts are ever written into the repository tree.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
ARCANE_DIR = REPO_ROOT / "arcane"
INCLUDE_DIR = ARCANE_DIR / "include"
SRC_DIR = ARCANE_DIR / "src"
RUNTIME_INCLUDE_DIR = INCLUDE_DIR / "runtime"
SPEC_REF_DIR = REPO_ROOT / "spec" / "ikc" / "reference"
REF_ORACLES_DIR = Path(__file__).resolve().parent / "ref_oracles"

KITS = (
    {
        "key": "k3",
        "name": "k3_wddm_batch_and_cache",
        "header": "k3_wddm_oracle.h",
        "source": "k3_wddm_oracle.c",
        "test_source": "test_k3_wddm_oracle.c",
        "gen_vectors": False,
        "vec_dir_arg": False,
    },
    {
        "key": "k4",
        "name": "k4_b580_moe_streaming",
        "header": "k4_moe_streaming.h",
        "source": "k4_moe_streaming.c",
        "test_source": "test_k4_moe_streaming.c",
        "gen_vectors": False,
        "vec_dir_arg": False,
    },
    {
        "key": "k5",
        "name": "k5_s8x8_prefill_guard",
        "header": "k5_s8x8_guard.h",
        "source": "k5_s8x8_guard.c",
        "test_source": "test_k5_s8x8_guard.c",
        "gen_vectors": True,
        "vec_dir_arg": False,  # harness reads hardcoded relative vectors/... -> run with cwd=work_dir
    },
    {
        "key": "i5",
        "name": "ikc_exl3_mul1_verify",
        "header": "ikc_exl3_verify.h",
        "source": "ikc_exl3_verify.c",
        "test_source": "test_ikc_exl3_verify.c",
        "gen_vectors": False,
        "vec_dir_arg": False,
    },
    {
        "key": "i4",
        "name": "ikc_legacy_ocpmx",
        "header": "ikc_legacy_ocpmx.h",
        "source": "ikc_legacy_ocpmx.c",
        "test_source": "test_ikc_legacy_ocpmx.c",
        "gen_vectors": True,
        "vec_dir_arg": True,
    },
    {
        "key": "i6",
        "name": "ikc_flagship_ops",
        "header": "ikc_flagship_ops.h",
        "source": "ikc_flagship_ops.c",
        "test_source": "test_ikc_flagship_ops.c",
        "gen_vectors": True,
        "vec_dir_arg": True,
    },
)

C99_SANITIZER_FLAGS = (
    "-std=c99",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-fsanitize=address,undefined",
)
GCC_FREESTANDING_FLAGS = (
    "-std=c99",
    "-O2",
    "-ffreestanding",
    "-fno-stack-protector",
    "-Wall",
    "-Wextra",
    "-Werror",
)
CLANG_STRICT_FLAGS = (
    "-std=c99",
    "-O2",
    "-ffreestanding",
    "-fno-stack-protector",
    "-Wall",
    "-Wextra",
    "-Wpedantic",
    "-Wshadow",
    "-Wconversion",
    "-Werror",
    "-ffp-contract=off",
)

MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")

COINCLUDE_TEST_BODY = r"""
static int g_checks = 0;

#define CHECK_TRUE(cond) do { \
    ++g_checks; \
    if (!(cond)) { \
        fprintf(stderr, "COINCLUDE CHECK FAILED at line %d: %s\n", __LINE__, #cond); \
        return 1; \
    } \
} while (0)

static int run_bridge_checks(void) {
    uint32_t out = 0u;

    /* Canonical symbols from ikc_core.h coexist with namespaced ikc_lo_* symbols. */
    CHECK_TRUE(ikc_status_str(IKC_OK) != NULL && strcmp(ikc_status_str(IKC_OK), "ok") == 0);
    CHECK_TRUE(ikc_lo_status_str(IKC_LO_OK) != NULL);
    CHECK_TRUE(IKC_XETILE16_Q4_K == 12u && IKC_XETILE16_Q6_K == 14u && IKC_XETILE16_MXFP4 == 39u);
    CHECK_TRUE(IKC_XETILE16_MXFP8 == 44u);

    /* All 5 canonical xetile16_v0 mappings (spec/ikc/layouts/xetile16_v0.md:47). */
    CHECK_TRUE(ikc_lo_dtype_to_xetile16_type(IKC_LO_DTYPE_Q4_K, &out) == IKC_LO_OK && out == 12u);
    CHECK_TRUE(ikc_lo_dtype_to_xetile16_type(IKC_LO_DTYPE_Q6_K, &out) == IKC_LO_OK && out == 14u);
    CHECK_TRUE(ikc_lo_dtype_to_xetile16_type(IKC_LO_DTYPE_IQ4_XS, &out) == IKC_LO_OK && out == 23u);
    CHECK_TRUE(ikc_lo_dtype_to_xetile16_type(IKC_LO_DTYPE_OCP_MXFP4, &out) == IKC_LO_OK && out == 39u);
    CHECK_TRUE(ikc_lo_dtype_to_xetile16_type(IKC_LO_DTYPE_OCP_MXFP8, &out) == IKC_LO_OK && out == 44u);

    /* All 9 GGML mappings (arcane/include/loaders/ggml_types.hpp:59). */
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_Q4_K, &out) == IKC_LO_OK && out == 12u);
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_Q5_0, &out) == IKC_LO_OK && out == 6u);
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_Q5_1, &out) == IKC_LO_OK && out == 7u);
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_Q6_K, &out) == IKC_LO_OK && out == 14u);
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_Q8_0, &out) == IKC_LO_OK && out == 8u);
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_Q8_1, &out) == IKC_LO_OK && out == 9u);
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_IQ4_NL, &out) == IKC_LO_OK && out == 20u);
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_OCP_MXFP4, &out) == IKC_LO_OK && out == 39u);
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_OCP_MXFP8, &out) == IKC_LO_OK && out == 43u);

    /* Explicit 43u (GGML) vs 44u (canonical xetile16_v0) MXFP8 distinction. */
    {
        uint32_t ggml_mxfp8 = 0u;
        uint32_t xt_mxfp8 = 0u;
        CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_OCP_MXFP8, &ggml_mxfp8) == IKC_LO_OK);
        CHECK_TRUE(ikc_lo_dtype_to_xetile16_type(IKC_LO_DTYPE_OCP_MXFP8, &xt_mxfp8) == IKC_LO_OK);
        CHECK_TRUE(ggml_mxfp8 == 43u && xt_mxfp8 == 44u && ggml_mxfp8 != xt_mxfp8);
    }

    /* Fail-closed on NULL or unsupported types: *out_* left untouched. */
    CHECK_TRUE(ikc_lo_dtype_to_xetile16_type(IKC_LO_DTYPE_Q4_K, NULL) != IKC_LO_OK);
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_Q4_K, NULL) != IKC_LO_OK);
    out = 0xDEADBEEFu;
    CHECK_TRUE(ikc_lo_dtype_to_xetile16_type(IKC_LO_DTYPE_F32, &out) != IKC_LO_OK);
    CHECK_TRUE(out == 0xDEADBEEFu);
    CHECK_TRUE(ikc_lo_dtype_to_xetile16_type(IKC_LO_DTYPE_Q5_0, &out) != IKC_LO_OK);
    CHECK_TRUE(out == 0xDEADBEEFu);
    CHECK_TRUE(ikc_lo_dtype_to_ggml_type(IKC_LO_DTYPE_F32, &out) != IKC_LO_OK);
    CHECK_TRUE(out == 0xDEADBEEFu);

    return 0;
}

static int check_tile_roundtrip(ikc_lo_dtype_t dt, uint32_t expected_type) {
    static uint8_t raw[16u * 264u];
    static uint8_t packed[16u * 264u];
    static uint8_t back[16u * 264u];
    uint32_t type_id = 0u;
    size_t nbytes, i;

    CHECK_TRUE(ikc_lo_dtype_to_xetile16_type(dt, &type_id) == IKC_LO_OK);
    CHECK_TRUE(type_id == expected_type);
    CHECK_TRUE(ikc_xetile16_supported_type(type_id));
    nbytes = (size_t)IKC_XETILE16_ROWS * ikc_xetile16_block_bytes_per_256(type_id);
    CHECK_TRUE(nbytes > 0u && nbytes <= sizeof(raw));

    for (i = 0u; i < nbytes; ++i) {
        raw[i] = (uint8_t)((i * 37u + 11u + (i >> 8u)) & 0xFFu);
        packed[i] = 0u;
        back[i] = 0u;
    }

    CHECK_TRUE(ikc_xetile16_pack_band_out_of_place(type_id, raw, packed, 256) == true);
    CHECK_TRUE(ikc_xetile16_unpack_band_out_of_place(type_id, packed, back, 256) == true);
    CHECK_TRUE(memcmp(raw, back, nbytes) == 0);
    return 0;
}

int main(void) {
    if (run_bridge_checks() != 0) return 1;
    /* Q4_K, Q6_K, MXFP4 mapped via bridge and delegated to canonical xetile16_v0. */
    if (check_tile_roundtrip(IKC_LO_DTYPE_Q4_K, IKC_XETILE16_Q4_K) != 0) return 2;
    if (check_tile_roundtrip(IKC_LO_DTYPE_Q6_K, IKC_XETILE16_Q6_K) != 0) return 3;
    if (check_tile_roundtrip(IKC_LO_DTYPE_OCP_MXFP4, IKC_XETILE16_MXFP4) != 0) return 4;
    printf("COINCLUDE_XT_DELEGATION: OK (%d checks)\n", g_checks);
    return 0;
}
"""

COINCLUDE_C_SOURCE = (
    "#include \"ikc_core.h\"\n"
    "#include \"ikc_xetile16.h\"\n"
    "#include \"ikc_legacy_ocpmx.h\"\n"
    "#include <stdio.h>\n"
    "#include <string.h>\n" + COINCLUDE_TEST_BODY
)

COINCLUDE_CPP_SOURCE = COINCLUDE_C_SOURCE


class Wave13RefOraclesTest(unittest.TestCase):
    _total_assertions = 0

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wave13-ref-oracles-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        self._assert_count = 0

    # Count executed unittest assertions for an exact closeout tally.
    def _bump(self) -> None:
        self._assert_count += 1
        Wave13RefOraclesTest._total_assertions += 1

    def assertTrue(self, expr, msg=None):  # noqa: N802 (unittest API)
        self._bump()
        return super().assertTrue(expr, msg)

    def assertFalse(self, expr, msg=None):  # noqa: N802
        self._bump()
        return super().assertFalse(expr, msg)

    def assertEqual(self, first, second, msg=None):  # noqa: N802
        self._bump()
        return super().assertEqual(first, second, msg)

    def assertNotEqual(self, first, second, msg=None):  # noqa: N802
        self._bump()
        return super().assertNotEqual(first, second, msg)

    def assertIn(self, member, container, msg=None):  # noqa: N802
        self._bump()
        return super().assertIn(member, container, msg)

    def assertIsNone(self, obj, msg=None):  # noqa: N802
        self._bump()
        return super().assertIsNone(obj, msg)

    def assertIsNotNone(self, obj, msg=None):  # noqa: N802
        self._bump()
        return super().assertIsNotNone(obj, msg)

    def assertNotRegex(self, text, expected_regex, msg=None):  # noqa: N802
        self._bump()
        return super().assertNotRegex(text, expected_regex, msg)

    def tearDown(self) -> None:
        print(
            f"[wave13-ref-oracles] assertions in {self.id().split('.')[-1]}: {self._assert_count} "
            f"(cumulative: {Wave13RefOraclesTest._total_assertions})",
            flush=True,
        )

    def run_cmd(
        self,
        cmd: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout: int = 300,
    ) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            cmd,
            cwd=cwd or self.tmp,
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )

    def assert_cmd_ok(
        self,
        cmd: list[str],
        *,
        cwd: Path | None = None,
        env: dict[str, str] | None = None,
        timeout: int = 300,
    ) -> subprocess.CompletedProcess[str]:
        proc = self.run_cmd(cmd, cwd=cwd, env=env, timeout=timeout)
        self.assertEqual(
            proc.returncode,
            0,
            f"command failed ({proc.returncode}): {' '.join(cmd)}\n"
            f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}",
        )
        return proc

    def sanitizer_env(self) -> dict[str, str]:
        env = dict(os.environ)
        env.update(
            {
                "ASAN_OPTIONS": "detect_leaks=1:halt_on_error=1",
                "UBSAN_OPTIONS": "halt_on_error=1:print_stacktrace=1",
            }
        )
        return env

    def kit_dir(self, kit: dict) -> Path:
        return REF_ORACLES_DIR / kit["name"]

    def prepare_vectors_in_temp(self, kit: dict, work_dir: Path) -> Path | None:
        """Copy gen_vectors.py (+ sources/headers it compiles against) into a temp dir and run it there."""
        if not kit["gen_vectors"]:
            return None
        kit_dir = self.kit_dir(kit)
        shutil.copy2(kit_dir / "gen_vectors.py", work_dir / "gen_vectors.py")
        # gen_vectors.py resolves HERE = script parent and writes HERE/vectors; i6 also compiles HERE/*.c.
        shutil.copy2(kit_dir / kit["source"], work_dir / kit["source"])
        shutil.copy2(RUNTIME_INCLUDE_DIR / kit["header"], work_dir / kit["header"])
        proc = self.assert_cmd_ok(
            [sys.executable, "-B", str(work_dir / "gen_vectors.py")],
            cwd=work_dir,
            timeout=180,
        )
        vec_dir = work_dir / "vectors"
        self.assertTrue(vec_dir.is_dir(), f"{kit['key']} vectors dir missing in temp: {vec_dir}")
        ikcvec_files = sorted(vec_dir.glob("*.ikcvec"))
        self.assertTrue(len(ikcvec_files) >= 2, f"{kit['key']} expected >=2 packs, got {ikcvec_files}")
        # Byte-determinism check: re-running generator produces identical pack bytes.
        before = {p.name: p.read_bytes() for p in ikcvec_files}
        self.assert_cmd_ok([sys.executable, "-B", str(work_dir / "gen_vectors.py")], cwd=work_dir, timeout=180)
        after = {p.name: p.read_bytes() for p in ikcvec_files}
        self.assertEqual(before, after, f"{kit['key']} gen_vectors.py is not deterministic")
        self.assertTrue(proc.stdout is not None)
        return vec_dir

    def test_c99_asan_ubsan_suites(self) -> None:
        env = self.sanitizer_env()
        total_harness_checks = 0
        for kit in KITS:
            with self.subTest(kit=kit["name"]):
                kit_dir = self.kit_dir(kit)
                work_dir = self.tmp / f"work_{kit['key']}"
                work_dir.mkdir(parents=True, exist_ok=True)
                vec_dir = self.prepare_vectors_in_temp(kit, work_dir)
                exe = work_dir / f"test_{kit['key']}"
                self.assert_cmd_ok(
                    [
                        "gcc",
                        *C99_SANITIZER_FLAGS,
                        "-I",
                        str(RUNTIME_INCLUDE_DIR),
                        str(kit_dir / kit["source"]),
                        str(kit_dir / kit["test_source"]),
                        "-o",
                        str(exe),
                        "-lm",
                    ],
                    cwd=work_dir,
                )
                run_argv = [str(exe)]
                if kit["vec_dir_arg"]:
                    self.assertIsNotNone(vec_dir)
                    run_argv.append(str(vec_dir))
                proc = self.assert_cmd_ok(run_argv, cwd=work_dir, env=env, timeout=300)
                lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
                self.assertTrue(len(lines) > 0, f"{kit['name']} produced empty stdout")
                summary = lines[-1]
                print(f"[{kit['name']}] {summary}", flush=True)
                # Extract the harness's own internal check count where reported.
                nums = [int(x) for x in re.findall(r"\d+", summary)]
                self.assertTrue(len(nums) > 0)
                total_harness_checks += max(nums)
        print(f"[wave13-ref-oracles] C99 harness internal checks total (6 suites): {total_harness_checks}", flush=True)

    def test_freestanding_nm_u_checks(self) -> None:
        for kit in KITS:
            with self.subTest(kit=kit["key"]):
                src = self.kit_dir(kit) / kit["source"]
                obj = self.tmp / f"{kit['key']}_gcc_fs.o"
                proc = self.assert_cmd_ok(
                    [
                        "gcc",
                        *GCC_FREESTANDING_FLAGS,
                        "-I",
                        str(RUNTIME_INCLUDE_DIR),
                        "-c",
                        str(src),
                        "-o",
                        str(obj),
                    ]
                )
                self.assertEqual(proc.stderr, "", f"{kit['key']} GCC freestanding emitted warnings")
                nm = self.assert_cmd_ok(["nm", "-u", str(obj)])
                undefined = [line.split()[-1] for line in nm.stdout.splitlines() if line.split()]
                print(f"nm -u (gcc freestanding) {kit['key']}: {undefined}", flush=True)
                self.assertEqual(undefined, [], f"{kit['key']} has freestanding undefined symbols")

    def test_clang_strict_freestanding_i4_i6(self) -> None:
        clang = shutil.which("clang")
        if clang is None:
            self.skipTest("clang is not installed")
        for kit in KITS:
            if kit["key"] not in ("i4", "i6"):
                continue
            with self.subTest(kit=kit["key"]):
                src = self.kit_dir(kit) / kit["source"]
                obj = self.tmp / f"{kit['key']}_clang_fs.o"
                proc = self.assert_cmd_ok(
                    [
                        clang,
                        *CLANG_STRICT_FLAGS,
                        "-I",
                        str(RUNTIME_INCLUDE_DIR),
                        "-c",
                        str(src),
                        "-o",
                        str(obj),
                    ]
                )
                self.assertEqual(proc.stderr, "", f"{kit['key']} clang strict emitted warnings")
                nm = self.assert_cmd_ok(["nm", "-u", str(obj)])
                undefined = [line.split()[-1] for line in nm.stdout.splitlines() if line.split()]
                print(f"nm -u (clang strict freestanding) {kit['key']}: {undefined}", flush=True)
                self.assertEqual(undefined, [], f"{kit['key']} clang strict undefined symbols != []")

    def test_coinclude_and_xetile16_delegation_c99_and_cpp17(self) -> None:
        # Build I4 reference implementation once as C99 so its extern "C" ABI links into both TUs.
        lo_obj = self.tmp / "ikc_legacy_ocpmx_c99.o"
        self.assert_cmd_ok(
            [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-I",
                str(RUNTIME_INCLUDE_DIR),
                "-c",
                str(self.kit_dir(KITS[4]) / "ikc_legacy_ocpmx.c"),
                "-o",
                str(lo_obj),
            ]
        )

        # C99 TU co-including ikc_core.h + ikc_xetile16.h + ikc_legacy_ocpmx.h.
        c_src = self.tmp / "wave13_coinclude.c"
        c_src.write_text(COINCLUDE_C_SOURCE, encoding="utf-8")
        c_exe = self.tmp / "wave13_coinclude_c99"
        self.assert_cmd_ok(
            [
                "gcc",
                "-std=c99",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Wshadow",
                "-Wconversion",
                "-Werror",
                "-ffp-contract=off",
                "-I",
                str(SPEC_REF_DIR),
                "-I",
                str(RUNTIME_INCLUDE_DIR),
                str(c_src),
                str(lo_obj),
                "-o",
                str(c_exe),
            ]
        )
        proc_c = self.assert_cmd_ok([str(c_exe)], timeout=60)
        self.assertIn("COINCLUDE_XT_DELEGATION: OK", proc_c.stdout)
        print(f"[coinclude-c99] {proc_c.stdout.strip()}", flush=True)

        # C++17 TU co-including the exact same three headers.
        cxx = shutil.which("g++") or shutil.which("c++")
        self.assertIsNotNone(cxx, "No C++17 compiler (g++/c++) found")
        cpp_src = self.tmp / "wave13_coinclude.cpp"
        cpp_src.write_text(COINCLUDE_CPP_SOURCE, encoding="utf-8")
        cpp_exe = self.tmp / "wave13_coinclude_cpp17"
        self.assert_cmd_ok(
            [
                str(cxx),
                "-std=c++17",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Wpedantic",
                "-Wshadow",
                "-Wconversion",
                "-Werror",
                "-ffp-contract=off",
                "-I",
                str(SPEC_REF_DIR),
                "-I",
                str(RUNTIME_INCLUDE_DIR),
                str(cpp_src),
                str(lo_obj),
                "-o",
                str(cpp_exe),
            ]
        )
        proc_cpp = self.assert_cmd_ok([str(cpp_exe)], timeout=60)
        self.assertIn("COINCLUDE_XT_DELEGATION: OK", proc_cpp.stdout)
        print(f"[coinclude-cpp17] {proc_cpp.stdout.strip()}", flush=True)

    def test_coinclude_32bit_overflow_guard_compile_and_header_contract(self) -> None:
        # Static source guard for the 32-bit payload_bytes overflow check before size_t cast.
        text = (self.kit_dir(KITS[4]) / "ikc_legacy_ocpmx.c").read_text(encoding="utf-8")
        self.assertIn("h.payload_bytes > (uint64_t)(SIZE_MAX - IKC_LO_VEC_HDR_BYTES)", text)
        # Old planar xetile16 names must not appear in reconciled I4 sources/header.
        header_text = (RUNTIME_INCLUDE_DIR / "ikc_legacy_ocpmx.h").read_text(encoding="utf-8")
        for stale in (
            "IKC_LAYOUT_XETILE16_PLANAR",
            "IKC_OP_XETILE16_REPACK",
            "IKC_XETILE16_ROWS",
            "IKC_XETILE_FLAG_STRICT_ZERO_PAD",
            "ikc_xetile16_pack",
            "ikc_xetile16_unpack",
            "ikc_xetile16_bytes",
            "ikc_xetile16_dequant_f64",
        ):
            self.assertNotRegex(header_text, rf"\b{re.escape(stale)}\b")

    def test_coupling_headers_not_in_src_and_no_vectors_in_repo(self) -> None:
        proc = self.assert_cmd_ok(
            ["python3", "tools/analyze_arcane_tu_coupling.py", "--check"],
            cwd=REPO_ROOT,
        )
        self.assertEqual(proc.returncode, 0)

        for kit in KITS:
            header = kit["header"]
            pattern = rf"#\s*include\s*[<\"][^>\"]*{re.escape(header)}[>\"]"
            for path in SRC_DIR.rglob("*"):
                if path.is_file():
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    self.assertNotRegex(text, pattern, f"{path} includes {header}")
            kit_dir = self.kit_dir(kit)
            self.assertFalse((kit_dir / "vectors").exists(), f"{kit_dir} must not hold committed vectors/")
            self.assertEqual(list(kit_dir.glob("*.ikcvec")), [])
            self.assertEqual(list(kit_dir.glob("*.o")), [])
        self.assertEqual(list(REPO_ROOT.glob("*.ikcvec")), [])
        self.assertFalse((REPO_ROOT / "vectors").exists(), "Stray vectors/ directory in repo root")

    def test_readme_relative_links_resolve(self) -> None:
        for kit in KITS:
            with self.subTest(kit=kit["name"]):
                readme = self.kit_dir(kit) / "README.md"
                self.assertTrue(readme.is_file() and readme.stat().st_size > 0)
                text = readme.read_text(encoding="utf-8")
                for match in MARKDOWN_LINK_RE.finditer(text):
                    target = match.group(1).strip().split()[0].strip("<>")
                    if target.startswith(("http://", "https://", "mailto:", "#")):
                        continue
                    rel_path = target.split("#", 1)[0]
                    if not rel_path:
                        continue
                    resolved = (readme.parent / rel_path).resolve()
                    self.assertTrue(
                        resolved.exists(),
                        f"Broken relative link {target!r} in {readme} -> {resolved}",
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
