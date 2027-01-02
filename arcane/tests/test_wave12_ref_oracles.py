#!/usr/bin/env python3
"""Host-only build, sanitizer, freestanding, coupling, and GGUF probe gates for Wave 12 Track 12C-2 oracles."""

from __future__ import annotations

import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
ARCANE_DIR = REPO_ROOT / "arcane"
INCLUDE_DIR = ARCANE_DIR / "include"
SRC_DIR = ARCANE_DIR / "src"
RUNTIME_INCLUDE_DIR = INCLUDE_DIR / "runtime"
REF_ORACLES_DIR = Path(__file__).resolve().parent / "ref_oracles"

KITS = (
    {
        "name": "k6_swar_mxfp4_fp8_wave",
        "header": "k6_swar_wave.h",
        "source": "k6_swar_wave.c",
        "test_source": "test_k6_swar_wave.c",
    },
    {
        "name": "k14_common_vocab_copyro",
        "header": "k14_vocab_copyro.h",
        "source": "k14_vocab_copyro.c",
        "test_source": "test_k14_vocab_copyro.c",
    },
    {
        "name": "k9_ple_prewarm_lru_sweep",
        "header": "k9_prewarm_lru.h",
        "source": "k9_prewarm_lru.c",
        "test_source": "test_k9_prewarm_lru.c",
    },
)

STRICT_C99_FLAGS = (
    "-std=c99",
    "-O2",
    "-Wall",
    "-Wextra",
    "-Werror",
    "-Wpedantic",
    "-Wshadow",
    "-ffp-contract=off",
)
SANITIZER_FLAGS = ("-fsanitize=address,undefined",)

FORBIDDEN_HEAP_SYMBOLS = {
    "malloc",
    "calloc",
    "realloc",
    "free",
    "aligned_alloc",
    "posix_memalign",
    "memalign",
    "valloc",
    "pvalloc",
    "strdup",
    "strndup",
}
ALLOWED_MEMMOVE_SYMBOLS = {"memcpy", "memset", "memmove"}
# libm entry points (C99 <math.h> functions, float/double/long double variants).
_LIBM_BASE_NAMES = (
    "acos", "acosh", "asin", "asinh", "atan", "atan2", "atanh",
    "cbrt", "ceil", "copysign", "cos", "cosh", "erf", "erfc",
    "exp", "exp2", "expm1", "fabs", "fdim", "floor", "fma",
    "fmax", "fmin", "fmod", "frexp", "hypot", "ilogb", "ldexp",
    "lgamma", "llrint", "llround", "log", "log10", "log1p", "log2",
    "logb", "lrint", "lround", "modf", "nan", "nearbyint", "nextafter",
    "nexttoward", "pow", "remainder", "remquo", "rint", "round",
    "scalbln", "scalbn", "sin", "sinh", "sqrt", "tan", "tanh",
    "tgamma", "trunc",
)
LIBM_SYMBOLS = {
    f"{name}{suffix}" for name in _LIBM_BASE_NAMES for suffix in ("", "f", "l")
}

MARKDOWN_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")

GGUF_SCALAR_FORMATS = {
    0: "<B",   # UINT8
    1: "<b",   # INT8
    2: "<H",   # UINT16
    3: "<h",   # INT16
    4: "<I",   # UINT32
    5: "<i",   # INT32
    6: "<f",   # FLOAT32
    7: "<?",   # BOOL
    10: "<Q",  # UINT64
    11: "<q",  # INT64
    12: "<d",  # FLOAT64
}


def _read_gguf_string(f) -> str:
    (nbytes,) = struct.unpack("<Q", f.read(8))
    return f.read(nbytes).decode("utf-8", errors="replace")


def _read_gguf_value(f, vtype: int):
    if vtype == 8:
        return _read_gguf_string(f)
    if vtype in GGUF_SCALAR_FORMATS:
        fmt = GGUF_SCALAR_FORMATS[vtype]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if vtype == 9:
        (elem_type,) = struct.unpack("<I", f.read(4))
        (count,) = struct.unpack("<Q", f.read(8))
        if elem_type == 8:
            return [_read_gguf_string(f) for _ in range(count)]
        if elem_type in GGUF_SCALAR_FORMATS:
            esz = struct.calcsize(GGUF_SCALAR_FORMATS[elem_type])
            data = f.read(esz * count)
            return [x[0] for x in struct.iter_unpack(GGUF_SCALAR_FORMATS[elem_type], data)]
        raise ValueError(f"Unsupported GGUF array element type {elem_type}")
    raise ValueError(f"Unsupported GGUF metadata value type {vtype}")


def _gguf_header_info(path: Path) -> dict[str, object]:
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise AssertionError(f"Bad GGUF magic in {path}: {magic!r}")
        version, tensor_count, kv_count = struct.unpack("<IQQ", f.read(20))
        arch = None
        # general.architecture is near the front; cap KV walk at 64 entries so we
        # never traverse 262k tokenizer strings merely to read the header arch.
        for _ in range(min(kv_count, 64)):
            key = _read_gguf_string(f)
            (vtype,) = struct.unpack("<I", f.read(4))
            val = _read_gguf_value(f, vtype)
            if key == "general.architecture":
                arch = val
                break
    return {
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "arch": arch,
    }


REAL_GGUF_PROBE_C = r"""
#include "gguf_m2_compat.h"
#include "k14_vocab_copyro.h"
#include "k9_prewarm_lru.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int check_iq2_s_traits(void) {
    int64_t ne[4] = { 256, 8, 1, 1 };
    uint64_t nbytes = 0u;
    const gm2_type_traits_t *tr = gm2_lookup_type_traits(GM2_GGML_IQ2_S);

    if (GM2_GGML_IQ2_S != 22u) return 1;
    if (tr == NULL || tr->blck_size != 256u || tr->type_size != 82u) return 2;
    if (tr->is_quantized != 1 || tr->is_assumed_layout != 0) return 3;
    if (gm2_checked_tensor_nbytes(ne, GM2_GGML_IQ2_S, &nbytes) != GM2_OK) return 4;
    if (nbytes != 8u * 82u) return 5;
    printf("  gm2 IQ2_S: id=%u blck=%u size=%u tensor[256,8]=%llu B\n",
           (unsigned)tr->type_id, (unsigned)tr->blck_size,
           (unsigned)tr->type_size, (unsigned long long)nbytes);
    return 0;
}

static int check_k9_moe_256x8_sweep(void) {
    enum { CAP = 256, LAYERS = 8, EXPERTS = 256 };
    k9pl_lru_config_t lcfg;
    k9pl_lru_cache_t cache;
    k9pl_lru_node_t *nodes = NULL;
    uint32_t *buckets = NULL;
    uint32_t nbuckets = 0u;
    uint32_t hot_hits = 0u;
    uint32_t l;
    uint32_t e;
    int rc = 1;

    if (k9pl_lru_recommended_buckets(CAP, &nbuckets) != K9PL_OK || nbuckets == 0u) return 10;
    nodes = (k9pl_lru_node_t *)calloc((size_t)CAP, sizeof(*nodes));
    buckets = (uint32_t *)calloc((size_t)nbuckets, sizeof(*buckets));
    if (nodes == NULL || buckets == NULL) goto done;

    memset(&lcfg, 0, sizeof(lcfg));
    lcfg.capacity = CAP;
    lcfg.hash_bucket_count = nbuckets;
    lcfg.min_probation_slots = 64u;
    lcfg.prompt_promote_threshold = 2u;
    lcfg.policy = K9PL_POLICY_NON_POLLUTING;
    if (k9pl_lru_init(&cache, &lcfg, nodes, buckets) != K9PL_OK) goto done;

    /* 64 hot decode experts: 8 layers x 8 experts. */
    for (l = 0u; l < 8u; ++l) {
        for (e = 8u; e < 16u; ++e) {
            k9pl_access_result_t ares;
            if (k9pl_lru_access(&cache, l, e, 2621440ULL, K9PL_ACCESS_DECODE_HOT, &ares) != K9PL_OK) goto done;
        }
    }
    /* 256x8 prompt sweep: 8 layers x 256 distinct experts swept layer-major. */
    for (l = 0u; l < LAYERS; ++l) {
        for (e = 0u; e < EXPERTS; ++e) {
            k9pl_access_result_t ares;
            if (k9pl_lru_access(&cache, l, e, 2621440ULL, K9PL_ACCESS_PROMPT_SWEEP, &ares) != K9PL_OK) goto done;
        }
        if (k9pl_lru_verify_invariants(&cache) != K9PL_OK) goto done;
    }
    for (l = 0u; l < 8u; ++l) {
        for (e = 8u; e < 16u; ++e) {
            k9pl_access_result_t ares;
            if (k9pl_lru_access(&cache, l, e, 2621440ULL, K9PL_ACCESS_DECODE_HOT, &ares) != K9PL_OK) goto done;
            if (ares.outcome == K9PL_OUTCOME_HIT_HOT || ares.outcome == K9PL_OUTCOME_HIT_PROMOTED) hot_hits++;
        }
    }
    if (k9pl_lru_verify_invariants(&cache) != K9PL_OK) goto done;
    printf("  k9 256x8 MoE LRU sweep: hot survivors=%u/64, invariants=OK\n", hot_hits);
    if (hot_hits != 64u) goto done;
    rc = 0;

done:
    free(nodes);
    free(buckets);
    return rc;
}

static int check_k9_ple_prewarm(void) {
    const uint64_t table_bytes = 64ULL * K9PL_MIB_BYTES;
    k9pl_prewarm_config_t cfg = k9pl_prewarm_default_config(table_bytes, K9PL_DEFAULT_CHUNK_BYTES);
    k9pl_prewarm_planner_t planner;
    k9pl_prewarm_sample_t sample;
    k9pl_prewarm_chunk_t chunk;
    uint8_t can_io = 0u;
    uint64_t completed = 0u;
    uint64_t expected_chunks = 0u;
    uint64_t steps = 0u;

    cfg.enabled = 1u;
    cfg.table_kind = K9PL_TABLE_PLE_INT8;
    if (k9pl_prewarm_init(&planner, &cfg) != K9PL_OK) return 20;

    memset(&sample, 0, sizeof(sample));
    sample.free_ram_bytes = table_bytes + K9PL_DEFAULT_RAM_HEADROOM_BYTES + K9PL_GIB_BYTES;
    sample.pressure_level = K9PL_PRESSURE_GREEN;
    sample.telemetry_valid = 1u;
    if (k9pl_prewarm_evaluate(&planner, &sample, &can_io) != K9PL_OK || can_io != 1u) return 21;
    if (k9pl_prewarm_plan_chunk_count(table_bytes, cfg.max_chunk_bytes, cfg.chunk_align_bytes,
                                      &expected_chunks) != K9PL_OK || expected_chunks == 0u) return 22;

    for (;;) {
        if (++steps > expected_chunks + 2u) return 23;
        if (k9pl_prewarm_next_chunk(&planner, &chunk) != K9PL_OK) return 24;
        if (chunk.length_bytes == 0u || chunk.length_bytes > cfg.max_chunk_bytes) return 25;
        if (k9pl_prewarm_complete_chunk(&planner, chunk.seq_index, chunk.length_bytes) != K9PL_OK) return 26;
        completed += chunk.length_bytes;
        if (chunk.is_final) break;
    }
    if (completed != table_bytes || planner.chunks_completed != expected_chunks) return 27;

    /* Exact RAM floor - 1 B must fail closed with zero IO. */
    if (k9pl_prewarm_reset(&planner) != K9PL_OK) return 28;
    sample.free_ram_bytes = table_bytes + K9PL_DEFAULT_RAM_HEADROOM_BYTES - 1ULL;
    can_io = 1u;
    if (k9pl_prewarm_evaluate(&planner, &sample, &can_io) != K9PL_OK || can_io != 0u) return 29;
    printf("  k9 PLE prewarm: %llu chunks / %llu B planned & completed; floor-1B skipped\n",
           (unsigned long long)expected_chunks, (unsigned long long)completed);
    return 0;
}

static int check_k14_vocab_262144(void) {
    const uint32_t V = 262144u;
    const uint32_t C = 65536u;
    k14_vocab_map_t map;
    k14_locale_state_t locale;
    uint32_t *c2f = NULL;
    uint32_t *f2c = NULL;
    float *draft_logits = NULL;
    float *target_logits = NULL;
    uint32_t i;
    uint32_t fid = 0u;
    uint32_t cid = 0u;
    k14_draft_result_t draft;
    k14_verify_result_t verify;
    int rc = 1;

    c2f = (uint32_t *)malloc((size_t)C * sizeof(uint32_t));
    f2c = (uint32_t *)malloc((size_t)V * sizeof(uint32_t));
    draft_logits = (float *)malloc((size_t)C * sizeof(float));
    target_logits = (float *)calloc((size_t)V, sizeof(float));
    if (c2f == NULL || f2c == NULL || draft_logits == NULL || target_logits == NULL) goto done;

    for (i = 0u; i < C; ++i) {
        c2f[i] = i * 4u; /* non-contiguous stride-4 compact -> full bijection */
        draft_logits[i] = (float)((i * 13u) % 97u) * 0.01f;
    }
    if (k14_vocab_init(&map, V, C, c2f, f2c) != K14_OK) goto done;
    if (k14_locale_init(&locale, NULL) != K14_OK) goto done;

    if (k14_vocab_compact_to_full(&map, 12345u, &fid) != K14_OK || fid != 12345u * 4u) goto done;
    if (k14_vocab_full_to_compact(&map, 12345u * 4u, &cid) != K14_OK || cid != 12345u) goto done;
    if (k14_vocab_full_to_compact(&map, 12345u * 4u + 1u, &cid) != K14_ERR_OOV) goto done;

    /* Case A: draft hits full-vocab argmax (inside compact set). */
    draft_logits[4242u] = 100.0f;
    target_logits[c2f[4242u]] = 10.0f;
    if (k14_mtp_draft_greedy(&map, &locale, draft_logits, C, &draft) != K14_OK) goto done;
    if (draft.full_token_id != c2f[4242u] || draft.used_common_vocab != 1u) goto done;
    if (k14_verify_greedy_exact(target_logits, V, draft.full_token_id, &verify) != K14_OK) goto done;
    if (verify.accepted_token_id != draft.full_token_id || verify.accepted != 1u) goto done;

    /* Case B: draft misses OOV winner -> exact full-vocab verify still picks true argmax. */
    target_logits[77777u] = 999.0f; /* 77777 is NOT a multiple of 4 -> outside compact set */
    if (k14_verify_greedy_exact(target_logits, V, draft.full_token_id, &verify) != K14_OK) goto done;
    if (verify.accepted_token_id != 77777u || verify.accepted != 0u) goto done;

    printf("  k14 V=262144 C=65536 vocab copy-RO: map bijection OK, ndiff=0 hit + OOV verify OK\n");
    rc = 0;

done:
    free(c2f);
    free(f2c);
    free(draft_logits);
    free(target_logits);
    return rc;
}

int main(void) {
    int rc;
    if ((rc = check_iq2_s_traits()) != 0) { fprintf(stderr, "iq2_s failed: %d\n", rc); return 10 + rc; }
    if ((rc = check_k9_moe_256x8_sweep()) != 0) { fprintf(stderr, "k9 sweep failed: %d\n", rc); return 30 + rc; }
    if ((rc = check_k9_ple_prewarm()) != 0) { fprintf(stderr, "k9 prewarm failed: %d\n", rc); return 60 + rc; }
    if ((rc = check_k14_vocab_262144()) != 0) { fprintf(stderr, "k14 vocab failed: %d\n", rc); return 90 + rc; }
    printf("REAL_GGUF_ORACLE_PROBE: OK\n");
    return 0;
}
"""


class Wave12RefOraclesTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory(prefix="wave12-ref-oracles-")
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)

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

    def kit_dir(self, kit: dict[str, str]) -> Path:
        return REF_ORACLES_DIR / kit["name"]

    def test_c99_asan_ubsan_suites(self) -> None:
        env = self.sanitizer_env()
        for kit in KITS:
            with self.subTest(kit=kit["name"]):
                kit_dir = self.kit_dir(kit)
                exe = self.tmp / f"test_{kit['name']}"
                try:
                    self.assert_cmd_ok(
                        [
                            "gcc",
                            *STRICT_C99_FLAGS,
                            *SANITIZER_FLAGS,
                            "-I",
                            str(RUNTIME_INCLUDE_DIR),
                            str(kit_dir / kit["source"]),
                            str(kit_dir / kit["test_source"]),
                            "-o",
                            str(exe),
                        ]
                    )
                    proc = self.assert_cmd_ok([str(exe)], env=env, timeout=300)
                    lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
                    summary = [ln for ln in lines if "SUMMARY" in ln or "checks" in ln or "failures" in ln]
                    print(f"[{kit['name']}] {summary[-1] if summary else lines[-1]}", flush=True)
                finally:
                    exe.unlink(missing_ok=True)

    def test_zero_heap_zero_libm_freestanding_symbols(self) -> None:
        for kit in KITS:
            with self.subTest(kit=kit["name"]):
                src = self.kit_dir(kit) / kit["source"]
                obj = self.tmp / f"{kit['name']}.o"
                try:
                    self.assert_cmd_ok(
                        [
                            "gcc",
                            "-std=c99",
                            "-O2",
                            "-ffreestanding",
                            "-fno-stack-protector",
                            "-Wall",
                            "-Wextra",
                            "-Werror",
                            "-I",
                            str(RUNTIME_INCLUDE_DIR),
                            "-c",
                            str(src),
                            "-o",
                            str(obj),
                        ]
                    )
                    nm = self.assert_cmd_ok(["nm", "-u", str(obj)])
                    undefined = [
                        line.split()[-1].split("@", 1)[0]
                        for line in nm.stdout.splitlines()
                        if line.split()
                    ]
                    undefined_set = set(undefined)
                    print(f"nm -u {kit['source']}.o: {undefined}", flush=True)
                    self.assertFalse(undefined_set & FORBIDDEN_HEAP_SYMBOLS)
                    self.assertFalse(undefined_set & LIBM_SYMBOLS)
                    if kit["name"] == "k6_swar_mxfp4_fp8_wave":
                        self.assertEqual(undefined, [])
                    else:
                        self.assertTrue(
                            undefined_set <= ALLOWED_MEMMOVE_SYMBOLS,
                            f"{kit['source']} has unexpected external symbols: "
                            f"{sorted(undefined_set - ALLOWED_MEMMOVE_SYMBOLS)}",
                        )
                finally:
                    obj.unlink(missing_ok=True)

    def test_readme_relative_links_resolve(self) -> None:
        for kit in KITS:
            with self.subTest(kit=kit["name"]):
                readme = self.kit_dir(kit) / "README.md"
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

    def test_coupling_check_and_headers_not_in_src_tus(self) -> None:
        proc = self.assert_cmd_ok(
            ["python3", "tools/analyze_arcane_tu_coupling.py", "--check"],
            cwd=REPO_ROOT,
        )
        self.assertEqual(proc.returncode, 0)

        for kit in KITS:
            header = kit["header"]
            for path in SRC_DIR.rglob("*"):
                if path.is_file():
                    text = path.read_text(encoding="utf-8", errors="ignore")
                    self.assertNotRegex(
                        text,
                        rf"#\s*include\s*[<\"][^>\"]*{re.escape(header)}[>\"]",
                        f"{path} includes {header}",
                    )

    def test_real_gguf_host_probe(self) -> None:
        raid = Path("/mnt/raid-models")
        if not raid.is_dir():
            self.skipTest("/mnt/raid-models is not mounted")

        def find_model(name: str, hint_subdir: str) -> Path | None:
            direct = raid / "models" / hint_subdir / name
            if direct.is_file():
                return direct
            matches = sorted(raid.glob(f"models/*/{name}"))
            return matches[0] if matches else None

        venus = find_model("Agent-Venus-35BA3B-IQ2_S.gguf", "bartowski--Agent-Venus-35BA3B-GGUF")
        gemma = find_model("gemma-4-E4B-it-Q4_K_M.gguf", "unsloth--gemma-4-E4B-it-GGUF")
        if venus is None or gemma is None:
            self.skipTest("Wave 12 reference GGUF files not present under /mnt/raid-models/models")

        venus_info = _gguf_header_info(venus)
        gemma_info = _gguf_header_info(gemma)
        self.assertGreater(venus_info["tensor_count"], 0)
        self.assertGreater(gemma_info["tensor_count"], 0)
        self.assertIsInstance(venus_info["arch"], str)
        self.assertTrue(venus_info["arch"])
        self.assertIsInstance(gemma_info["arch"], str)
        self.assertTrue(gemma_info["arch"])

        gm2_dir = REF_ORACLES_DIR / "gguf_m2_compat"
        k9_dir = self.kit_dir(KITS[2])
        k14_dir = self.kit_dir(KITS[1])
        probe_src = self.tmp / "wave12_real_gguf_probe.c"
        probe_src.write_text(REAL_GGUF_PROBE_C, encoding="utf-8")
        exe = self.tmp / "wave12_real_gguf_probe"
        try:
            self.assert_cmd_ok(
                [
                    "gcc",
                    *STRICT_C99_FLAGS,
                    *SANITIZER_FLAGS,
                    "-I",
                    str(RUNTIME_INCLUDE_DIR),
                    str(gm2_dir / "gguf_m2_compat.c"),
                    str(k9_dir / "k9_prewarm_lru.c"),
                    str(k14_dir / "k14_vocab_copyro.c"),
                    str(probe_src),
                    "-o",
                    str(exe),
                ]
            )
            proc = self.assert_cmd_ok([str(exe)], env=self.sanitizer_env(), timeout=120)
            print(
                f"[real-gguf] venus arch={venus_info['arch']} tensors={venus_info['tensor_count']}; "
                f"gemma arch={gemma_info['arch']} tensors={gemma_info['tensor_count']}\n"
                f"{proc.stdout.strip()}",
                flush=True,
            )
            self.assertIn("REAL_GGUF_ORACLE_PROBE: OK", proc.stdout)
        finally:
            exe.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
