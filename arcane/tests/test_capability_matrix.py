#!/usr/bin/env python3
"""Steve-approved Capability Matrix CI Gate + Windows-vs-Linux #ifdef __linux__ Feature Parity Lint.

Purpose:
  1. Maintain a single, source-verified Architecture x Production Feature matrix so pairwise feature
     incompatibilities (e.g. slots>1 vs SWA KV / MTP / vision, or Windows vs Linux VMM paged KV) can
     NEVER silently hide behind opt-in env vars or undocumented bailouts.
  2. Flag any `#if defined(__linux__)` guard outside low-level OS shims unless explicitly tracked.
"""
from __future__ import annotations

import re
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
ARCANE_ROOT = REPO_ROOT / "arcane"

# Declarative capability matrix: every cell is either "SUPPORTED" or "KNOWN_GAP(<tracker>)".
# Updating code to close a gap MUST update this table (preventing stale docs & silent regressions).
CAPABILITY_MATRIX: dict[str, dict[str, str]] = {
    "gemma4": {
        "multi_slot": "SUPPORTED",
        "swa_kv_bounded_at_4k_multi_slot": "KNOWN_GAP(P0-1-gemma4-swa-circular-kv)",
        "multi_slot_mtp": "KNOWN_GAP(P0-2-gemma4-multi-slot-mtp)",
        "multi_slot_vision": "KNOWN_GAP(gemma4uv-single-slot-only)",
        "windows_vmm_paged_kv": "KNOWN_GAP(Wave-HP-2-device-hpp-linux-guard)",
        "q8_kv": "SUPPORTED",
        "fp16_kv": "SUPPORTED",
        "prefix_cache": "SUPPORTED",
    },
    "qwen35": {
        "multi_slot": "SUPPORTED",
        "swa_kv_bounded_at_4k_multi_slot": "SUPPORTED",  # GDN linear-state layers do not grow with ctx
        "multi_slot_mtp": "KNOWN_GAP(qwen35-mtp-single-slot-only)",
        "multi_slot_vision": "SUPPORTED",
        "windows_vmm_paged_kv": "KNOWN_GAP(Wave-HP-2-device-hpp-linux-guard)",
        "q8_kv": "SUPPORTED",
        "fp16_kv": "SUPPORTED",
        "prefix_cache": "SUPPORTED",
    },
    "qwen4": {
        "multi_slot": "SUPPORTED",
        "swa_kv_bounded_at_4k_multi_slot": "SUPPORTED",
        "multi_slot_mtp": "SUPPORTED",
        "multi_slot_vision": "SUPPORTED",
        "windows_vmm_paged_kv": "KNOWN_GAP(Wave-HP-2-device-hpp-linux-guard)",
        "q8_kv": "SUPPORTED",
        "fp16_kv": "SUPPORTED",
        "prefix_cache": "SUPPORTED",
    },
    "muse": {
        "multi_slot": "SUPPORTED",
        "swa_kv_bounded_at_4k_multi_slot": "SUPPORTED",
        "multi_slot_mtp": "SUPPORTED",
        "multi_slot_vision": "SUPPORTED",
        "windows_vmm_paged_kv": "KNOWN_GAP(Wave-HP-2-device-hpp-linux-guard)",
        "q8_kv": "SUPPORTED",
        "fp16_kv": "SUPPORTED",
        "prefix_cache": "SUPPORTED",
    },
    "deepseek41": {
        "multi_slot": "SUPPORTED",
        "swa_kv_bounded_at_4k_multi_slot": "SUPPORTED",
        "multi_slot_mtp": "KNOWN_GAP(deepseek41-dspark-single-slot-only)",
        "multi_slot_vision": "SUPPORTED",
        "windows_vmm_paged_kv": "KNOWN_GAP(Wave-HP-2-device-hpp-linux-guard)",
        "q8_kv": "SUPPORTED",
        "fp16_kv": "SUPPORTED",
        "prefix_cache": "SUPPORTED",
    },
    "dense": {
        "multi_slot": "SUPPORTED",
        "swa_kv_bounded_at_4k_multi_slot": "SUPPORTED",
        "multi_slot_mtp": "KNOWN_GAP(dense-prompt-lookup-single-slot-only)",
        "multi_slot_vision": "SUPPORTED",
        "windows_vmm_paged_kv": "SUPPORTED",
        "q8_kv": "SUPPORTED",
        "fp16_kv": "SUPPORTED",
        "prefix_cache": "SUPPORTED",
    },
}

REQUIRED_FEATURES = (
    "multi_slot",
    "swa_kv_bounded_at_4k_multi_slot",
    "multi_slot_mtp",
    "multi_slot_vision",
    "windows_vmm_paged_kv",
    "q8_kv",
    "fp16_kv",
    "prefix_cache",
)

# Explicit allowlist of files permitted to contain `#if.*__linux__` guards.
# Low-level OS shims are expected; high-level feature files MUST list their tracking reason so new
# silent Windows feature drops fail CI immediately.
LINUX_GUARD_ALLOWLIST: dict[str, str] = {
    "include/runtime/platform.hpp": "OS shim (POSIX/Win32 abstraction)",
    "include/runtime/dense_prefix_ckpt.hpp": "OS mmap/fsync shim",
    "include/runtime/device.hpp": "TRACKED Wave-HP-2: B70_HAS_L0_BCS_INTEROP currently gated on __linux__",
    "include/runtime/tp_allreduce.hpp": "TRACKED: IPC P2P allreduce uses POSIX/L0 fd exchange",
    "include/runtime/dsv41_ep.hpp": "TRACKED: DeepSeek EP multi-card IPC/Linux host path",
    "include/runtime/dsv41_expert_tier.hpp": "TRACKED: Linux direct I/O expert tier",
    "include/runtime/io_uring_prefetch.hpp": "OS shim: Linux io_uring",
    "include/runtime/host_prefix_disk_tier.hpp": "OS shim: POSIX/Win32 file I/O",
    "src/engine.hpp": "TRACKED Win32 gap: auto ZES_ENABLE_SYSMAN=1 uses POSIX setenv only (needs _putenv_s)",
    "src/models/deepseek41_dspark.hpp": "TRACKED: Linux-only DSpark IPC/memory helper",
    "src/models/deepseek41_dspark_core.hpp": "TRACKED: Linux-only DSpark core guard",
    "src/models/deepseek41_engram.hpp": "OS shim: Linux O_DIRECT / io_uring",
    "src/models/deepseek41_graph.hpp": "TRACKED: Linux expert tier / EP guards",
    "src/models/inkling2_tu.cpp": "TRACKED Win32 gap: self_exe_dir() uses /proc/self/exe only (needs GetModuleFileNameA)",
    "src/models/mla_moe_graph.hpp": "TRACKED Win32 gap: auto ZES_ENABLE_SYSMAN=1 uses POSIX setenv only (needs _putenv_s)",
    "src/models/muse_glimmer_graph.hpp": "TRACKED Win32 gap: muse-vocab-freq.txt lookup uses /proc/self/exe only",
    "src/models/nemochonk_graph.hpp": "TRACKED: Linux EP/IPC helper guard",
    "src/models/qwen4_graph.hpp": "OS shim: Linux io_uring / mmap PLE prefetch",
    "src/tier_b/tier_b_zebin_abi.hpp": "OS shim: dlopen vs LoadLibraryA",
    "tools/b70_engine.cpp": "OS shim: signal/pipe handling",
    "tools/arcane_minimax_h3.cpp": "OS shim: process/memory stats",
}


def _read(rel: str) -> str:
    return (ARCANE_ROOT / rel).read_text(encoding="utf-8", errors="replace")


class TestCapabilityMatrixAndWindowsParity(unittest.TestCase):
    def test_matrix_schema_is_complete_and_valid(self) -> None:
        self.assertGreaterEqual(len(CAPABILITY_MATRIX), 6)
        for arch, row in CAPABILITY_MATRIX.items():
            for feat in REQUIRED_FEATURES:
                self.assertIn(feat, row, f"Missing feature {feat!r} for arch {arch!r}")
                val = row[feat]
                self.assertTrue(
                    val == "SUPPORTED" or re.fullmatch(r"KNOWN_GAP\([A-Za-z0-9._-]+\)", val),
                    f"Invalid capability state {val!r} for {arch}.{feat}",
                )

    def test_gemma4_capability_cells_match_source_reality(self) -> None:
        swa_src = _read("src/models/gemma4_swa_kv_ring.hpp")
        g4_src = _read("src/models/gemma4_graph.hpp")
        eng_src = _read("tools/b70_engine.cpp")

        # 1) SWA bounded KV at 4K multi-slot: verify whether mirrored ring still rejects wide_slots != 1
        swa_rejects_wide = "wide_slots != 1" in swa_src
        if CAPABILITY_MATRIX["gemma4"]["swa_kv_bounded_at_4k_multi_slot"] == "SUPPORTED":
            self.assertFalse(swa_rejects_wide, "gemma4_swa_kv_ring.hpp still rejects wide_slots != 1")
        else:
            # Verify the tracked gap is genuinely still present (reminds devs to flip to SUPPORTED once fixed!)
            self.assertTrue(swa_rejects_wide or "2 * ring_cap" in swa_src)

        # 2) Gemma-4 multi-slot MTP
        g4_mtp_single_only = "Gemma-4 MTP drafting runs one sequence" in eng_src
        if CAPABILITY_MATRIX["gemma4"]["multi_slot_mtp"] == "SUPPORTED":
            self.assertFalse(g4_mtp_single_only, "b70_engine.cpp still restricts Gemma-4 MTP to --slots 1")
        else:
            self.assertTrue(g4_mtp_single_only)

        # 3) Gemma-4 multi-slot vision
        g4_vis_single_only = 'gemma4uv image prefill requires --slots 1' in g4_src
        if CAPABILITY_MATRIX["gemma4"]["multi_slot_vision"] == "SUPPORTED":
            self.assertFalse(g4_vis_single_only)
        else:
            self.assertTrue(g4_vis_single_only)

    def test_windows_vmm_paged_kv_cell_matches_device_hpp(self) -> None:
        dev_src = _read("include/runtime/device.hpp")
        ze_src = _read("include/runtime/ze_dyn_loader.hpp")
        vmm_src = _read("include/runtime/xe2_vmm_kv.hpp")

        # Confirm ZeDynLoader + xe2_vmm_kv.hpp are already cross-platform Win32-ready
        self.assertIn('LoadLibraryA("ze_loader.dll")', ze_src)
        self.assertIn("ZeDynLoader library;", vmm_src)

        # Check whether B70_HAS_L0_BCS_INTEROP is still gated behind #if defined(__linux__)
        linux_gated_bcs = bool(
            re.search(r"#if\s+defined\(__linux__\)\s*\n\s*#include\s+<dlfcn\.h>\s*\n\s*#define\s+B70_HAS_L0_BCS_INTEROP", dev_src)
        )
        if CAPABILITY_MATRIX["gemma4"]["windows_vmm_paged_kv"] == "SUPPORTED":
            self.assertFalse(linux_gated_bcs, "device.hpp still gates B70_HAS_L0_BCS_INTEROP on __linux__")
        else:
            self.assertTrue(
                linux_gated_bcs,
                "B70_HAS_L0_BCS_INTEROP is no longer Linux-gated in device.hpp! Update CAPABILITY_MATRIX to SUPPORTED.",
            )

    def test_other_flagship_single_slot_gaps_match_source(self) -> None:
        eng_src = _read("tools/b70_engine.cpp")
        ds_src = _read("src/models/deepseek41_graph.hpp")
        dense_src = _read("src/models/dense_graph.hpp")

        if CAPABILITY_MATRIX["qwen35"]["multi_slot_mtp"] != "SUPPORTED":
            self.assertIn("MTP drafting runs one sequence (--slots 1", eng_src)
        if CAPABILITY_MATRIX["deepseek41"]["multi_slot_mtp"] != "SUPPORTED":
            self.assertIn("DSpark --draft requires --slots 1", ds_src)
        if CAPABILITY_MATRIX["dense"]["multi_slot_mtp"] != "SUPPORTED":
            self.assertIn("bool supports_prompt_lookup() const override { return wide_slots == 1; }", dense_src)

    def test_no_untracked_linux_only_guards_in_arcane_sources(self) -> None:
        """Fail CI if any new `#if.*__linux__` guard appears outside tracked OS shims/allowlist."""
        pat = re.compile(r"^\s*#\s*(?:if|ifdef|elif)\b[^\n]*\b__linux__\b")
        untracked: list[str] = []
        for sub in ("include", "src", "tools"):
            base = ARCANE_ROOT / sub
            if not base.is_dir():
                continue
            for fp in sorted(base.rglob("*")):
                if fp.suffix not in (".h", ".hpp", ".c", ".cpp"):
                    continue
                rel = fp.relative_to(ARCANE_ROOT).as_posix()
                if rel in LINUX_GUARD_ALLOWLIST:
                    continue
                text = fp.read_text(encoding="utf-8", errors="replace")
                for lineno, line in enumerate(text.splitlines(), 1):
                    if pat.search(line):
                        untracked.append(f"{rel}:{lineno}: {line.strip()}")
                        break
        self.assertEqual(
            untracked,
            [],
            "Untracked #if __linux__ feature guard(s) found (add Win32 parity or document in LINUX_GUARD_ALLOWLIST):\n"
            + "\n".join(untracked),
        )


if __name__ == "__main__":
    unittest.main()
