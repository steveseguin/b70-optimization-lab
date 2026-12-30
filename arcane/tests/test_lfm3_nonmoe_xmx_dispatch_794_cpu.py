#!/usr/bin/env python3
"""Issue #794 read-only host audit & dispatch extraction test for LFM3 non-MoE XMX.

Pure-stdlib, deterministic, offline CPU ``unittest`` suite (zero GPU, zero
subprocess, zero ``time.sleep``, Windows + WSL Linux portable).

Audit Scope
===========
1. ``arcane/src/models/lfm3_graph.hpp``:
   - ``Lfm3Graph::launch_gemm`` wrapper (non-MoE projection entry point)
   - ``Lfm3Graph::set_quality_mode`` (Lossless vs Balanced; Speed rejected)
   - ``Lfm3Graph::forward_rows`` (``VerifyScope`` policy & ``lm_head`` launch)
   - ``Lfm3Graph::run_layers`` non-MoE projection sites:
     * ShortConv: ``wconv_in`` (3*E x E), ``wconv_out`` (E x E)
     * Attention: ``wq`` (E x E), ``wk``/``wv`` (kv_dim x E),
       ``w_head_gate`` (n_heads x E), ``wo`` (E x E)
     * MoE router (non-expert): ``w_router`` (n_experts x E)
     * Dense FFN: fused ``launch_gemv_q8p_gate_up_r2`` (M in {1,2}) vs
       unfused ``wgate``/``wup`` (FF x E) and ``wdown`` (E x FF)
     * Output head: ``lm_head`` (vocab_size x E) in ``forward_rows`` & ``draft_dspark``
   - ``Lfm3Graph::matrix`` (22 admitted GGUF weight formats) and
     ``repack_planar_weights`` (+4 planar formats: ``Q8_0_P``, ``Q6_K_P``,
     ``Q5_K_P``, ``Q4_K_P``; ``w_router`` excluded from repacking).

2. ``arcane/include/kernels/dpas/xe2_gemv.hpp`` (non-``B70_XE_LPG`` Xe2 path):
   - ``launch_gemm`` XMX DPAS gate (``use_xmx && !df2_esimd_m8 && !prefer_simd_wide
     && Md >= 8 && (N >= 16)``), sub-gates, K-alignment predicates, pointer-alignment
     predicates, ``dispatch_xmx_wide`` / ``dispatch_xmx_small_n`` tile/ksplit rules,
     ``launch_gemv_kpar`` small-N fallback, ``gemv_mr_supported``, and scalar/SIMT
     fallbacks.
   - ``XmxExactGemmKernel`` precision contract:
     * ``USE_FP16 = FORCE_FP16 && xmx_wtype_uses_fp16(WType)``
     * ``A_PARTS = (WType == GGML_F32 || (!USE_FP16 && WType == GGML_NVFP4))
       ? 3 : (USE_FP16 ? 1 : 2)``
   - ``launch_gemm_normed_xmx`` fast 1-part FP16 / ``reuse_p`` XMX path (present in
     ``xe2_gemv.hpp`` at ``M >= 33 && N >= 128`` for ``Q8_0_P`` / ``Q8_0`` / ``BF16``,
     currently UNCALLED by ``lfm3_graph.hpp``).
   - Header purity: zero ``getenv`` calls anywhere in ``xe2_gemv.hpp``.

Issue #794 Current Gaps & Opportunities Documented by This Audit
================================================================
A. **Fast 1-part FP16 / ESIMD XMX & ``reuse_p`` unused by LFM3 non-MoE projections**:
   ``Lfm3Graph::launch_gemm`` always calls ``::b70::launch_gemm(..., reuse_p=false,
   wide_fp32=false, fp16_policy=std::nullopt, ...)`` and NEVER calls
   ``launch_gemm_normed_xmx``. Consequently:
   - ``EsimdXmxQ8PFp16Kernel`` (requires ``WType == GGML_Q8_0_P && FORCE_FP16``) is
     NEVER reached for LFM3 non-MoE projections, even in ``Balanced`` prefill at
     ``M >= 33`` where inputs (``d_norm``) are already RMSNormed O(1) tensors.
   - ``reuse_p`` is always ``false``, so ``launch_xmx_split_x`` runs redundantly on
     ``d_norm`` for ``wq``/``wk``/``wv`` (3x) and dense ``wgate``/``wup`` (2x).
   - Note hazard in ``xe2_gemv.hpp::launch_gemm_normed_xmx``: it checks raw
     ``M >= 33`` rather than ``plan.family_rows(M) >= 33``; any future caller MUST
     explicitly guard ``!verify_mode_on()`` and ``quality_mode_ != Lossless``.

B. **Lossless precision / mode-gating asymmetry vs MoE experts**:
   Unlike MoE experts (which block XMX/DPAS in Lossless via ``q8p_moe_dpas()`` and
   ``lfm3_raw_moe_exact_fp32``), ``Lfm3Graph::launch_gemm`` does NOT pass
   ``quality_mode_`` or ``fp16_policy = false`` in Lossless mode:
   - At ``M >= 8`` in ``Lossless`` prefill (``verifying=False``, ``outer_verify=False``),
     ``plan.verify`` is ``False`` (``Md == M``), so ``Q8_0_P`` / ``Q8_0`` / ``BF16`` /
     ``F16`` / ``Q4_K(_P)`` / ``Q5_K(_P)`` / ``Q6_K(_P)`` enter 2-part BF16 XMX
     (``A_PARTS=2``, 16-bit mantissa split) rather than 3-part FP32 or serial GEMV.
   - Worse, because ``fp16_policy = std::nullopt`` defaults to
     ``allow_fp16 = (wtype != GGML_IQ1_S)``, ``GGML_IQ3_S`` and ``GGML_IQ4_XS`` enter
     1-part FP16 clamped XMX (``launch_xmx_split_x<1>`` -> ``sycl::half``) at
     ``M >= 64`` even in ``Lossless`` prefill! (``GGML_IQ1_S`` stays blocked.)

C. **Speculative verify ``M = 8`` divergence between Lossless and Balanced**:
   ``VerifyScope`` in ``forward_rows`` is
   ``outer_verify || (verifying && quality_mode_ == QualityMode::Lossless) || M == 1``.
   - In ``Lossless`` verify at ``M = 8`` (1 anchor + 7 DSpark/lookup drafts),
     ``plan.verify = True`` -> ``Md = 1`` -> stays on serial-equivalent GEMV.
   - In ``Balanced`` verify at ``M = 8`` (full ``kVerifyChunkMax``),
     ``plan.verify = False`` -> ``Md = 8`` -> enters XMX DPAS (while ``M = 2..7``
     stay on GEMV because ``Md < 8``).

D. **Small-N / short-K ``prefer_simd_wide`` cutoff at ``M = 32`` vs ``M = 33``**:
   ``w_router`` (``N <= 256, K <= 2048``) and ``w_head_gate`` (``N <= 256, K <= 2048``)
   stay on SIMD16 ``gemv_kpar`` / ``gemv_mr`` for ``M <= 32`` (``simd_wide_max = 32``)
   and flip to XMX small-N at ``M >= 33`` (``M = 33, 64, 102``).

E. **Formats with zero XMX coverage (12 of 26 LFM3 non-MoE formats)**:
   ``Q4_0``, ``Q5_0``, ``Q2_K``, ``Q3_K``, ``IQ4_NL``, ``MXFP4``, ``IQ1_S`` (under
   ``fp16_policy=nullopt``), ``IQ1_M``, ``IQ2_XXS``, ``IQ2_XS``, ``IQ2_S``,
   ``IQ3_XXS`` ALWAYS fall back to SIMT/scalar GEMV even at ``M = 64, 102``.
   ``NVFP4`` falls back to GEMV for ``M <= 16`` (requires ``Md >= 17``), and
   ``IQ3_S`` / ``IQ4_XS`` fall back for ``M < 64`` (require ``Md >= 64``).

Preconditions for Future Live Card 0 Qualification
==================================================
Before enabling any new non-MoE XMX path (such as ``launch_gemm_normed_xmx`` or
new quant XMX kernels) on Card 0 (Arc Pro B70 / Xe2 BMG):
1. Gate any 1-part FP16 or lossy rounding path strictly on
   ``quality_mode_ != QualityMode::Lossless && !verify_mode_on()`` (never rely on
   ``fp16_policy = std::nullopt`` in Lossless).
2. Enforce exact alignment preconditions per format:
   - ``Q8_0_P``: ``K % 64 == 0`` (and ``K % 256 == 0``, 64B-aligned ``W``/``dP`` for
     ESIMD FP16 XMX); ``Q8_0`` / ``BF16`` / ``F16``: ``K % 32 == 0``;
   - ``F32``: ``K % 32 == 0`` and 16B-aligned ``W``;
   - ``NVFP4``: ``K % 64 == 0``, ``Md >= 17``, 4B-aligned ``W``;
   - ``Q4_K(_P)`` / ``Q5_K(_P)`` / ``Q6_K(_P)``: ``K % 256 == 0``;
   - ``IQ1_S`` / ``IQ3_S`` / ``IQ4_XS``: ``K % 256 == 0``, ``Md >= 64``, 4B-aligned
     ``X``/``Y``/``bias``, in-order queue;
   - All XMX paths: ``N >= 16``, ``M > 0``, ``Md = plan.family_rows(M) >= 8``.
3. Run lossless bit-exactness verification (``M=1`` serial decode vs speculative
   verify ``M=2..8``) and Balanced perplexity/logit-drift checks on Card 0.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import unittest


REPO_ROOT = Path(__file__).resolve().parents[2]
LFM3_GRAPH_HPP = REPO_ROOT / "arcane" / "src" / "models" / "lfm3_graph.hpp"
XE2_GEMV_HPP = REPO_ROOT / "arcane" / "include" / "kernels" / "dpas" / "xe2_gemv.hpp"
KERNEL_PLAN_TYPES_HPP = REPO_ROOT / "arcane" / "include" / "runtime" / "kernel_plan_types.hpp"
Q8P_GATE_UP_HPP = REPO_ROOT / "arcane" / "src" / "models" / "xe2_q8p_gate_up_r2.hpp"


# ---------------------------------------------------------------------------
# Pure-stdlib C++ comment stripping & balanced-brace block extraction
# ---------------------------------------------------------------------------

def strip_cpp_comments(source: str) -> str:
    """Strip C++ // and /* */ comments while preserving string/char literals."""
    out: list[str] = []
    i = 0
    n = len(source)
    while i < n:
        ch = source[i]
        nxt = source[i + 1] if i + 1 < n else ""
        # String or char literal
        if ch in ('"', "'"):
            quote = ch
            out.append(ch)
            i += 1
            while i < n:
                c = source[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(source[i + 1])
                    i += 2
                    continue
                i += 1
                if c == quote:
                    break
            continue
        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Block comment (preserve newlines for debuggability)
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (source[i] == "*" and source[i + 1] == "/"):
                if source[i] == "\n":
                    out.append("\n")
                i += 1
            i += 2
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def extract_function_block(source: str, signature_prefix: str) -> str:
    """Extract a brace-delimited C++ function/struct body starting at signature_prefix."""
    idx = source.index(signature_prefix)
    # Walk past parameter list if present before finding opening '{'.
    scan = idx + len(signature_prefix)
    if "(" in signature_prefix:
        p_open = source.index("(", idx)
        p_depth = 0
        for i in range(p_open, len(source)):
            if source[i] == "(":
                p_depth += 1
            elif source[i] == ")":
                p_depth -= 1
                if p_depth == 0:
                    scan = i + 1
                    break
    brace = source.index("{", scan)
    depth = 0
    for i in range(brace, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if depth == 0:
                return source[idx : i + 1]
    raise ValueError(f"Unbalanced braces for {signature_prefix!r}")


def extract_xe2_branch_of_launch_gemm(stripped_gemv: str) -> str:
    """Return the non-B70_XE_LPG (#else .. #endif) body of ::b70::launch_gemm."""
    fn = extract_function_block(stripped_gemv, "inline void launch_gemm(")
    ifdef_pos = fn.index("#ifdef B70_XE_LPG")
    else_pos = fn.index("#else", ifdef_pos)
    endif_pos = fn.rindex("#endif")
    return fn[else_pos:endif_pos]


def normalize_ws(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


# ---------------------------------------------------------------------------
# Exact LFM3 Non-MoE Weight Formats, Shapes, and Extracted Dispatch Model
# ---------------------------------------------------------------------------

# All 22 GGUF weight formats admitted by Lfm3Graph::matrix() (lfm3_graph.hpp)
LFM3_RAW_MATRIX_FORMATS: tuple[str, ...] = (
    "GGML_Q8_0",
    "GGML_Q4_0",
    "GGML_Q4_K",
    "GGML_Q5_K",
    "GGML_Q6_K",
    "GGML_IQ4_NL",
    "GGML_IQ4_XS",
    "GGML_F16",
    "GGML_BF16",
    "GGML_F32",
    "GGML_Q2_K",
    "GGML_Q3_K",
    "GGML_IQ1_S",
    "GGML_NVFP4",
    "GGML_Q5_0",
    "GGML_IQ1_M",
    "GGML_IQ2_XXS",
    "GGML_IQ2_XS",
    "GGML_IQ2_S",
    "GGML_IQ3_XXS",
    "GGML_IQ3_S",
    "GGML_MXFP4",
)

# 4 planar weight formats produced by Lfm3Graph::repack_planar_weights()
LFM3_PLANAR_MATRIX_FORMATS: tuple[str, ...] = (
    "GGML_Q8_0_P",
    "GGML_Q6_K_P",
    "GGML_Q5_K_P",
    "GGML_Q4_K_P",
)

LFM3_ALL_NONMOE_FORMATS: tuple[str, ...] = (
    LFM3_RAW_MATRIX_FORMATS + LFM3_PLANAR_MATRIX_FORMATS
)

UNSUPPORTED_LFM3_FORMATS: tuple[str, ...] = (
    "GGML_Q4_1",
    "GGML_Q5_1",
    "GGML_Q8_1",
    "GGML_Q4_0_P",
    "GGML_XEBIT4",
    "GGML_UNKNOWN_999",
)

# Formats where xe2_gemv.hpp::gemv_mr_supported<WType>() == true
GEMV_MR_SUPPORTED_FORMATS: frozenset[str] = frozenset({
    "GGML_Q8_0_P", "GGML_Q8_0",
    "GGML_Q4_K", "GGML_Q5_K", "GGML_Q6_K",
    "GGML_Q4_K_P", "GGML_Q5_K_P", "GGML_Q6_K_P",
    "GGML_BF16", "GGML_F16", "GGML_F32", "GGML_NVFP4",
})

# Formats routed to try_launch_iquant_gemm in launch_gemm switch
IQUANT_GEMM_SWITCH_FORMATS: frozenset[str] = frozenset({
    "GGML_IQ1_S", "GGML_IQ1_M",
    "GGML_IQ2_XXS", "GGML_IQ2_XS", "GGML_IQ2_S",
    "GGML_IQ3_XXS", "GGML_IQ3_S",
})

# Formats with K-split support in dispatch_xmx_wide / dispatch_xmx_small_n
XMX_KSPLIT_FORMATS: frozenset[str] = frozenset({
    "GGML_Q8_0_P", "GGML_Q8_0", "GGML_Q5_K", "GGML_F32", "GGML_BF16", "GGML_NVFP4",
})

# Formats with xmx_wtype_uses_fp16(wt) == true
XMX_FP16_CAPABLE_FORMATS: frozenset[str] = frozenset({
    "GGML_Q8_0_P", "GGML_Q8_0",
    "GGML_Q4_K", "GGML_Q5_K", "GGML_Q6_K",
    "GGML_Q4_K_P", "GGML_Q5_K_P", "GGML_Q6_K_P",
    "GGML_IQ1_S", "GGML_IQ1_M",
    "GGML_IQ2_XXS", "GGML_IQ2_XS", "GGML_IQ2_S",
    "GGML_IQ3_XXS", "GGML_IQ3_S",
})

# Canonical M sweep required by Issue #794 audit
MATRIX_M_VALUES: tuple[int, ...] = (1, 8, 32, 33, 64, 102)

# Canonical LFM3 / LFM2.5-24B-A2B non-MoE projection shapes (N, K)
LFM3_PROJECTION_SHAPES: dict[str, tuple[int, int]] = {
    "wconv_in":    (6144, 2048),    # 3 * E, E
    "wconv_out":   (2048, 2048),    # E, E
    "wq":          (2048, 2048),    # E, E
    "wk_hd64":     (512,  2048),    # kv_dim (8 * 64), E (LFM2.5)
    "wv_hd64":     (512,  2048),    # kv_dim (8 * 64), E (LFM2.5)
    "wk_hd128":    (1024, 2048),    # kv_dim (8 * 128), E (LFM3)
    "wv_hd128":    (1024, 2048),    # kv_dim (8 * 128), E (LFM3)
    "w_head_gate": (32,   2048),    # n_heads, E (LFM3 optional)
    "wo":          (2048, 2048),    # E, E
    "w_router":    (32,   2048),    # n_experts, E (never repacked)
    "wgate":       (8192, 2048),    # n_ff, E (dense layers)
    "wup":         (8192, 2048),    # n_ff, E (dense layers)
    "wdown":       (2048, 8192),    # E, n_ff (dense layers)
    "lm_head":     (128000, 2048),  # vocab_size, E
}

MAX_PREFILL_CHUNK = 256
K_VERIFY_CHUNK_MAX = 8


@dataclass(frozen=True)
class GemvPlanModel:
    """Mirrors b70::GemvPlan defaults in runtime/kernel_plan_types.hpp."""
    xmx_prefill: bool = True
    esimd_decode: bool = True
    esimd_xmx: bool = True
    df2_esimd_m8: bool = True
    simd_wide_max: int = 32
    iq4xs_dec_fast: bool = True
    gguf_fast_esimd: bool = True
    verify: bool = False
    verify_chunk: int = K_VERIFY_CHUNK_MAX

    def family_rows(self, m: int) -> int:
        return 1 if (self.verify and m > 1) else m


@dataclass(frozen=True)
class DispatchDecision:
    """Exact pure-host dispatch outcome for a single LFM3 non-MoE projection."""
    backend: str            # e.g. "xmx_dpas", "xmx_dpas_ksplit", "xmx_iquant_fp16", "gemv_kpar", ...
    uses_xmx: bool
    precision_class: str    # "FP32_EXACT", "XMX_3PART_BF16_EXACT", "XMX_2PART_BF16_ROUNDED", "XMX_1PART_FP16_CLAMPED"
    effective_verify: bool
    family_m: int           # Md = plan.family_rows(M)
    mt: int | None = None
    nsg: int | None = None
    k_splits: int = 1
    a_parts: int | None = None
    reason: str = ""


def lfm3_set_quality_mode_accepted(
    mode: str,
    *,
    cur_pos: int = 0,
    q8_kv: bool = False,
    tied_emb_q8p: bool = False,
) -> bool:
    """Mirrors Lfm3Graph::set_quality_mode (lfm3_graph.hpp:863-869)."""
    if cur_pos != 0:
        return False
    if mode not in ("lossless", "balanced"):
        return False
    if q8_kv and mode == "lossless":
        return False
    if tied_emb_q8p and mode == "lossless":
        return False
    return True


def lfm3_effective_verify(
    mode: str,
    path: str,
    m: int,
    *,
    outer_verify: bool = False,
) -> bool:
    """Mirrors VerifyScope in Lfm3Graph::forward_rows (lfm3_graph.hpp:1378-1379):
    ``VerifyScope scope(outer_verify || (verifying && quality_mode_ == QualityMode::Lossless) || M == 1);``
    """
    if path not in ("prefill", "decode", "verify"):
        raise ValueError(f"Unknown execution path: {path!r}")
    verifying = (path == "verify")
    return bool(outer_verify or (verifying and mode == "lossless") or (m == 1))


def can_launch_q8p_gate_up_r2_host(
    m: int,
    gate_type: str,
    up_type: str,
    n: int,
    k: int,
    *,
    q8p_gate_up_fused: bool = True,
    ptr_aligned_16: bool = True,
    buffers_overlap: bool = False,
) -> bool:
    """Mirrors Lfm3Graph dense gate+up check + can_launch_q8p_gate_up_r2."""
    if not q8p_gate_up_fused:
        return False
    if m not in (1, 2):
        return False
    if gate_type != "GGML_Q8_0_P" or up_type != "GGML_Q8_0_P":
        return False
    if n < 4096 or k < 2048 or (k % 256) != 0:
        return False
    if not ptr_aligned_16 or buffers_overlap:
        return False
    return True


def xmx_a_parts(wtype: str, force_fp16: bool = False) -> int:
    """Mirrors XmxExactGemmKernel::A_PARTS in xe2_gemv.hpp:2799-2800."""
    use_fp16 = force_fp16 and (wtype in XMX_FP16_CAPABLE_FORMATS)
    if wtype == "GGML_F32" or ((not use_fp16) and wtype == "GGML_NVFP4"):
        return 3
    return 1 if use_fp16 else 2


def _precision_for_xmx_parts(a_parts: int) -> str:
    if a_parts == 3:
        return "XMX_3PART_BF16_EXACT"
    if a_parts == 2:
        return "XMX_2PART_BF16_ROUNDED"
    return "XMX_1PART_FP16_CLAMPED"


def _dispatch_xmx_wide(wtype: str, n: int, k: int, m: int, eff_verify: bool, md: int) -> DispatchDecision:
    parts = xmx_a_parts(wtype, force_fp16=False)
    prec = _precision_for_xmx_parts(parts)
    mt_small = 4 if m >= 32 else (2 if m >= 16 else 1)
    if m <= 32:
        if wtype in XMX_KSPLIT_FORMATS:
            blk_min = 256 if wtype == "GGML_Q5_K" else 64
            if n < 4096 and k >= 2048 and (k % (4 * blk_min) == 0):
                return DispatchDecision(
                    backend="xmx_dpas_ksplit_wide",
                    uses_xmx=True,
                    precision_class=prec,
                    effective_verify=eff_verify,
                    family_m=md,
                    mt=mt_small,
                    nsg=2,
                    k_splits=4,
                    a_parts=parts,
                    reason="wide_batch_ksplit_m_le_32",
                )
        nsg = 8 if n >= 16384 else (4 if n >= 4096 else 2)
        return DispatchDecision(
            backend="xmx_dpas_wide",
            uses_xmx=True,
            precision_class=prec,
            effective_verify=eff_verify,
            family_m=md,
            mt=mt_small,
            nsg=nsg,
            k_splits=1,
            a_parts=parts,
            reason="wide_batch_m_le_32",
        )
    return DispatchDecision(
        backend="xmx_dpas_wide",
        uses_xmx=True,
        precision_class=prec,
        effective_verify=eff_verify,
        family_m=md,
        mt=4,
        nsg=8,
        k_splits=1,
        a_parts=parts,
        reason="prefill_m_ge_33",
    )


def _dispatch_xmx_small_n(wtype: str, n: int, k: int, m: int, eff_verify: bool, md: int) -> DispatchDecision:
    parts = xmx_a_parts(wtype, force_fp16=False)
    prec = _precision_for_xmx_parts(parts)
    mt_small = 4 if m >= 32 else (2 if m >= 16 else 1)
    if wtype in XMX_KSPLIT_FORMATS:
        if m >= 33 and n <= 512 and k >= 4096 and (k % 2048 == 0):
            ks = 8 if k >= 8192 else 4
            return DispatchDecision(
                backend="xmx_dpas_ksplit_small_n",
                uses_xmx=True,
                precision_class=prec,
                effective_verify=eff_verify,
                family_m=md,
                mt=2,
                nsg=4,
                k_splits=ks,
                a_parts=parts,
                reason="small_n_ksplit_m_ge_33_k_ge_4096",
            )
        if m <= 32 and n <= 512 and k >= 4096 and (k % 2048 == 0):
            ks = 16 if k >= 8192 else 8
            return DispatchDecision(
                backend="xmx_dpas_ksplit_small_n",
                uses_xmx=True,
                precision_class=prec,
                effective_verify=eff_verify,
                family_m=md,
                mt=mt_small,
                nsg=2,
                k_splits=ks,
                a_parts=parts,
                reason="small_n_ksplit_m_le_32_k_ge_4096",
            )
        if m <= 32 and n <= 512 and k >= 2048 and (k % 1024 == 0):
            blk_min = 256 if wtype == "GGML_Q5_K" else 64
            ks = 16 if n <= 256 else 8
            while ks > 1 and (k % (ks * blk_min)) != 0:
                ks >>= 1
            if ks > 1:
                return DispatchDecision(
                    backend="xmx_dpas_ksplit_small_n",
                    uses_xmx=True,
                    precision_class=prec,
                    effective_verify=eff_verify,
                    family_m=md,
                    mt=mt_small,
                    nsg=2,
                    k_splits=ks,
                    a_parts=parts,
                    reason="small_n_ksplit_m_le_32_k_ge_2048",
                )
        if wtype in ("GGML_F32", "GGML_BF16", "GGML_NVFP4"):
            if m >= 33 and n <= 512 and k >= 2048 and (k % 1024 == 0):
                return DispatchDecision(
                    backend="xmx_dpas_ksplit_small_n",
                    uses_xmx=True,
                    precision_class=prec,
                    effective_verify=eff_verify,
                    family_m=md,
                    mt=2,
                    nsg=4,
                    k_splits=4,
                    a_parts=parts,
                    reason="small_n_ksplit_m_ge_33_k_ge_2048_fp",
                )
    if m >= 33:
        mt = 2 if n >= 128 else 1
        return DispatchDecision(
            backend="xmx_dpas_small_n",
            uses_xmx=True,
            precision_class=prec,
            effective_verify=eff_verify,
            family_m=md,
            mt=mt,
            nsg=4,
            k_splits=1,
            a_parts=parts,
            reason="small_n_m_ge_33",
        )
    return DispatchDecision(
        backend="xmx_dpas_small_n",
        uses_xmx=True,
        precision_class=prec,
        effective_verify=eff_verify,
        family_m=md,
        mt=mt_small,
        nsg=2,
        k_splits=1,
        a_parts=parts,
        reason="small_n_m_le_32",
    )


def dispatch_xe2_launch_gemm(
    wtype: str,
    n: int,
    k: int,
    m: int,
    *,
    plan: GemvPlanModel = GemvPlanModel(),
    wide_fp32: bool = False,
    fp16_policy: bool | None = None,
    drafter: bool = False,
    w_addr: int = 64,
    x_addr: int = 64,
    y_addr: int = 64,
) -> DispatchDecision:
    """Faithful pure-host mirror of ``::b70::launch_gemm`` (non-``B70_XE_LPG``)
    in ``arcane/include/kernels/dpas/xe2_gemv.hpp`` lines 9705-10052.
    """
    if m <= 0:
        raise ValueError(f"M must be positive (got {m})")
    if n <= 0 or k <= 0:
        raise ValueError(f"N and K must be positive (got N={n}, K={k})")
    if wtype == "GGML_XEBIT4":
        return DispatchDecision(
            backend="xebit4_gemm",
            uses_xmx=False,
            precision_class="XEBIT4_SPECIAL",
            effective_verify=plan.verify,
            family_m=plan.family_rows(m),
            reason="xebit4_dedicated_path",
        )
    valid_gemm_types = set(LFM3_ALL_NONMOE_FORMATS) | {"GGML_Q4_0_P"}
    if wtype not in valid_gemm_types:
        raise ValueError(f"launch_gemm unsupported type: {wtype}")

    allow_fp16 = (wtype != "GGML_IQ1_S") if fp16_policy is None else fp16_policy
    md = plan.family_rows(m)
    df2_esimd_m8 = (
        m <= 8
        and plan.df2_esimd_m8
        and drafter
        and (
            wtype == "GGML_Q4_0_P"
            or (plan.esimd_decode and wtype in ("GGML_Q8_0_P", "GGML_BF16"))
        )
    )
    eff_simd_max = max(plan.simd_wide_max, 64) if wide_fp32 else plan.simd_wide_max
    prefer_simd_wide = (md <= eff_simd_max) and (
        (n <= 256 and k <= 2048) or (k <= 512 and n <= 2048)
    )

    # 1. Xe2 XMX DPAS gate (xe2_gemv.hpp:9726-9865)
    if plan.xmx_prefill and (not df2_esimd_m8) and (not prefer_simd_wide) and md >= 8 and n >= 16:
        # 1a. I-quant FP16 XMX (Md >= 64, K % 256 == 0, 4B aligned X/Y)
        if allow_fp16 and wtype in ("GGML_IQ1_S", "GGML_IQ3_S", "GGML_IQ4_XS") and md >= 64:
            if (k % 256 == 0) and ((x_addr & 3) == 0) and ((y_addr & 3) == 0):
                return DispatchDecision(
                    backend="xmx_iquant_fp16",
                    uses_xmx=True,
                    precision_class="XMX_1PART_FP16_CLAMPED",
                    effective_verify=plan.verify,
                    family_m=md,
                    mt=2,
                    nsg=8,
                    k_splits=1,
                    a_parts=1,
                    reason="iquant_xmx_fp16_md_ge_64",
                )

        # 1b. K % 32 == 0 exact-split XMX DPAS (FORCE_FP16 = false)
        if k % 32 == 0:
            if wtype == "GGML_Q8_0_P" and (k % 64 == 0):
                return (_dispatch_xmx_small_n if n <= 512 else _dispatch_xmx_wide)(
                    wtype, n, k, m, plan.verify, md
                )
            if wtype == "GGML_Q8_0":
                return (_dispatch_xmx_small_n if n <= 512 else _dispatch_xmx_wide)(
                    wtype, n, k, m, plan.verify, md
                )
            if wtype == "GGML_F32" and ((w_addr & 15) == 0):
                return (_dispatch_xmx_small_n if n <= 512 else _dispatch_xmx_wide)(
                    wtype, n, k, m, plan.verify, md
                )
            if wtype in ("GGML_BF16", "GGML_F16"):
                return (_dispatch_xmx_small_n if n <= 512 else _dispatch_xmx_wide)(
                    wtype, n, k, m, plan.verify, md
                )

        # 1c. K % 64 == 0 NVFP4 XMX DPAS (Md >= 17, 4B-aligned W)
        if k % 64 == 0:
            if wtype == "GGML_NVFP4" and md >= 17 and ((w_addr & 3) == 0):
                return (_dispatch_xmx_small_n if n <= 512 else _dispatch_xmx_wide)(
                    wtype, n, k, m, plan.verify, md
                )

        # 1d. K % 256 == 0 K-quant XMX DPAS
        if k % 256 == 0:
            if wtype in ("GGML_Q4_K", "GGML_Q4_K_P", "GGML_Q6_K", "GGML_Q6_K_P"):
                return _dispatch_xmx_wide(wtype, n, k, m, plan.verify, md)
            if wtype in ("GGML_Q5_K", "GGML_Q5_K_P"):
                return (_dispatch_xmx_small_n if n <= 512 else _dispatch_xmx_wide)(
                    wtype, n, k, m, plan.verify, md
                )

    # 2. Small-N K-parallel GEMV fallback (xe2_gemv.hpp:9868-9877)
    kpar_m_max = max(eff_simd_max, 7)
    if md <= kpar_m_max and n <= 512 and k >= 512:
        if (
            (wtype == "GGML_Q8_0_P" and k % 64 == 0)
            or (wtype == "GGML_Q8_0" and k % 32 == 0)
            or wtype in ("GGML_F32", "GGML_BF16", "GGML_F16")
            or (wtype == "GGML_Q5_K" and k % 256 == 0)
        ):
            return DispatchDecision(
                backend="gemv_kpar",
                uses_xmx=False,
                precision_class="FP32_EXACT",
                effective_verify=plan.verify,
                family_m=md,
                reason="small_n_kpar_gemv",
            )

    # 3. Switch fallbacks (xe2_gemv.hpp:9935-10052)
    if wtype == "GGML_Q4_0_P":
        if (
            n < 32 or (n % 32) != 0 or k < 256 or (k % 256) != 0
            or (w_addr & 15) != 0 or (x_addr & 15) != 0 or (y_addr & 15) != 0
        ):
            raise ValueError("launch_gemm Q4_0_P alignment/shape requirement failed")
        return DispatchDecision(
            backend="gemv_q40p_esimd",
            uses_xmx=False,
            precision_class="FP32_EXACT",
            effective_verify=plan.verify,
            family_m=md,
            reason="q40p_esimd_fallback",
        )

    if wtype in ("GGML_Q8_0_P", "GGML_Q6_K_P", "GGML_Q5_K_P", "GGML_Q4_K_P"):
        max_mr = 16 if wtype in ("GGML_Q4_K_P", "GGML_Q5_K_P") else 32
        chunk = min(m, plan.verify_chunk) if plan.verify else (32 if (m >= 32 and max_mr >= 32) else (16 if m >= 16 else (8 if m >= 8 else m)))
        if wtype == "GGML_Q8_0_P" and 1 <= chunk <= K_VERIFY_CHUNK_MAX:
            m1_shape_ok = (chunk > 1 and not plan.verify) or (n >= 4096) or (k <= 1024)
            if (
                plan.esimd_decode
                and (chunk <= 4 or plan.verify or (plan.df2_esimd_m8 and drafter))
                and m1_shape_ok
                and n >= 1024
                and (k % 256) == 0
                and (w_addr & 15) == 0
                and (x_addr & 15) == 0
            ):
                return DispatchDecision(
                    backend="gemv_q8p_esimd",
                    uses_xmx=False,
                    precision_class="FP32_EXACT",
                    effective_verify=plan.verify,
                    family_m=md,
                    reason="q8p_esimd_decode_or_verify",
                )
        return DispatchDecision(
            backend="gemv_mr_planar",
            uses_xmx=False,
            precision_class="FP32_EXACT",
            effective_verify=plan.verify,
            family_m=md,
            reason="planar_gemv_mr_fallback",
        )

    if wtype == "GGML_Q6_K":
        if (
            1 <= m <= 8
            and md <= 8
            and plan.gguf_fast_esimd
            and k == 2048
            and (n >= 16384 or n == 320)
            and (w_addr & 15) == 0
            and (x_addr & 15) == 0
        ):
            return DispatchDecision(
                backend="gemv_q6k_esimd_small_m",
                uses_xmx=False,
                precision_class="FP32_EXACT",
                effective_verify=plan.verify,
                family_m=md,
                reason="q6k_small_m_esimd",
            )

    if wtype in IQUANT_GEMM_SWITCH_FORMATS:
        return DispatchDecision(
            backend="iquant_gemm_simt",
            uses_xmx=False,
            precision_class="FP32_EXACT",
            effective_verify=plan.verify,
            family_m=md,
            reason="iquant_simt_lut_fallback",
        )

    if wtype == "GGML_IQ4_XS":
        if (
            plan.iq4xs_dec_fast
            and (m == 1 or plan.verify)
            and (k % 256) == 0
            and (x_addr & 15) == 0
            and (w_addr & 3) == 0
        ):
            return DispatchDecision(
                backend="gemv_iq4xs_mr",
                uses_xmx=False,
                precision_class="FP32_EXACT",
                effective_verify=plan.verify,
                family_m=md,
                reason="iq4xs_fast_mr_decode_or_verify",
            )
        return DispatchDecision(
            backend="gemm_typed_simt",
            uses_xmx=False,
            precision_class="FP32_EXACT",
            effective_verify=plan.verify,
            family_m=md,
            reason="iq4xs_typed_simt_fallback",
        )

    if wtype in GEMV_MR_SUPPORTED_FORMATS:
        w_ok = (wtype != "GGML_Q6_K") or ((w_addr & 3) == 0)
        x_ok = (x_addr & 15) == 0
        if w_ok and x_ok:
            if wtype == "GGML_NVFP4" and m == 1:
                return DispatchDecision(
                    backend="gemv_m1_r4",
                    uses_xmx=False,
                    precision_class="FP32_EXACT",
                    effective_verify=plan.verify,
                    family_m=md,
                    reason="nvfp4_m1_r4",
                )
            max_mr = 8 if wtype == "GGML_NVFP4" else (16 if wtype in ("GGML_Q4_K", "GGML_Q5_K") else 32)
            chunk = min(m, plan.verify_chunk) if plan.verify else (32 if (m >= 32 and max_mr >= 32) else (16 if (m >= 16 and max_mr >= 16) else (8 if m >= 8 else m)))
            if wtype == "GGML_BF16" and 1 <= chunk <= K_VERIFY_CHUNK_MAX:
                if (
                    plan.esimd_decode
                    and (chunk <= 4 or plan.verify or (plan.df2_esimd_m8 and drafter))
                    and n >= 1024
                    and (k % 64) == 0
                    and (w_addr & 15) == 0
                    and (x_addr & 15) == 0
                ):
                    return DispatchDecision(
                        backend="gemv_bf16_esimd",
                        uses_xmx=False,
                        precision_class="FP32_EXACT",
                        effective_verify=plan.verify,
                        family_m=md,
                        reason="bf16_esimd_decode_or_verify",
                    )
            return DispatchDecision(
                backend="gemv_mr",
                uses_xmx=False,
                precision_class="FP32_EXACT",
                effective_verify=plan.verify,
                family_m=md,
                reason="gemv_mr_fallback",
            )

    return DispatchDecision(
        backend="gemm_typed_simt",
        uses_xmx=False,
        precision_class="FP32_EXACT",
        effective_verify=plan.verify,
        family_m=md,
        reason="gemm_typed_simt_fallback",
    )


def dispatch_lfm3_nonmoe_projection(
    projection: str,
    wtype: str,
    mode: str,
    path: str,
    m: int,
    *,
    n: int | None = None,
    k: int | None = None,
    outer_verify: bool = False,
    xmx_prefill: bool = True,
    q8p_gate_up_fused: bool = True,
    drafter: bool = False,
    w_addr: int = 64,
    x_addr: int = 64,
    y_addr: int = 64,
) -> DispatchDecision:
    """Faithful pure-host mirror of Lfm3Graph non-MoE projection dispatch."""
    if wtype not in LFM3_ALL_NONMOE_FORMATS:
        raise ValueError(f"Unsupported LFM3 non-MoE weight format: {wtype}")
    if m <= 0 or m > MAX_PREFILL_CHUNK:
        raise ValueError(f"Invalid LFM3 chunk size M={m} (must be 1..{MAX_PREFILL_CHUNK})")
    if path == "verify" and m > K_VERIFY_CHUNK_MAX:
        raise ValueError(f"Invalid LFM3 verify width M={m} (must be 1..{K_VERIFY_CHUNK_MAX})")
    if path == "decode" and m != 1:
        raise ValueError(f"Single-token decode expects M=1 (got {m})")

    default_n, default_k = LFM3_PROJECTION_SHAPES[projection]
    eff_n = default_n if n is None else n
    eff_k = default_k if k is None else k

    eff_verify = lfm3_effective_verify(mode, path, m, outer_verify=outer_verify)
    plan = GemvPlanModel(xmx_prefill=xmx_prefill, verify=eff_verify)

    # Dense FFN fused Q8_0_P gate+up special case (lfm3_graph.hpp:1929-1934)
    if projection in ("wgate", "wup") and can_launch_q8p_gate_up_r2_host(
        m, wtype, wtype, eff_n, eff_k,
        q8p_gate_up_fused=q8p_gate_up_fused,
        ptr_aligned_16=((w_addr & 15) == 0 and (x_addr & 15) == 0),
    ):
        return DispatchDecision(
            backend="gemv_q8p_gate_up_r2_esimd",
            uses_xmx=False,
            precision_class="FP32_EXACT",
            effective_verify=eff_verify,
            family_m=plan.family_rows(m),
            reason="lfm3_dense_fused_q8p_gate_up_r2",
        )

    # All other non-MoE projections call Lfm3Graph::launch_gemm(..., fp16_policy=std::nullopt)
    return dispatch_xe2_launch_gemm(
        wtype, eff_n, eff_k, m,
        plan=plan,
        wide_fp32=False,
        fp16_policy=None,  # std::nullopt in lfm3_graph.hpp:1282!
        drafter=drafter,
        w_addr=w_addr,
        x_addr=x_addr,
        y_addr=y_addr,
    )


def lossless_precision_guard(mode: str, decision: DispatchDecision) -> tuple[bool, str]:
    """Precision contract guard for Issue #794 qualification.

    Returns ``(compliant, reason)``.
    In ``lossless`` mode, 1-part FP16 clamped XMX (``sycl::half``) and unverified
    2-part BF16 XMX (``A_PARTS=2``) do NOT preserve full 24-bit FP32 exactness.
    """
    if mode != "lossless":
        return (True, "non_lossless_mode_allows_xmx_rounding")
    if decision.precision_class == "FP32_EXACT":
        return (True, "fp32_exact_gemv_or_simt")
    if decision.precision_class == "XMX_3PART_BF16_EXACT":
        return (True, "3part_bf16_exact_split_24bit")
    if decision.precision_class == "XMX_1PART_FP16_CLAMPED":
        return (False, "VIOLATION: 1-part FP16 clamped XMX reached in Lossless mode (fp16_policy=std::nullopt)")
    return (False, "GAP_794: 2-part BF16 XMX (A_PARTS=2) reached in Lossless prefill without mode gate")


# ---------------------------------------------------------------------------
# Structured Current Dispatch Matrix (Issue #794 Reference Table)
# ---------------------------------------------------------------------------
# Summarizes canonical wide projection (wq/wo/wconv_out: N=2048, K=2048) XMX
# reachability across (mode, path, M, quant_family).
CURRENT_DISPATCH_MATRIX: dict[tuple[str, str, int, str], dict[str, object]] = {
    # M=1 single-token decode: NEVER XMX in any mode or format
    ("lossless", "decode", 1, "Q8_0_P"):   {"uses_xmx": False, "precision": "FP32_EXACT"},
    ("balanced", "decode", 1, "Q8_0_P"):   {"uses_xmx": False, "precision": "FP32_EXACT"},
    ("lossless", "decode", 1, "Q4_K"):     {"uses_xmx": False, "precision": "FP32_EXACT"},
    ("balanced", "decode", 1, "Q4_K"):     {"uses_xmx": False, "precision": "FP32_EXACT"},
    ("lossless", "decode", 1, "IQ4_XS"):   {"uses_xmx": False, "precision": "FP32_EXACT"},
    ("balanced", "decode", 1, "IQ4_XS"):   {"uses_xmx": False, "precision": "FP32_EXACT"},
    # M=8 speculative verify: Lossless blocks XMX (VerifyScope -> Md=1), Balanced hits XMX (Md=8)!
    ("lossless", "verify", 8, "Q8_0_P"):   {"uses_xmx": False, "precision": "FP32_EXACT"},
    ("balanced", "verify", 8, "Q8_0_P"):   {"uses_xmx": True,  "precision": "XMX_2PART_BF16_ROUNDED"},
    ("lossless", "verify", 8, "Q6_K_P"):   {"uses_xmx": False, "precision": "FP32_EXACT"},
    ("balanced", "verify", 8, "Q6_K_P"):   {"uses_xmx": True,  "precision": "XMX_2PART_BF16_ROUNDED"},
    ("lossless", "verify", 8, "F32"):      {"uses_xmx": False, "precision": "FP32_EXACT"},
    ("balanced", "verify", 8, "F32"):      {"uses_xmx": True,  "precision": "XMX_3PART_BF16_EXACT"},
    ("balanced", "verify", 8, "NVFP4"):    {"uses_xmx": False, "precision": "FP32_EXACT"},  # needs Md>=17
    ("balanced", "verify", 8, "IQ4_XS"):   {"uses_xmx": False, "precision": "FP32_EXACT"},  # needs Md>=64
    ("balanced", "verify", 8, "Q4_0"):     {"uses_xmx": False, "precision": "FP32_EXACT"},  # no XMX path
    # Prefill M=8..102: Lossless and Balanced take identical launch_gemm path (no mode gate!)
    ("lossless", "prefill", 8,   "Q8_0_P"): {"uses_xmx": True,  "precision": "XMX_2PART_BF16_ROUNDED"},
    ("balanced", "prefill", 8,   "Q8_0_P"): {"uses_xmx": True,  "precision": "XMX_2PART_BF16_ROUNDED"},
    ("lossless", "prefill", 32,  "NVFP4"):  {"uses_xmx": True,  "precision": "XMX_3PART_BF16_EXACT"},
    ("balanced", "prefill", 32,  "NVFP4"):  {"uses_xmx": True,  "precision": "XMX_3PART_BF16_EXACT"},
    ("lossless", "prefill", 33,  "Q8_0_P"): {"uses_xmx": True,  "precision": "XMX_2PART_BF16_ROUNDED"},
    ("balanced", "prefill", 33,  "Q8_0_P"): {"uses_xmx": True,  "precision": "XMX_2PART_BF16_ROUNDED"},
    ("lossless", "prefill", 33,  "IQ4_XS"): {"uses_xmx": False, "precision": "FP32_EXACT"},  # needs Md>=64
    ("lossless", "prefill", 64,  "IQ4_XS"): {"uses_xmx": True,  "precision": "XMX_1PART_FP16_CLAMPED"},
    ("balanced", "prefill", 64,  "IQ4_XS"): {"uses_xmx": True,  "precision": "XMX_1PART_FP16_CLAMPED"},
    ("lossless", "prefill", 64,  "IQ3_S"):  {"uses_xmx": True,  "precision": "XMX_1PART_FP16_CLAMPED"},
    ("lossless", "prefill", 64,  "IQ1_S"):  {"uses_xmx": False, "precision": "FP32_EXACT"},  # allow_fp16=False
    ("balanced", "prefill", 102, "Q8_0_P"): {"uses_xmx": True,  "precision": "XMX_2PART_BF16_ROUNDED"},
    ("balanced", "prefill", 102, "Q4_K"):   {"uses_xmx": True,  "precision": "XMX_2PART_BF16_ROUNDED"},
    ("balanced", "prefill", 102, "Q5_K"):   {"uses_xmx": True,  "precision": "XMX_2PART_BF16_ROUNDED"},
    ("balanced", "prefill", 102, "Q6_K"):   {"uses_xmx": True,  "precision": "XMX_2PART_BF16_ROUNDED"},
    ("balanced", "prefill", 102, "Q4_0"):   {"uses_xmx": False, "precision": "FP32_EXACT"},
    ("balanced", "prefill", 102, "MXFP4"):  {"uses_xmx": False, "precision": "FP32_EXACT"},
}


# ---------------------------------------------------------------------------
# Test Suite
# ---------------------------------------------------------------------------

class TestLfm3NonMoeSourceAnchors794(unittest.TestCase):
    """Extract and verify exact source-level dispatch anchors and header purity."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.lfm3_raw = LFM3_GRAPH_HPP.read_text(encoding="utf-8")
        cls.gemv_raw = XE2_GEMV_HPP.read_text(encoding="utf-8")
        cls.plan_raw = KERNEL_PLAN_TYPES_HPP.read_text(encoding="utf-8")
        cls.q8p_gu_raw = Q8P_GATE_UP_HPP.read_text(encoding="utf-8")

        cls.lfm3 = strip_cpp_comments(cls.lfm3_raw)
        cls.gemv = strip_cpp_comments(cls.gemv_raw)
        cls.plan = strip_cpp_comments(cls.plan_raw)
        cls.q8p_gu = strip_cpp_comments(cls.q8p_gu_raw)

    def test_01_xe2_gemv_header_purity_zero_getenv(self) -> None:
        """xe2_gemv.hpp must remain 100% env-free (zero getenv anywhere)."""
        matches = re.findall(r"\b(?:std::)?getenv\b", self.gemv)
        self.assertEqual(matches, [], f"Header purity violation in xe2_gemv.hpp: {matches}")
        # Also confirm no getenv inside launch_gemm or launch_gemm_normed_xmx specifically.
        lg = extract_function_block(self.gemv, "inline void launch_gemm(")
        lgn = extract_function_block(self.gemv, "inline void launch_gemm_normed_xmx(")
        self.assertNotIn("getenv", lg)
        self.assertNotIn("getenv", lgn)

    def test_02_lfm3_launch_gemm_wrapper_anchor(self) -> None:
        """Lfm3Graph::launch_gemm forwards fixed args (reuse_p=false, fp16_policy=std::nullopt)."""
        blk = normalize_ws(extract_function_block(self.lfm3, "static void launch_gemm("))
        self.assertIn(
            "::b70::launch_gemm(q, wtype, W, X, Y, N, K, M, nullptr, false, false, false, "
            "std::nullopt, kernel_plan::gemv_runtime_plan(), drafter_mode_on());",
            blk,
        )
        # Document #794 gap: lfm3_graph.hpp never calls launch_gemm_normed_xmx.
        self.assertNotIn("launch_gemm_normed_xmx", self.lfm3)

    def test_03_lfm3_quality_mode_and_verify_scope_anchors(self) -> None:
        """Verify set_quality_mode (Lossless/Balanced only; Speed rejected) and VerifyScope."""
        sqm = normalize_ws(extract_function_block(self.lfm3, "bool set_quality_mode("))
        self.assertIn(
            "mode != int(QualityMode::Lossless) && mode != int(QualityMode::Balanced)",
            sqm,
        )
        self.assertIn("(q8_kv && mode == int(QualityMode::Lossless))", sqm)
        self.assertIn("(tied_emb_q8p_ && mode == int(QualityMode::Lossless))", sqm)

        fr = normalize_ws(extract_function_block(self.lfm3, "void forward_rows("))
        self.assertIn("if (M <= 0 || M > MAX_PREFILL_CHUNK)", fr)
        self.assertIn(
            "VerifyScope scope(outer_verify || (verifying && quality_mode_ == QualityMode::Lossless) || M == 1);",
            fr,
        )
        self.assertIn(
            "launch_gemm(dev->q, lm_head.type, lm_head.ptr, d_norm, d_logits, cfg.vocab_size, cfg.n_embd, logits_rows);",
            fr,
        )

        fvb = normalize_ws(extract_function_block(self.lfm3, "void forward_verify_batch("))
        self.assertIn("if (M < 1 || M > kVerifyChunkMax)", fvb)
        self.assertIn("forward_rows(tokens, M, M, true);", fvb)

    def test_04_lfm3_run_layers_nonmoe_projection_callsites(self) -> None:
        """All non-MoE projection sites in run_layers match audited shapes and wrappers."""
        rl = normalize_ws(extract_function_block(self.lfm3, "void run_layers("))
        expected_calls = [
            # ShortConv projections
            "launch_gemm(dev->q, lw.wconv_in.type, lw.wconv_in.ptr, d_norm, d_bcx, 3 * cfg.n_embd, cfg.n_embd, M);",
            "launch_gemm(dev->q, lw.wconv_out.type, lw.wconv_out.ptr, d_y, d_op, cfg.n_embd, cfg.n_embd, M);",
            # Attention Q/K/V/head_gate/O projections
            "launch_gemm(dev->q, lw.wq.type, lw.wq.ptr, d_norm, d_q, cfg.n_embd, cfg.n_embd, M);",
            "launch_gemm(dev->q, lw.wk.type, lw.wk.ptr, d_norm, d_k, kv_dim, cfg.n_embd, M);",
            "launch_gemm(dev->q, lw.wv.type, lw.wv.ptr, d_norm, d_v, kv_dim, cfg.n_embd, M);",
            "launch_gemm(dev->q, lw.w_head_gate.type, lw.w_head_gate.ptr, d_norm, d_head_gate, cfg.n_heads, cfg.n_embd, M);",
            "launch_gemm(dev->q, lw.wo.type, lw.wo.ptr, d_attn, d_op, cfg.n_embd, cfg.n_embd, M);",
            # MoE router (non-expert 2D projection)
            "launch_gemm(dev->q, lw.w_router.type, lw.w_router.ptr, d_norm, d_router_logits, n_experts, cfg.n_embd, M);",
            # Dense FFN (fused Q8_0_P gate+up special path + unfused launch_gemm fallback + wdown)
            "can_launch_q8p_gate_up_r2(M, lw.wgate.type, lw.wgate.ptr, lw.wup.type, lw.wup.ptr, d_norm, d_gate, d_up, cfg.n_ff, cfg.n_embd)",
            "launch_gemm(dev->q, lw.wgate.type, lw.wgate.ptr, d_norm, d_gate, cfg.n_ff, cfg.n_embd, M);",
            "launch_gemm(dev->q, lw.wup.type, lw.wup.ptr, d_norm, d_up, cfg.n_ff, cfg.n_embd, M);",
            "launch_gemm(dev->q, lw.wdown.type, lw.wdown.ptr, d_act, d_op, cfg.n_embd, cfg.n_ff, M);",
        ]
        for call in expected_calls:
            with self.subTest(call=call):
                self.assertIn(call, rl)

        # Contrast: MoE expert paths explicitly gate Lossless + verify.
        self.assertIn("!q8p_moe_dpas() || verifying || verify_mode_on()", rl)
        self.assertIn(
            "b70::detail::lfm3_raw_moe_exact_fp32( quality_mode_ == QualityMode::Lossless, verifying, verify_mode_on())",
            rl,
        )

    def test_05_lfm3_admitted_weight_formats_and_planar_repack_anchors(self) -> None:
        """Exact 22 raw formats in Lfm3Graph::matrix() and 4 planar repack targets."""
        m_start = self.lfm3.index("auto matrix = [&]")
        m_end = self.lfm3.index("auto floats = [&]", m_start)
        matrix_blk = self.lfm3[m_start:m_end]
        found_cases = re.findall(r"case\s+(GGML_[A-Z0-9_]+)\s*:", matrix_blk)
        self.assertEqual(set(found_cases), set(LFM3_RAW_MATRIX_FORMATS))
        self.assertEqual(len(found_cases), 22)

        rp = normalize_ws(extract_function_block(self.lfm3, "void repack_planar_weights("))
        # Router is deliberately excluded from planar repacking.
        self.assertNotIn("lw.w_router", rp)
        for member in ("lw.wgate", "lw.wup", "lw.wdown", "lw.wconv_in", "lw.wconv_out",
                       "lw.wq", "lw.wk", "lw.wv", "lw.wo", "lw.w_head_gate"):
            self.assertIn(f"fn({member});", rp)
        self.assertIn("repack_q8_0_dev_weight", rp)
        self.assertIn("repack_kquant_dev_weight", rp)

    def test_06_xe2_gemv_xmx_dispatch_predicates_anchors(self) -> None:
        """Verify exact xe2_gemv.hpp::launch_gemm XMX thresholds, predicates, and precision."""
        xe2 = normalize_ws(extract_xe2_branch_of_launch_gemm(self.gemv))
        anchors = [
            "const bool allow_fp16 = fp16_policy.value_or(wtype != GGML_IQ1_S);",
            "const int Md = plan.family_rows(M);",
            "const bool prefer_simd_wide = (Md <= eff_simd_max) && ( (N <= 256 && K <= 2048) || (K <= 512 && N <= 2048) );",
            "if (use_xmx && !df2_esimd_m8 && !prefer_simd_wide && Md >= 8 && (N >= 16))",
            "if (allow_fp16 && (wtype == GGML_IQ1_S || wtype == GGML_IQ3_S || wtype == GGML_IQ4_XS) && Md >= 64)",
            "if (try_launch_iquant_xmx_gemm(q, wtype, W, X, Y, N, K, M, bias, add_to_y, plan)) return;",
            "if (K % 32 == 0)",
            "if (wtype == GGML_Q8_0_P && (K % 64 == 0))",
            "if (wtype == GGML_F32 && ((reinterpret_cast<uintptr_t>(W) & 15u) == 0u))",
            "if (K % 64 == 0)",
            "if (wtype == GGML_NVFP4 && Md >= 17 && ((reinterpret_cast<uintptr_t>(W) & 3u) == 0u))",
            "if (K % 256 == 0)",
            "if (wtype == GGML_Q4_K)",
            "if (wtype == GGML_Q4_K_P)",
            "if (wtype == GGML_Q5_K)",
            "if (wtype == GGML_Q5_K_P)",
            "if (wtype == GGML_Q6_K)",
            "if (wtype == GGML_Q6_K_P)",
            "const int kpar_m_max = (eff_simd_max > 7) ? eff_simd_max : 7;",
            "if (Md <= kpar_m_max && N <= 512 && K >= 512)",
        ]
        for a in anchors:
            with self.subTest(anchor=a):
                self.assertIn(a, xe2)

        # Verify XmxExactGemmKernel precision contract (A_PARTS & USE_FP16).
        xmx_struct = normalize_ws(extract_function_block(self.gemv, "struct XmxExactGemmKernel"))
        self.assertIn("static constexpr bool USE_FP16 = FORCE_FP16 && xmx_wtype_uses_fp16(WType);", xmx_struct)
        self.assertIn(
            "static constexpr int A_PARTS = (WType == GGML_F32 || (!USE_FP16 && WType == GGML_NVFP4)) ? 3 : (USE_FP16 ? 1 : 2);",
            xmx_struct,
        )

        # Verify gemv_mr_supported exact type list.
        mr = normalize_ws(extract_function_block(self.gemv, "constexpr bool gemv_mr_supported()"))
        mr_types = set(re.findall(r"GGML_[A-Z0-9_]+", mr))
        self.assertEqual(mr_types, set(GEMV_MR_SUPPORTED_FORMATS))

        # Verify launch_gemm_normed_xmx gate (and note raw M >= 33 hazard).
        normed = normalize_ws(extract_function_block(self.gemv, "inline void launch_gemm_normed_xmx("))
        self.assertIn("if (use_xmx && allow_fp16 && M >= 33 && N >= 128)", normed)
        self.assertNotIn("plan.family_rows", normed)

    def test_07_gemv_plan_and_q8p_gate_up_anchors(self) -> None:
        """Verify GemvPlan defaults and can_launch_q8p_gate_up_r2 preconditions."""
        gp = normalize_ws(extract_function_block(self.plan, "struct GemvPlan"))
        for expected in (
            "bool xmx_prefill = true;",
            "bool esimd_decode = true;",
            "bool esimd_xmx = true;",
            "bool df2_esimd_m8 = true;",
            "int simd_wide_max = 32;",
            "bool iq4xs_dec_fast = true;",
            "bool gguf_fast_esimd = true;",
            "bool verify = false;",
            "constexpr int family_rows(int M) const noexcept { return (verify && M > 1) ? 1 : M; }",
        ):
            with self.subTest(field=expected):
                self.assertIn(expected, gp)

        gu = normalize_ws(extract_function_block(self.q8p_gu, "inline bool can_launch_q8p_gate_up_r2("))
        self.assertIn("(M != 1 && M != 2)", gu)
        self.assertIn("gate_type != GGML_Q8_0_P || up_type != GGML_Q8_0_P", gu)
        self.assertIn("N < 4096 || K < 2048 || (K % 256) != 0", gu)


class TestLfm3NonMoeDispatchMatrix794(unittest.TestCase):
    """Full pure-host dispatch matrix across modes, paths, M values, shapes, and formats."""

    def test_01_quality_mode_admission_contract(self) -> None:
        """Lfm3Graph accepts Lossless & Balanced, rejects Speed and conflicting flags."""
        self.assertTrue(lfm3_set_quality_mode_accepted("lossless"))
        self.assertTrue(lfm3_set_quality_mode_accepted("balanced"))
        self.assertFalse(lfm3_set_quality_mode_accepted("speed"))
        self.assertFalse(lfm3_set_quality_mode_accepted("lossless", q8_kv=True))
        self.assertTrue(lfm3_set_quality_mode_accepted("balanced", q8_kv=True))
        self.assertFalse(lfm3_set_quality_mode_accepted("lossless", tied_emb_q8p=True))
        self.assertTrue(lfm3_set_quality_mode_accepted("balanced", tied_emb_q8p=True))
        self.assertFalse(lfm3_set_quality_mode_accepted("balanced", cur_pos=1))

    def test_02_full_matrix_wide_projection_all_26_formats(self) -> None:
        """Exhaustive (mode x path x M x 26 formats) matrix on wide projection wq (2048x2048)."""
        # Format sets grouped by exact XMX eligibility at N=2048, K=2048:
        xmx_m8_2part = {
            "GGML_Q8_0_P", "GGML_Q8_0", "GGML_BF16", "GGML_F16",
            "GGML_Q4_K", "GGML_Q4_K_P", "GGML_Q5_K", "GGML_Q5_K_P",
            "GGML_Q6_K", "GGML_Q6_K_P",
        }
        xmx_m8_3part = {"GGML_F32"}
        xmx_m17_3part = {"GGML_NVFP4"}
        xmx_m64_fp16 = {"GGML_IQ3_S", "GGML_IQ4_XS"}
        never_xmx = {
            "GGML_Q4_0", "GGML_Q5_0", "GGML_Q2_K", "GGML_Q3_K",
            "GGML_IQ4_NL", "GGML_MXFP4",
            "GGML_IQ1_S", "GGML_IQ1_M", "GGML_IQ2_XXS", "GGML_IQ2_XS",
            "GGML_IQ2_S", "GGML_IQ3_XXS",
        }
        self.assertEqual(
            xmx_m8_2part | xmx_m8_3part | xmx_m17_3part | xmx_m64_fp16 | never_xmx,
            set(LFM3_ALL_NONMOE_FORMATS),
        )
        self.assertEqual(len(LFM3_ALL_NONMOE_FORMATS), 26)

        for mode in ("lossless", "balanced", "speed"):
            for m in MATRIX_M_VALUES:
                # Choose valid paths for each M:
                #   M=1: decode, prefill, verify
                #   M=8: prefill, verify (kVerifyChunkMax=8)
                #   M in {32, 33, 64, 102}: prefill
                paths = ["decode", "prefill", "verify"] if m == 1 else (
                    ["prefill", "verify"] if m == 8 else ["prefill"]
                )
                for path in paths:
                    for wtype in LFM3_ALL_NONMOE_FORMATS:
                        dec = dispatch_lfm3_nonmoe_projection("wq", wtype, mode, path, m)
                        eff_verify = lfm3_effective_verify(mode, path, m)
                        md = 1 if (eff_verify and m > 1) else m
                        self.assertEqual(dec.effective_verify, eff_verify)
                        self.assertEqual(dec.family_m, md)

                        with self.subTest(mode=mode, path=path, M=m, wtype=wtype):
                            if md < 8:
                                self.assertFalse(dec.uses_xmx)
                                self.assertEqual(dec.precision_class, "FP32_EXACT")
                            elif wtype in xmx_m8_2part:
                                self.assertTrue(dec.uses_xmx)
                                self.assertEqual(dec.a_parts, 2)
                                self.assertEqual(dec.precision_class, "XMX_2PART_BF16_ROUNDED")
                            elif wtype in xmx_m8_3part:
                                self.assertTrue(dec.uses_xmx)
                                self.assertEqual(dec.a_parts, 3)
                                self.assertEqual(dec.precision_class, "XMX_3PART_BF16_EXACT")
                            elif wtype in xmx_m17_3part:
                                if md >= 17:
                                    self.assertTrue(dec.uses_xmx)
                                    self.assertEqual(dec.a_parts, 3)
                                    self.assertEqual(dec.precision_class, "XMX_3PART_BF16_EXACT")
                                else:
                                    self.assertFalse(dec.uses_xmx)
                                    self.assertEqual(dec.precision_class, "FP32_EXACT")
                            elif wtype in xmx_m64_fp16:
                                if md >= 64:
                                    self.assertTrue(dec.uses_xmx)
                                    self.assertEqual(dec.a_parts, 1)
                                    self.assertEqual(dec.precision_class, "XMX_1PART_FP16_CLAMPED")
                                else:
                                    self.assertFalse(dec.uses_xmx)
                                    self.assertEqual(dec.precision_class, "FP32_EXACT")
                            else:
                                self.assertIn(wtype, never_xmx)
                                self.assertFalse(dec.uses_xmx)
                                self.assertEqual(dec.precision_class, "FP32_EXACT")

    def test_03_documented_current_dispatch_matrix_matches_model(self) -> None:
        """Every entry in CURRENT_DISPATCH_MATRIX matches the extracted host model."""
        for (mode, path, m, qname), expected in CURRENT_DISPATCH_MATRIX.items():
            wtype = f"GGML_{qname}"
            dec = dispatch_lfm3_nonmoe_projection("wq", wtype, mode, path, m)
            with self.subTest(mode=mode, path=path, M=m, wtype=wtype):
                self.assertEqual(dec.uses_xmx, expected["uses_xmx"])
                self.assertEqual(dec.precision_class, expected["precision"])

    def test_04_verify_m8_lossless_vs_balanced_divergence(self) -> None:
        """Verify M=8 blocks XMX in Lossless (Md=1) but enters XMX in Balanced (Md=8)."""
        for proj in ("wconv_in", "wconv_out", "wq", "wk_hd64", "wk_hd128", "wo", "wgate", "wdown", "lm_head"):
            for wtype in ("GGML_Q8_0_P", "GGML_Q8_0", "GGML_Q4_K", "GGML_Q6_K_P", "GGML_BF16", "GGML_F32"):
                d_lossless = dispatch_lfm3_nonmoe_projection(proj, wtype, "lossless", "verify", 8)
                d_balanced = dispatch_lfm3_nonmoe_projection(proj, wtype, "balanced", "verify", 8)
                with self.subTest(proj=proj, wtype=wtype):
                    self.assertTrue(d_lossless.effective_verify)
                    self.assertEqual(d_lossless.family_m, 1)
                    self.assertFalse(d_lossless.uses_xmx)

                    self.assertFalse(d_balanced.effective_verify)
                    self.assertEqual(d_balanced.family_m, 8)
                    self.assertTrue(d_balanced.uses_xmx)

        # In Balanced verify at M=2..7, Md < 8 -> still stays off XMX.
        for m in range(2, 8):
            d = dispatch_lfm3_nonmoe_projection("wq", "GGML_Q8_0_P", "balanced", "verify", m)
            self.assertFalse(d.uses_xmx)
            self.assertEqual(d.family_m, m)

    def test_05_m32_vs_m33_boundary_across_all_lfm3_projections(self) -> None:
        """Exact behavior at the M=32 / M=33 boundary for small-N, router, wide, and FFN shapes."""
        # 1. w_router (32x2048) & w_head_gate (32x2048): prefer_simd_wide at M<=32 -> XMX at M>=33!
        for proj in ("w_router", "w_head_gate"):
            d32 = dispatch_lfm3_nonmoe_projection(proj, "GGML_Q8_0", "balanced", "prefill", 32)
            d33 = dispatch_lfm3_nonmoe_projection(proj, "GGML_Q8_0", "balanced", "prefill", 33)
            self.assertFalse(d32.uses_xmx)
            self.assertEqual(d32.backend, "gemv_kpar")
            self.assertTrue(d33.uses_xmx)
            self.assertEqual(d33.backend, "xmx_dpas_small_n")
            self.assertEqual((d33.mt, d33.nsg), (1, 4))  # N=32 < 128 -> MT=1, NSG=4

        # 2. wk_hd64 / wv_hd64 (512x2048): small-N XMX ksplit at M=32 vs plain small-N at M=33 (K=2048 < 4096)
        d32_k = dispatch_lfm3_nonmoe_projection("wk_hd64", "GGML_Q8_0_P", "balanced", "prefill", 32)
        d33_k = dispatch_lfm3_nonmoe_projection("wk_hd64", "GGML_Q8_0_P", "balanced", "prefill", 33)
        self.assertEqual(d32_k.backend, "xmx_dpas_ksplit_small_n")
        self.assertEqual((d32_k.mt, d32_k.nsg, d32_k.k_splits), (4, 2, 8))
        self.assertEqual(d33_k.backend, "xmx_dpas_small_n")
        self.assertEqual((d33_k.mt, d33_k.nsg, d33_k.k_splits), (2, 4, 1))

        # 3. wq (2048x2048, N<4096, K>=2048): wide ksplit ks=4 at M<=32 -> wide plain MT=4,NSG=8 at M>=33
        d32_q = dispatch_lfm3_nonmoe_projection("wq", "GGML_Q8_0_P", "balanced", "prefill", 32)
        d33_q = dispatch_lfm3_nonmoe_projection("wq", "GGML_Q8_0_P", "balanced", "prefill", 33)
        self.assertEqual(d32_q.backend, "xmx_dpas_ksplit_wide")
        self.assertEqual((d32_q.mt, d32_q.nsg, d32_q.k_splits), (4, 2, 4))
        self.assertEqual(d33_q.backend, "xmx_dpas_wide")
        self.assertEqual((d33_q.mt, d33_q.nsg, d33_q.k_splits), (4, 8, 1))

        # 4. wconv_in (6144x2048, N>=4096) & wgate (8192x2048): NSG=4 at M<=32 -> NSG=8 at M>=33
        for proj in ("wconv_in", "wgate", "wup"):
            d32 = dispatch_lfm3_nonmoe_projection(proj, "GGML_Q8_0_P", "balanced", "prefill", 32)
            d33 = dispatch_lfm3_nonmoe_projection(proj, "GGML_Q8_0_P", "balanced", "prefill", 33)
            self.assertEqual(d32.backend, "xmx_dpas_wide")
            self.assertEqual((d32.mt, d32.nsg, d32.k_splits), (4, 4, 1))
            self.assertEqual(d33.backend, "xmx_dpas_wide")
            self.assertEqual((d33.mt, d33.nsg, d33.k_splits), (4, 8, 1))

        # 5. lm_head (128000x2048, N>=16384): NSG=8 at M=8/32/33
        d8_lm = dispatch_lfm3_nonmoe_projection("lm_head", "GGML_Q8_0_P", "balanced", "verify", 8)
        self.assertEqual(d8_lm.backend, "xmx_dpas_wide")
        self.assertEqual((d8_lm.mt, d8_lm.nsg), (1, 8))

    def test_06_dense_ffn_fused_q8p_gate_up_r2_and_q6k_lm_head_special_paths(self) -> None:
        """Dense Q8_0_P wgate/wup take fused ESIMD r2 ONLY at M in {1,2}; Q6_K lm_head takes ESIMD small-M."""
        for m in (1, 2):
            path = "decode" if m == 1 else "prefill"
            d = dispatch_lfm3_nonmoe_projection("wgate", "GGML_Q8_0_P", "lossless", path, m)
            self.assertEqual(d.backend, "gemv_q8p_gate_up_r2_esimd")
            self.assertFalse(d.uses_xmx)
        for m in (8, 32, 33, 64, 102):
            d = dispatch_lfm3_nonmoe_projection("wgate", "GGML_Q8_0_P", "balanced", "prefill", m)
            self.assertTrue(d.uses_xmx)
            self.assertNotEqual(d.backend, "gemv_q8p_gate_up_r2_esimd")

        # Q6_K lm_head (128000x2048) at M=1 decode and M=8 lossless verify hits Q6KSmallMEsimdKernel.
        d_lm1 = dispatch_lfm3_nonmoe_projection("lm_head", "GGML_Q6_K", "lossless", "decode", 1)
        d_lm8_l = dispatch_lfm3_nonmoe_projection("lm_head", "GGML_Q6_K", "lossless", "verify", 8)
        d_lm8_b = dispatch_lfm3_nonmoe_projection("lm_head", "GGML_Q6_K", "balanced", "verify", 8)
        self.assertEqual(d_lm1.backend, "gemv_q6k_esimd_small_m")
        self.assertEqual(d_lm8_l.backend, "gemv_q6k_esimd_small_m")
        self.assertTrue(d_lm8_b.uses_xmx)  # Balanced verify M=8 -> Md=8 -> XMX wide!


class TestLfm3NonMoeNegativeControlsAndPrecision794(unittest.TestCase):
    """Negative controls: bad formats, bad dims/alignment, M<=0, decode, and lossless guards."""

    def test_01_unsupported_quant_formats_rejected(self) -> None:
        for bad in UNSUPPORTED_LFM3_FORMATS:
            with self.subTest(wtype=bad):
                with self.assertRaises(ValueError):
                    dispatch_lfm3_nonmoe_projection("wq", bad, "balanced", "prefill", 64)

        # Direct xe2_gemv.hpp launch_gemm rejects unknown types as well.
        for bad in ("GGML_Q4_1", "GGML_Q5_1", "GGML_Q8_1", "GGML_UNKNOWN_999"):
            with self.subTest(gemv_wtype=bad):
                with self.assertRaises(ValueError):
                    dispatch_xe2_launch_gemm(bad, 2048, 2048, 64)

    def test_02_invalid_m_and_nonpositive_dims_rejected(self) -> None:
        for bad_m in (0, -1, -8, MAX_PREFILL_CHUNK + 1):
            with self.subTest(M=bad_m):
                with self.assertRaises(ValueError):
                    dispatch_lfm3_nonmoe_projection("wq", "GGML_Q8_0_P", "balanced", "prefill", bad_m)
        with self.assertRaises(ValueError):
            dispatch_lfm3_nonmoe_projection("wq", "GGML_Q8_0_P", "balanced", "verify", K_VERIFY_CHUNK_MAX + 1)
        with self.assertRaises(ValueError):
            dispatch_lfm3_nonmoe_projection("wq", "GGML_Q8_0_P", "balanced", "decode", 2)
        with self.assertRaises(ValueError):
            dispatch_xe2_launch_gemm("GGML_Q8_0_P", 0, 2048, 64)
        with self.assertRaises(ValueError):
            dispatch_xe2_launch_gemm("GGML_Q8_0_P", 2048, 0, 64)
        with self.assertRaises(ValueError):
            dispatch_xe2_launch_gemm("GGML_Q8_0_P", 2048, 2048, 0)

    def test_03_unaligned_dimensions_and_pointers_block_xmx(self) -> None:
        # N < 16 blocks ALL XMX paths even at M=102.
        for n_bad in (1, 8, 15):
            d = dispatch_lfm3_nonmoe_projection("wq", "GGML_Q8_0_P", "balanced", "prefill", 102, n=n_bad, k=2048)
            self.assertFalse(d.uses_xmx, f"N={n_bad} must not enter XMX")

        # K % 64 != 0 blocks Q8_0_P and NVFP4 XMX (even when K % 32 == 0).
        d_q8p = dispatch_lfm3_nonmoe_projection("wq", "GGML_Q8_0_P", "balanced", "prefill", 64, n=2048, k=2016)
        self.assertFalse(d_q8p.uses_xmx)
        d_nv = dispatch_lfm3_nonmoe_projection("wq", "GGML_NVFP4", "balanced", "prefill", 64, n=2048, k=2016)
        self.assertFalse(d_nv.uses_xmx)

        # K % 32 != 0 blocks Q8_0 / BF16 / F16 / F32 XMX.
        for wt in ("GGML_Q8_0", "GGML_BF16", "GGML_F16", "GGML_F32"):
            d = dispatch_lfm3_nonmoe_projection("wq", wt, "balanced", "prefill", 64, n=2048, k=2032)
            self.assertFalse(d.uses_xmx, f"{wt} with K=2032 must not enter XMX")

        # K % 256 != 0 blocks K-quant and I-quant XMX (even when K % 64 == 0).
        for wt in ("GGML_Q4_K", "GGML_Q4_K_P", "GGML_Q5_K", "GGML_Q5_K_P",
                   "GGML_Q6_K", "GGML_Q6_K_P", "GGML_IQ3_S", "GGML_IQ4_XS"):
            d = dispatch_lfm3_nonmoe_projection("wq", wt, "balanced", "prefill", 64, n=2048, k=2112)
            self.assertFalse(d.uses_xmx, f"{wt} with K=2112 must not enter XMX")

        # Pointer misalignment guards: F32 needs 16B W, NVFP4 needs 4B W, IQ4_XS XMX needs 4B X.
        d_f32_mis = dispatch_lfm3_nonmoe_projection("wq", "GGML_F32", "balanced", "prefill", 64, w_addr=8)
        self.assertFalse(d_f32_mis.uses_xmx)
        d_nv_mis = dispatch_lfm3_nonmoe_projection("wq", "GGML_NVFP4", "balanced", "prefill", 64, w_addr=2)
        self.assertFalse(d_nv_mis.uses_xmx)
        d_iq_mis = dispatch_lfm3_nonmoe_projection("wq", "GGML_IQ4_XS", "balanced", "prefill", 64, x_addr=2)
        self.assertFalse(d_iq_mis.uses_xmx)

    def test_04_decode_m1_and_plan_switches_never_take_batched_xmx(self) -> None:
        """M=1 decode, outer_verify=True, and xmx_prefill=False NEVER enter batched XMX."""
        for proj in LFM3_PROJECTION_SHAPES:
            for wtype in LFM3_ALL_NONMOE_FORMATS:
                for mode in ("lossless", "balanced"):
                    d_dec = dispatch_lfm3_nonmoe_projection(proj, wtype, mode, "decode", 1)
                    self.assertFalse(d_dec.uses_xmx, f"M=1 decode entered XMX: {proj} {wtype} {mode}")
                    self.assertTrue(d_dec.effective_verify)

        for wtype in LFM3_ALL_NONMOE_FORMATS:
            for m in MATRIX_M_VALUES:
                d_ov = dispatch_lfm3_nonmoe_projection("wq", wtype, "balanced", "prefill", m, outer_verify=True)
                self.assertFalse(d_ov.uses_xmx, f"outer_verify entered XMX: {wtype} M={m}")
                d_off = dispatch_lfm3_nonmoe_projection("wq", wtype, "balanced", "prefill", m, xmx_prefill=False)
                self.assertFalse(d_off.uses_xmx, f"xmx_prefill=False entered XMX: {wtype} M={m}")

    def test_05_lossless_precision_contract_catches_794_gaps(self) -> None:
        """Lossless precision guard flags unverified FP16 / 2-part XMX paths and passes exact ones."""
        # 1. Exact paths pass Lossless guard: M=1 decode, M=8 lossless verify, F32/NVFP4 3-part XMX,
        #    and IQ1_S (blocked by allow_fp16 default).
        for wt, path, m in (
            ("GGML_Q8_0_P", "decode", 1),
            ("GGML_Q8_0_P", "verify", 8),
            ("GGML_Q4_K",   "verify", 8),
            ("GGML_F32",    "prefill", 64),
            ("GGML_NVFP4",  "prefill", 64),
            ("GGML_IQ1_S",  "prefill", 102),
            ("GGML_Q4_0",   "prefill", 102),
        ):
            d = dispatch_lfm3_nonmoe_projection("wq", wt, "lossless", path, m)
            ok, why = lossless_precision_guard("lossless", d)
            with self.subTest(exact=(wt, path, m)):
                self.assertTrue(ok, f"Expected lossless-compliant: {wt} {path} M={m} ({why})")

        # 2. #794 FP16 leak: IQ3_S and IQ4_XS enter 1-part FP16 XMX at M>=64 in Lossless prefill
        #    because Lfm3Graph::launch_gemm passes fp16_policy=std::nullopt!
        for wt in ("GGML_IQ3_S", "GGML_IQ4_XS"):
            d = dispatch_lfm3_nonmoe_projection("wq", wt, "lossless", "prefill", 64)
            self.assertTrue(d.uses_xmx)
            self.assertEqual(d.precision_class, "XMX_1PART_FP16_CLAMPED")
            ok, why = lossless_precision_guard("lossless", d)
            self.assertFalse(ok)
            self.assertIn("1-part FP16 clamped XMX", why)

            # Confirm that passing fp16_policy=False directly to xe2_gemv.hpp::launch_gemm
            # closes the leak cleanly (exact remediation precondition for #794!).
            d_fixed = dispatch_xe2_launch_gemm(wt, 2048, 2048, 64, fp16_policy=False)
            self.assertFalse(d_fixed.uses_xmx)
            self.assertTrue(lossless_precision_guard("lossless", d_fixed)[0])

        # 3. #794 2-part BF16 gap: Q8_0_P / K-quants / BF16 / F16 enter 2-part BF16 XMX in
        #    Lossless prefill at M>=8 without mode gating; guard flags them explicitly.
        for wt in ("GGML_Q8_0_P", "GGML_Q8_0", "GGML_Q4_K", "GGML_Q5_K", "GGML_Q6_K", "GGML_BF16", "GGML_F16"):
            d = dispatch_lfm3_nonmoe_projection("wq", wt, "lossless", "prefill", 33)
            self.assertEqual(d.precision_class, "XMX_2PART_BF16_ROUNDED")
            ok, why = lossless_precision_guard("lossless", d)
            self.assertFalse(ok)
            self.assertIn("GAP_794", why)
            # Balanced mode permits 2-part XMX rounding.
            self.assertTrue(lossless_precision_guard("balanced", d)[0])


if __name__ == "__main__":
    unittest.main()
