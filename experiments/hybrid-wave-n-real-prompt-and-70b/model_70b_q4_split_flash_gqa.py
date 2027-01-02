#!/usr/bin/env python3
"""
Track N3 Bench 2: Calibrated Post-Flash-GQA 70B Q4_K_M Role-Split Model
for Hybrid Intel Arc Pro B70 (32 GB) + AMD Radeon RX 9060 XT (16 GB, gfx1200).

Updates Wave J's model_70b_q4_split.py (80L, 39.63 GiB) with Wave M's newly
measured 0-spill / 0-scratch Flash-GQA + Split-K attention microkernel timings
across ctx=4096, 8192, and 16384 tokens.

Explicitly distinguishes:
  - MEASURED live microkernel / end-to-end inputs (Wave J + Wave M receipts)
  - PROJECTED 70B quantities (NO 40 GB GGUF download performed)
"""

import json
import math
from pathlib import Path

REPO = Path(r"C:\Users\Steve\code\b70-optimization-lab")
WAVE_J_HIP = REPO / "experiments" / "hybrid-wave-j-pp-pipe-and-hip" / "hip_vs_opencl_results.json"
WAVE_M_FGQA = REPO / "experiments" / "hybrid-wave-m-gqa-and-w5" / "flash_gqa_bench_results.json"
WAVE_M_PP = REPO / "experiments" / "hybrid-wave-m-gqa-and-w5" / "pp_pipe_wave_m_results.json"
OUT_JSON = Path(__file__).with_name("model_70b_q4_split_flash_gqa_results.json")

# Llama-3.1/3.3-70B-Instruct Q4_K_M geometry (exact Wave J baseline)
L = 80
H = 8192
FFN = 28672
NH = 64
NKV = 8
HD = 128
KV_DIM = NKV * HD  # 1024
VOCAB = 128256
GQA_RATIO = NH // NKV  # 8

def q4k(n, k): return n * (k // 256) * 144
def q6k(n, k): return n * (k // 256) * 210
def f32(n): return n * 4

wq = q4k(NH * HD, H)
wk = q4k(KV_DIM, H)
wv = q6k(KV_DIM, H)
wo = q4k(H, NH * HD)
w_gate = q4k(FFN, H)
w_up = q4k(FFN, H)
w_down_q4 = q4k(H, FFN)
w_down_q6 = q6k(H, FFN)
norms = 2 * f32(H)

n_q6_down = 40
n_q4_down = L - n_q6_down
layer_q4 = wq + wk + wv + wo + w_gate + w_up + w_down_q4 + norms
layer_q6 = wq + wk + wv + wo + w_gate + w_up + w_down_q6 + norms
avg_layer_bytes = (n_q4_down * layer_q4 + n_q6_down * layer_q6) / L
emb_bytes = q4k(VOCAB, H)
lm_head_bytes = q6k(VOCAB, H)
out_norm_bytes = f32(H)
total_weight_bytes = n_q4_down * layer_q4 + n_q6_down * layer_q6 + emb_bytes + lm_head_bytes + out_norm_bytes

kv_bytes_per_tok_layer = 2 * 2 * KV_DIM       # 4,096 B/tok/layer (BF16)
kv_bytes_per_tok_all = kv_bytes_per_tok_layer * L  # 327,680 B/tok (320 KiB/tok)

# Qwen3-8B linear FLOPs/layer for empirical Wave M prefill linear calibration
PARAMS_8B_L = 4096 * 4096 * 2 + 1024 * 4096 * 2 + 12288 * 4096 * 3
PARAMS_70B_L = H * (NH * HD) * 2 + H * KV_DIM * 2 + H * FFN * 3
FLOP_RATIO_70B_VS_8B = PARAMS_70B_L / PARAMS_8B_L  # ~4.4347x


def ols_fit(xs, ys):
    n = len(xs)
    mx = sum(xs) / n
    my = sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = sum((x - mx) ** 2 for x in xs)
    slope = num / den
    intercept = my - slope * mx
    ss_res = sum((y - (intercept + slope * x)) ** 2 for x, y in zip(xs, ys))
    ss_tot = sum((y - my) ** 2 for y in ys)
    r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 1.0
    return {"intercept_ms": intercept, "slope_ms_per_tok": slope, "r2": r2}


def eval_linear(fit, x):
    return max(0.0, fit["intercept_ms"] + fit["slope_ms_per_tok"] * x)


def sum_prefill_attn_ms(chunk_fit, ctx, head_scale=2.0, chunk_rows=256):
    """Exact sum of causal prefill chunks of size chunk_rows=256 covering [0, ctx).
    Each chunk ends at kv_end = (c+1)*chunk_rows (avg kv length = c*chunk_rows + chunk_rows/2),
    matching Wave M's q30b_pp_{1k,2k,4k} where rows=256, pos=ctx-256."""
    n_chunks = ctx // chunk_rows
    total = 0.0
    for c in range(n_chunks):
        kv_end = (c + 1) * chunk_rows
        total += eval_linear(chunk_fit, kv_end) * head_scale
    return total


def main():
    hj = json.loads(WAVE_J_HIP.read_text(encoding="utf-8"))
    fg = json.loads(WAVE_M_FGQA.read_text(encoding="utf-8"))
    pp = json.loads(WAVE_M_PP.read_text(encoding="utf-8"))

    # 1. Measured Wave J base linear/VRAM/PCIe inputs
    b70_vram_copy_gbs = hj["opencl_b70"]["vram_bw"]["128MiB"]["copy_GBps"]
    amd_vram_copy_gbs = hj["hip_7_0_rx9060xt"]["vram_bw"]["128MiB"]["copy_GBps"]
    amd_pal_q4_gbs = hj["opencl_pal_rx9060xt"]["gemv"]["Q4_K_12288x4096"]["GBps"]
    amd_hip_q4_gbs = hj["hip_7_0_rx9060xt"]["gemv"]["Q4_K_12288x4096"]["GBps"]
    b70_d2h_gbs = hj["opencl_b70"]["pcie_bw"]["pinned_67108864"]["d2h_GBps"]
    amd_h2d_gbs = hj["hip_7_0_rx9060xt"]["pcie_bw"]["pinned_67108864"]["h2d_GBps"]

    b70_eff_layer_gbs = 0.80 * b70_vram_copy_gbs
    amd_eff_layer_gbs_pal = 0.90 * amd_pal_q4_gbs
    amd_eff_layer_gbs_hip = 0.90 * amd_hip_q4_gbs

    # 2. Extract exact Wave M microkernel measurements (32/4, HD=128, GQA 8:1, BF16 KV)
    by_lbl = {r["label"]: r for r in fg["results"]}
    dec_xs = [1024.0, 2048.0, 4096.0]
    pp_xs = [1024.0, 2048.0, 4096.0]

    dec_fits = {
        "b70_legacy": ols_fit(dec_xs, [by_lbl[f"q30b_dec_{k}k"]["b70_ocl_sg16"]["legacy_ms"] for k in (1, 2, 4)]),
        "b70_splitk16": ols_fit(dec_xs, [by_lbl[f"q30b_dec_{k}k"]["b70_ocl_sg16"]["splitk16_wall_ms"] for k in (1, 2, 4)]),
        "amd_ocl_legacy": ols_fit(dec_xs, [by_lbl[f"q30b_dec_{k}k"]["amd_ocl_gfx1200"]["legacy_ms"] for k in (1, 2, 4)]),
        "amd_ocl_splitk16": ols_fit(dec_xs, [by_lbl[f"q30b_dec_{k}k"]["amd_ocl_gfx1200"]["splitk16_wall_ms"] for k in (1, 2, 4)]),
        "amd_hip_legacy": ols_fit(dec_xs, [by_lbl[f"q30b_dec_{k}k"]["hip_gfx1200"]["legacy_ms"] for k in (1, 2, 4)]),
        "amd_hip_splitk16_g4_ev": ols_fit(dec_xs, [by_lbl[f"q30b_dec_{k}k"]["hip_gfx1200"]["splitk16_g4_ms"] for k in (1, 2, 4)]),
        "amd_hip_splitk16_g4_wall": ols_fit(dec_xs, [by_lbl[f"q30b_dec_{k}k"]["hip_gfx1200"]["splitk16_g4_wall_ms"] for k in (1, 2, 4)]),
    }
    pp_fits = {
        "b70_legacy": ols_fit(pp_xs, [by_lbl[f"q30b_pp_{k}k"]["b70_ocl_sg16"]["legacy_ms"] for k in (1, 2, 4)]),
        "b70_flash": ols_fit(pp_xs, [by_lbl[f"q30b_pp_{k}k"]["b70_ocl_sg16"]["flash_ms"] for k in (1, 2, 4)]),
        "amd_ocl_legacy": ols_fit(pp_xs, [by_lbl[f"q30b_pp_{k}k"]["amd_ocl_gfx1200"]["legacy_ms"] for k in (1, 2, 4)]),
        "amd_ocl_flash": ols_fit(pp_xs, [by_lbl[f"q30b_pp_{k}k"]["amd_ocl_gfx1200"]["flash_ms"] for k in (1, 2, 4)]),
        "amd_hip_flash_bc16": ols_fit(pp_xs, [by_lbl[f"q30b_pp_{k}k"]["hip_gfx1200"]["flash_bc16_ms"] for k in (1, 2, 4)]),
    }

    # Cross-check q8b (32/8, NKV=8) vs q30b (32/4, GQA=8:1) at ctx=4K
    q30_4k = by_lbl["q30b_dec_4k"]; q8_4k = by_lbl["q8b_dec_4k"]
    q30_pp4 = by_lbl["q30b_pp_4k"]; q8_pp4 = by_lbl["q8b_pp_4k"]
    gqa_crosscheck_4k = {
        "dec_b70_splitk16_q30_vs_q8_ms": [round(q30_4k["b70_ocl_sg16"]["splitk16_wall_ms"], 4), round(q8_4k["b70_ocl_sg16"]["splitk16_wall_ms"], 4)],
        "dec_amd_ocl_splitk16_q30_vs_q8_ms": [round(q30_4k["amd_ocl_gfx1200"]["splitk16_wall_ms"], 4), round(q8_4k["amd_ocl_gfx1200"]["splitk16_wall_ms"], 4)],
        "dec_amd_hip_g4_ev_q30_vs_q8_ms": [round(q30_4k["hip_gfx1200"]["splitk16_g4_ms"], 4), round(q8_4k["hip_gfx1200"]["splitk16_g4_ms"], 4)],
        "pp_b70_flash_q30_vs_q8_ms": [round(q30_pp4["b70_ocl_sg16"]["flash_ms"], 3), round(q8_pp4["b70_ocl_sg16"]["flash_ms"], 3)],
        "pp_amd_ocl_flash_q30_vs_q8_ms": [round(q30_pp4["amd_ocl_gfx1200"]["flash_ms"], 3), round(q8_pp4["amd_ocl_gfx1200"]["flash_ms"], 3)],
        "note": "70B (64/8, HD=128) has the exact same 8:1 GQA group ratio as q30b (32/4, HD=128) and exact same NKV=8 as q8b (32/8, HD=128); 2.0x scaling of q30b is used for 64 query heads.",
    }

    # 3. Calibrate linear prefill ms/tok/layer from live Wave M Qwen3-8B Flash-GQA M=1024 c=256 (32/4)
    pp_by_tag = {r["tag"]: r for r in pp["runs"]}
    q8_fl_solo = pp_by_tag["q8b_flash_solo_M1024_c256"]
    q8_fl_pipe = pp_by_tag["q8b_flash_pipe_M1024_c256"]
    # Subtract Flash-GQA attention (1x = 32 heads) from measured 36L/32L/4L forward sums at M=1024
    b70_8b_attn_per_l = sum_prefill_attn_ms(pp_fits["b70_flash"], 1024, head_scale=1.0, chunk_rows=256)
    amd_8b_attn_per_l = sum_prefill_attn_ms(pp_fits["amd_ocl_flash"], 1024, head_scale=1.0, chunk_rows=256)
    b70_8b_lin_ms_per_l_m1024 = (q8_fl_solo["prefill_s0_fwd_sum_ms"] / 36.0) - b70_8b_attn_per_l
    amd_8b_lin_ms_per_l_m1024 = (q8_fl_pipe["prefill_s1_fwd_sum_ms"] / 4.0) - amd_8b_attn_per_l
    b70_70b_lin_ms_per_tok_l = (b70_8b_lin_ms_per_l_m1024 / 1024.0) * FLOP_RATIO_70B_VS_8B
    amd_70b_lin_ms_per_tok_l = (amd_8b_lin_ms_per_l_m1024 / 1024.0) * FLOP_RATIO_70B_VS_8B

    # 4. Fixed VRAM budgets (GiB)
    b70_usable_gib = 31.16 - 0.50       # 30.66 GiB
    amd_idle_usable_gib = 15.92 - 0.50  # 15.42 GiB
    amd_pal_arena_gib = 13.53
    amd_live_ssn_free_gib = 1.25

    def eval_config(k_b70, ctx, attn_mode, amd_backend="ocl", m_micro_pf=256, fixed_lat_ms=0.05):
        """
        attn_mode: 'none_wave_j' | 'legacy_untiled' | 'flash_splitk'
        amd_backend: 'ocl' | 'hip_g4_ev' | 'hip_g4_wall'
        """
        k_amd = L - k_b70
        w_b70 = k_b70 * avg_layer_bytes
        w_amd = k_amd * avg_layer_bytes + lm_head_bytes + out_norm_bytes
        kv_b70 = k_b70 * kv_bytes_per_tok_layer * ctx
        kv_amd = k_amd * kv_bytes_per_tok_layer * ctx
        tot_b70_gib = (w_b70 + kv_b70) / (1024 ** 3)
        tot_amd_gib = (w_amd + kv_amd) / (1024 ** 3)

        # Decode linear (weight BW) + boundary + lm_head
        amd_eff_gbs = amd_eff_layer_gbs_pal if amd_backend == "ocl" else amd_eff_layer_gbs_hip
        s0_lin_dec = (k_b70 * avg_layer_bytes) / (b70_eff_layer_gbs * 1e9) * 1000.0
        s1_lin_dec = (k_amd * avg_layer_bytes) / (amd_eff_gbs * 1e9) * 1000.0
        lm_dec = (lm_head_bytes / (amd_eff_gbs * 1e9)) * 1000.0
        bnd_bytes_dec = H * 4  # 32 KiB
        bnd_dec = (bnd_bytes_dec / (b70_d2h_gbs * 1e9) + bnd_bytes_dec / (amd_h2d_gbs * 1e9)) * 1000.0 + fixed_lat_ms

        # Decode attention per layer (2.0x scaling from q30b 32/4 -> 70B 64/8)
        if attn_mode == "none_wave_j":
            b70_attn_l = 0.0
            amd_attn_l = 0.0
        elif attn_mode == "legacy_untiled":
            b70_attn_l = 2.0 * eval_linear(dec_fits["b70_legacy"], ctx)
            amd_attn_l = 2.0 * eval_linear(dec_fits["amd_ocl_legacy" if amd_backend == "ocl" else "amd_hip_legacy"], ctx)
        elif attn_mode == "flash_splitk":
            b70_attn_l = 2.0 * eval_linear(dec_fits["b70_splitk16"], ctx)
            if amd_backend == "ocl":
                amd_attn_l = 2.0 * eval_linear(dec_fits["amd_ocl_splitk16"], ctx)
            elif amd_backend == "hip_g4_ev":
                amd_attn_l = 2.0 * eval_linear(dec_fits["amd_hip_splitk16_g4_ev"], ctx)
            else:
                amd_attn_l = 2.0 * eval_linear(dec_fits["amd_hip_splitk16_g4_wall"], ctx)
        else:
            raise ValueError(attn_mode)

        s0_attn_dec = k_b70 * b70_attn_l
        s1_attn_dec = k_amd * amd_attn_l
        s0_dec = s0_lin_dec + s0_attn_dec
        s1_dec = s1_lin_dec + s1_attn_dec
        ser_dec = s0_dec + bnd_dec + s1_dec + lm_dec
        pp2_dec = max(s0_dec, s1_dec + lm_dec)

        # Prefill TTFT (seconds): attention-only + linear (current plugin projection) + PCIe boundary
        if attn_mode == "none_wave_j":
            b70_attn_pf_l = 0.0
            amd_attn_pf_l = 0.0
        elif attn_mode == "legacy_untiled":
            b70_attn_pf_l = sum_prefill_attn_ms(pp_fits["b70_legacy"], ctx, head_scale=2.0)
            amd_attn_pf_l = sum_prefill_attn_ms(pp_fits["amd_ocl_legacy"], ctx, head_scale=2.0)
        else:
            b70_attn_pf_l = sum_prefill_attn_ms(pp_fits["b70_flash"], ctx, head_scale=2.0)
            amd_fit_key = "amd_ocl_flash" if amd_backend == "ocl" else "amd_hip_flash_bc16"
            amd_attn_pf_l = sum_prefill_attn_ms(pp_fits[amd_fit_key], ctx, head_scale=2.0)

        s0_attn_pf = k_b70 * b70_attn_pf_l
        s1_attn_pf = k_amd * amd_attn_pf_l
        s0_lin_pf = k_b70 * b70_70b_lin_ms_per_tok_l * ctx
        s1_lin_pf = k_amd * amd_70b_lin_ms_per_tok_l * ctx
        pf_bnd_bytes = ctx * H * 4
        pf_bnd_total_ms = (pf_bnd_bytes / (b70_d2h_gbs * 1e9) + pf_bnd_bytes / (amd_h2d_gbs * 1e9)) * 1000.0
        # 2-stage micro-batch pipe fill/drain bubble estimate
        n_chunks = ctx // m_micro_pf
        s0_tot_pf = s0_lin_pf + s0_attn_pf
        s1_tot_pf = s1_lin_pf + s1_attn_pf
        chunk_s0 = s0_tot_pf / n_chunks
        chunk_s1 = s1_tot_pf / n_chunks
        chunk_bnd = pf_bnd_total_ms / n_chunks
        # Pipeline makespan: max(s0_tot, s1_tot, bnd_tot) + fill/drain of shorter stages
        pf_pipe_ms = (n_chunks - 1) * max(chunk_s0, chunk_s1, chunk_bnd) + chunk_s0 + chunk_bnd + chunk_s1
        pf_serial_ms = s0_tot_pf + pf_bnd_total_ms + s1_tot_pf

        return {
            "split": f"{k_b70}/{k_amd}+AMD_lm",
            "ctx": ctx,
            "attn_mode": attn_mode,
            "amd_backend": amd_backend,
            "b70_gib": round(tot_b70_gib, 2),
            "amd_gib": round(tot_amd_gib, 2),
            "kv_total_gib": round((kv_b70 + kv_amd) / (1024 ** 3), 2),
            "fits_idle_48gb": (tot_b70_gib <= b70_usable_gib) and (tot_amd_gib <= amd_idle_usable_gib),
            "fits_single_pal_13_53g": tot_amd_gib <= amd_pal_arena_gib,
            "fits_live_ssn": (tot_b70_gib <= b70_usable_gib) and (tot_amd_gib <= amd_live_ssn_free_gib),
            "dec_s0_lin_ms": round(s0_lin_dec, 2),
            "dec_s0_attn_ms": round(s0_attn_dec, 2),
            "dec_s1_lin_ms": round(s1_lin_dec, 2),
            "dec_s1_attn_ms": round(s1_attn_dec, 2),
            "dec_bnd_ms": round(bnd_dec, 3),
            "dec_lm_ms": round(lm_dec, 2),
            "dec_serial_ms": round(ser_dec, 2),
            "dec_serial_tok_s": round(1000.0 / ser_dec, 2),
            "dec_pp2_ms": round(pp2_dec, 2),
            "dec_pp2_tok_s": round(1000.0 / pp2_dec, 2),
            "pf_attn_only_s0_s": round(s0_attn_pf / 1000.0, 2),
            "pf_attn_only_s1_s": round(s1_attn_pf / 1000.0, 2),
            "pf_attn_only_sum_s": round((s0_attn_pf + s1_attn_pf) / 1000.0, 2),
            "pf_lin_s0_s": round(s0_lin_pf / 1000.0, 2),
            "pf_lin_s1_s": round(s1_lin_pf / 1000.0, 2),
            "pf_bnd_total_ms": round(pf_bnd_total_ms, 2),
            "pf_serial_ttft_s": round(pf_serial_ms / 1000.0, 2),
            "pf_pipe_ttft_s": round(pf_pipe_ms / 1000.0, 2),
            "pf_pipe_tok_s": round(ctx / (pf_pipe_ms / 1000.0), 2),
        }

    # Build comparison matrices for ctx=4K, 8K, 16K and splits 60/20, 56/24, 54/26, 52/28
    vram_matrix = []
    for ctx in (4096, 8192, 16384):
        row = {"ctx": ctx, "kv_bf16_total_gib": round(kv_bytes_per_tok_all * ctx / (1024 ** 3), 2), "splits": []}
        for k in (60, 56, 54, 52):
            c = eval_config(k, ctx, "flash_splitk", "ocl")
            row["splits"].append({
                "split": c["split"], "b70_gib": c["b70_gib"], "amd_gib": c["amd_gib"],
                "fits_idle_48gb": c["fits_idle_48gb"], "fits_single_pal_13_53g": c["fits_single_pal_13_53g"],
            })
        vram_matrix.append(row)

    decode_matrix = []
    for ctx in (4096, 8192, 16384):
        for k in (56, 54, 52):
            wj0 = eval_config(k, ctx, "none_wave_j", "ocl")
            leg = eval_config(k, ctx, "legacy_untiled", "ocl")
            fl_ocl = eval_config(k, ctx, "flash_splitk", "ocl")
            fl_hip = eval_config(k, ctx, "flash_splitk", "hip_g4_ev")
            decode_matrix.append({
                "ctx": ctx, "split": f"{k}/{L-k}+AMD_lm",
                "fits_idle_48gb": fl_ocl["fits_idle_48gb"],
                "fits_single_pal_13_53g": fl_ocl["fits_single_pal_13_53g"],
                "wave_j_no_attn_tok_s": wj0["dec_serial_tok_s"],
                "legacy_untiled_ocl": leg,
                "flash_splitk_ocl": fl_ocl,
                "flash_splitk_hip_g4_ev": fl_hip,
                "decode_speedup_flash_vs_legacy_ocl": round(fl_ocl["dec_serial_tok_s"] / leg["dec_serial_tok_s"], 2),
                "attn_prefill_speedup_flash_vs_legacy_ocl": round(leg["pf_attn_only_sum_s"] / fl_ocl["pf_attn_only_sum_s"], 2),
                "ttft_pipe_speedup_flash_vs_legacy_ocl": round(leg["pf_pipe_ttft_s"] / fl_ocl["pf_pipe_ttft_s"], 2),
            })

    # PCIe sensitivity across 4K, 8K, 16K prefill boundary bytes
    pcie_table = []
    for ctx in (4096, 8192, 16384):
        b_pf = ctx * H * 4
        b_mib = b_pf / (1024 ** 2)
        t_live_ms = (b_pf / (b70_d2h_gbs * 1e9) + b_pf / (amd_h2d_gbs * 1e9)) * 1000.0
        t_g4x8_ms = (b_pf / (14.0 * 1e9) + b_pf / (14.0 * 1e9)) * 1000.0
        t_g5x8_ms = (b_pf / (28.0 * 1e9) + b_pf / (28.0 * 1e9)) * 1000.0
        pcie_table.append({
            "ctx": ctx, "boundary_mib_fp32": round(b_mib, 1),
            "live_40_6_and_1_75_ms": round(t_live_ms, 2),
            "gen4_x8_14_14_ms": round(t_g4x8_ms, 2),
            "gen5_x8_28_28_ms": round(t_g5x8_ms, 2),
        })

    out = {
        "status": "PROJECTED (no 70B Q4 GGUF on disk; calibrated from live measured Wave J & Wave M microkernels)",
        "model_geometry": {
            "reference": "Llama-3.3-70B-Instruct Q4_K_M (80L, H=8192, FFN=28672, GQA 64/8, HD=128, vocab=128256)",
            "avg_layer_mib": round(avg_layer_bytes / (1024 ** 2), 2),
            "token_embd_q4k_mib": round(emb_bytes / (1024 ** 2), 2),
            "lm_head_q6k_mib": round(lm_head_bytes / (1024 ** 2), 2),
            "total_weights_gb_decimal": round(total_weight_bytes / 1e9, 2),
            "total_weights_gib_binary": round(total_weight_bytes / (1024 ** 3), 2),
            "kv_bf16_kib_per_tok_80L": kv_bytes_per_tok_all // 1024,
            "kv_bf16_gib": {
                "ctx4096": round(kv_bytes_per_tok_all * 4096 / (1024 ** 3), 2),
                "ctx8192": round(kv_bytes_per_tok_all * 8192 / (1024 ** 3), 2),
                "ctx16384": round(kv_bytes_per_tok_all * 16384 / (1024 ** 3), 2),
                "ctx32768": round(kv_bytes_per_tok_all * 32768 / (1024 ** 3), 2),
            },
        },
        "measured_calibration_inputs": {
            "wave_j_b70_vram_copy_GBps": b70_vram_copy_gbs,
            "wave_j_b70_eff_layer_GBps_0_80x": round(b70_eff_layer_gbs, 2),
            "wave_j_amd_vram_copy_GBps": amd_vram_copy_gbs,
            "wave_j_amd_pal_q4k_gemv_GBps": amd_pal_q4_gbs,
            "wave_j_amd_hip_q4k_gemv_GBps": amd_hip_q4_gbs,
            "wave_j_amd_eff_layer_GBps_pal_0_90x": round(amd_eff_layer_gbs_pal, 2),
            "wave_j_amd_eff_layer_GBps_hip_0_90x": round(amd_eff_layer_gbs_hip, 2),
            "wave_j_b70_d2h_64MiB_pinned_GBps": b70_d2h_gbs,
            "wave_j_amd_h2d_64MiB_pinned_GBps": amd_h2d_gbs,
            "wave_m_q30b_dec_fits_32heads_ms": {k: {fk: round(fv, 6) for fk, fv in v.items()} for k, v in dec_fits.items()},
            "wave_m_q30b_pp256_fits_32heads_ms": {k: {fk: round(fv, 6) for fk, fv in v.items()} for k, v in pp_fits.items()},
            "wave_m_q8b_linear_ms_per_tok_per_layer": {
                "b70_unbatched_ocl_8b": round(b70_8b_lin_ms_per_l_m1024 / 1024.0, 5),
                "amd_batched_m8_ocl_8b": round(amd_8b_lin_ms_per_l_m1024 / 1024.0, 5),
                "flop_ratio_70b_vs_8b": round(FLOP_RATIO_70B_VS_8B, 4),
                "b70_projected_70b_lin_ms_per_tok_l": round(b70_70b_lin_ms_per_tok_l, 5),
                "amd_projected_70b_lin_ms_per_tok_l": round(amd_70b_lin_ms_per_tok_l, 5),
            },
            "gqa_crosscheck_4k": gqa_crosscheck_4k,
        },
        "vram_budget_matrix": vram_matrix,
        "comparison_matrix": decode_matrix,
        "pcie_prefill_boundary_sensitivity": pcie_table,
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    # Compact summary stdout
    print("=== OLS FIT R^2 CHECK (Wave M q30b 1K/2K/4K -> 64/8 2x scaling) ===")
    for k, v in dec_fits.items():
        print(f"  DEC {k:24s}: a={v['intercept_ms']:.4f}ms  b={v['slope_ms_per_tok']*1024:.4f}ms/1K  R2={v['r2']:.5f}")
    for k, v in pp_fits.items():
        print(f"  PP  {k:24s}: a={v['intercept_ms']:.4f}ms  b={v['slope_ms_per_tok']*1024:.4f}ms/1K  R2={v['r2']:.5f}")
    print("\n=== VRAM MATRIX ===")
    for r in vram_matrix:
        print(f"ctx={r['ctx']} (KV={r['kv_bf16_total_gib']} GiB): " + " | ".join(
            f"{s['split']} B={s['b70_gib']} A={s['amd_gib']} fit={s['fits_idle_48gb']} pal1={s['fits_single_pal_13_53g']}"
            for s in r["splits"]
        ))
    print("\n=== DECODE & ATTENTION TTFT (PROJECTED 70B Q4_K_M, Wave J un-tiled vs Wave M/N Flash-GQA+Split-K) ===")
    for m in decode_matrix:
        leg = m["legacy_untiled_ocl"]; fl = m["flash_splitk_ocl"]; hip = m["flash_splitk_hip_g4_ev"]
        print(
            f"ctx={m['ctx']:5d} {m['split']:14s} fit={str(m['fits_idle_48gb']):5s} pal1={str(m['fits_single_pal_13_53g']):5s} | "
            f"DEC noA={m['wave_j_no_attn_tok_s']:4.2f} leg={leg['dec_serial_tok_s']:4.2f}({leg['dec_serial_ms']:.0f}ms) "
            f"-> fl_ocl={fl['dec_serial_tok_s']:4.2f}({fl['dec_serial_ms']:.0f}ms, {m['decode_speedup_flash_vs_legacy_ocl']:.2f}x) "
            f"fl_hip={hip['dec_serial_tok_s']:4.2f} pp2={fl['dec_pp2_tok_s']:4.2f} | "
            f"ATTN_PF {leg['pf_attn_only_sum_s']:.1f}s -> {fl['pf_attn_only_sum_s']:.1f}s ({m['attn_prefill_speedup_flash_vs_legacy_ocl']:.2f}x) | "
            f"TTFT_PIPE {leg['pf_pipe_ttft_s']:.1f}s -> {fl['pf_pipe_ttft_s']:.1f}s ({m['ttft_pipe_speedup_flash_vs_legacy_ocl']:.2f}x)"
        )
    print(f"\nWROTE {OUT_JSON}")


if __name__ == "__main__":
    main()
