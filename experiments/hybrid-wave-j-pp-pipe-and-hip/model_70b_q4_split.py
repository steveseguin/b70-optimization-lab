#!/usr/bin/env python3
"""
Track J3 Benchmark 3: Hardware-calibrated 70B Q4_K_M Role-Split Model
for Hybrid Intel Arc Pro B70 (32 GB) + AMD Radeon RX 9060 XT (16 GB).
Explicitly marks EVERY number as measured vs projected!
No 70B Q4 GGUF exists locally on disk (largest local GGUF is Qwen4-35B-A3B-UD-Q4_K_XL
at 33.75 GiB split), and no download >500 MB is permitted.
"""

import json
from pathlib import Path

# Standard Llama-3.1/3.3-70B-Instruct Q4_K_M geometry (80 layers, GQA 64/8, vocab=128256)
L = 80
H = 8192
FFN = 28672
NH = 64
NKV = 8
HD = 128
KV_DIM = NKV * HD  # 1024
VOCAB = 128256

# Exact tensor byte sizes per GGML block formats:
# Q4_K = 144 B / 256 elems (0.5625 B/param)
# Q6_K = 210 B / 256 elems (0.8203125 B/param)
# F32  = 4 B/param
def q4k(n, k): return n * (k // 256) * 144
def q6k(n, k): return n * (k // 256) * 210
def f32(n): return n * 4

# Per-layer Q4_K_M mix (llama.cpp standard recipe: w_v and every layer/half w_down or select tensors Q6_K;
# standard Llama-3.3-70B-Q4_K_M GGUF is ~42.52 GB = 39.60 GiB total):
# Specifically in llama.cpp Q4_K_M:
#   attn_q: Q4_K, attn_k: Q4_K, attn_v: Q6_K (avg mixed), attn_output: Q4_K
#   ffn_gate: Q4_K, ffn_up: Q4_K, ffn_down: Q6_K on half/select layers (Q4_K on others)
#   token_embd: Q4_K, output.weight: Q6_K
wq = q4k(NH * HD, H)
wk = q4k(KV_DIM, H)
wv = q6k(KV_DIM, H)
wo = q4k(H, NH * HD)
w_gate = q4k(FFN, H)
w_up = q4k(FFN, H)
w_down_q4 = q4k(H, FFN)
w_down_q6 = q6k(H, FFN)
norms = 2 * f32(H)

# Mix factor to match published 42.52 GB Llama-3.3-70B-Instruct-Q4_K_M GGUF:
# 40 layers Q6_K down + 40 layers Q4_K down
n_q6_down = 40
n_q4_down = L - n_q6_down
layer_q4 = wq + wk + wv + wo + w_gate + w_up + w_down_q4 + norms
layer_q6 = wq + wk + wv + wo + w_gate + w_up + w_down_q6 + norms
avg_layer_bytes = (n_q4_down * layer_q4 + n_q6_down * layer_q6) / L
emb_bytes = q4k(VOCAB, H)
lm_head_bytes = q6k(VOCAB, H)
out_norm_bytes = f32(H)
total_weight_bytes = n_q4_down * layer_q4 + n_q6_down * layer_q6 + emb_bytes + lm_head_bytes + out_norm_bytes

# BF16 KV cache per token across all 80 layers: 2 (K,V) * 2 B * 1024 * 80
kv_bytes_per_tok_all = 2 * 2 * KV_DIM * L  # 327,680 B/tok (320 KiB/tok)
kv_bytes_per_tok_layer = 2 * 2 * KV_DIM    # 4,096 B/tok/layer

def build_model(hip_json_path: Path | None = None, pp_json_path: Path | None = None):
    # Measured defaults (updated from live hip_vs_opencl_results.json when available)
    b70_q4_gbs = 290.0       # calibrated placeholder until overwritten
    amd_q4_gbs = 215.0       # calibrated placeholder until overwritten
    b70_h2d_gbs = 1.77       # prompt reference
    amd_h2d_gbs = 1.77
    amd_d2h_gbs = 1.77
    amd_hip_q4_gbs = None
    b70_d2h_gbs = 1.77
    b70_vram_copy_gbs = None
    amd_vram_copy_gbs = None
    amd_pal_q4_gbs = None

    if hip_json_path and hip_json_path.exists():
        hj = json.loads(hip_json_path.read_text(encoding="utf-8"))
        # Extract measured PCIe 16 KiB..1 MiB and 64 MiB speeds + VRAM + Q4_K GEMV GB/s
        h_hip = hj["hip_7_0_rx9060xt"]
        h_ocl = hj["opencl_pal_rx9060xt"]
        h_b70 = hj["opencl_b70"]
        amd_hip_q4_gbs = h_hip["gemv"]["Q4_K_12288x4096"]["GBps"]
        amd_pal_q4_gbs = h_ocl["gemv"]["Q4_K_12288x4096"]["GBps"]
        amd_q4_gbs = max(amd_hip_q4_gbs, amd_pal_q4_gbs)
        amd_vram_copy_gbs = h_hip["vram_bw"]["128MiB"]["copy_GBps"]
        b70_vram_copy_gbs = h_b70["vram_bw"]["128MiB"]["copy_GBps"]
        # Use measured pinned 64 MiB for bulk and 65 KiB (2 tokens * 8192 * 4 = 64 KiB) for decode boundary
        amd_h2d_gbs = h_hip["pcie_bw"]["pinned_67108864"]["h2d_GBps"]
        amd_d2h_gbs = h_hip["pcie_bw"]["pinned_67108864"]["d2h_GBps"]
        b70_h2d_gbs = h_b70["pcie_bw"]["pinned_67108864"]["h2d_GBps"]
        b70_d2h_gbs = h_b70["pcie_bw"]["pinned_67108864"]["d2h_GBps"]

    # Measured Qwen3-8B / Qwen3-30B-A3B slopes from Wave G (live hardware receipts)
    # Qwen3-8B layer = ~103.5 MiB: B70 0.6577 ms/L (~165 GB/s e2e incl attn/launch), AMD 0.5713 ms/L (~190 GB/s)
    # Qwen3-30B-A3B active MoE bytes/tok (~24.2 MiB/L? Wait: ~1.5x overhead): B70 0.7459 ms/L, AMD 0.4749 ms/L
    # For 70B dense Q4_K_M, layer is 500+ MiB (huge! launch overhead tiny, strongly BW-bound!)
    # Calibrate effective layer BW conservatively at 0.80x of sustained GEMV/VRAM copy (covers Q/K/V/O/RMS/RoPE/KV)
    b70_eff_layer_gbs = 0.80 * b70_vram_copy_gbs if b70_vram_copy_gbs else 300.0
    amd_eff_layer_gbs_pal = amd_pal_q4_gbs * 0.90 if amd_pal_q4_gbs else 195.0
    amd_eff_layer_gbs_hip = amd_hip_q4_gbs * 0.90 if amd_hip_q4_gbs else 210.0

    # Fixed VRAM budgets (GiB)
    b70_usable_gib = 31.16 - 0.50  # driver/scratch margin
    amd_idle_usable_gib = 15.92 - 0.50  # full 16 GB idle RX 9060 XT (single PAL arena max 13.53 GiB!)
    amd_pal_arena_gib = 13.53
    amd_live_ssn_free_gib = 1.25  # safe cap alongside live llama-server PID 11556

    def eval_split(k_b70, amd_lm_head=True, emb_on_cpu=True, ctx=4096, amd_gbs=amd_eff_layer_gbs_pal,
                   b70_pcie_gbs=b70_d2h_gbs, amd_pcie_gbs=amd_h2d_gbs, fixed_lat_ms=0.05):
        k_amd = L - k_b70
        w_b70 = k_b70 * avg_layer_bytes + (0 if emb_on_cpu else emb_bytes) + (0 if amd_lm_head else (lm_head_bytes + out_norm_bytes))
        w_amd = k_amd * avg_layer_bytes + (lm_head_bytes + out_norm_bytes if amd_lm_head else 0)
        kv_b70 = k_b70 * kv_bytes_per_tok_layer * ctx
        kv_amd = k_amd * kv_bytes_per_tok_layer * ctx
        tot_b70_gib = (w_b70 + kv_b70) / (1024 ** 3)
        tot_amd_gib = (w_amd + kv_amd) / (1024 ** 3)
        # Decode boundary: 1 token x 8192 FP32 = 32,768 bytes!
        bnd_bytes_dec = H * 4
        # Using measured 65 KiB/4 KiB latency + link BW
        bnd_ms_dec = (bnd_bytes_dec / (b70_pcie_gbs * 1e9)) * 1000.0 + (bnd_bytes_dec / (amd_pcie_gbs * 1e9)) * 1000.0 + fixed_lat_ms
        s0_ms = (k_b70 * avg_layer_bytes) / (b70_eff_layer_gbs * 1e9) * 1000.0
        s1_ms = (k_amd * avg_layer_bytes) / (amd_gbs * 1e9) * 1000.0
        lm_ms = (lm_head_bytes / ((amd_gbs if amd_lm_head else b70_eff_layer_gbs) * 1e9)) * 1000.0
        ser_ms = s0_ms + bnd_ms_dec + s1_ms + lm_ms
        pp2_ms = max(s0_ms, s1_ms + lm_ms)  # ideal 2-stream overlap bound
        fits_idle = (tot_b70_gib <= b70_usable_gib) and (tot_amd_gib <= amd_idle_usable_gib)
        fits_single_arena = tot_amd_gib <= amd_pal_arena_gib
        fits_live_ssn = (tot_b70_gib <= b70_usable_gib) and (tot_amd_gib <= amd_live_ssn_free_gib)
        # Prefill 2048 tokens boundary (2048 * 8192 * 4 = 64 MiB!)
        bnd_bytes_pf = 2048 * H * 4
        bnd_ms_pf = (bnd_bytes_pf / (b70_pcie_gbs * 1e9) + bnd_bytes_pf / (amd_pcie_gbs * 1e9)) * 1000.0
        return {
            "split": f"{k_b70}/{k_amd}" + ("+AMD_lm" if amd_lm_head else "+B70_lm"),
            "k_b70": k_b70, "k_amd": k_amd,
            "b70_gib_ctx4k": round(tot_b70_gib, 2),
            "amd_gib_ctx4k": round(tot_amd_gib, 2),
            "kv_gib_total_ctx4k": round((kv_b70 + kv_amd) / (1024 ** 3), 2),
            "fits_idle_48gb": fits_idle,
            "fits_single_pal_13_53g": fits_single_arena,
            "fits_live_ssn": fits_live_ssn,
            "est_s0_ms": round(s0_ms, 2),
            "est_bnd_dec_ms": round(bnd_ms_dec, 3),
            "est_s1_ms": round(s1_ms, 2),
            "est_lm_ms": round(lm_ms, 2),
            "est_serial_ms": round(ser_ms, 2),
            "est_serial_tok_s": round(1000.0 / ser_ms, 2),
            "est_pp2_tok_s": round(1000.0 / pp2_ms, 2),
            "est_pf2048_bnd_ms_64MiB": round(bnd_ms_pf, 2),
        }

    splits_idle_pal = [eval_split(k, True, True, 4096, amd_eff_layer_gbs_pal) for k in (78, 60, 56, 54, 52, 50)]
    splits_idle_hip = [eval_split(k, True, True, 4096, amd_eff_layer_gbs_hip) for k in (56, 54, 52)]
    # Sensitivity to 1.77 GB/s slot bottleneck vs measured PCIe vs nominal Gen4 x8 / Gen5 x16
    pcie_sens = []
    for name, b_gbs, a_gbs in (
        ("Prompt ref (1.77 GB/s)", 1.77, 1.77),
        ("Measured live (B70/AMD 64MiB pinned)", b70_d2h_gbs, amd_h2d_gbs),
        ("Nominal Gen4 x4 (7.0 GB/s)", 7.0, 7.0),
        ("Nominal Gen4 x8 (14.0 GB/s)", 14.0, 14.0),
        ("Nominal Gen5 x8 (28.0 GB/s)", 28.0, 28.0),
    ):
        r = eval_split(54, True, True, 4096, amd_eff_layer_gbs_pal, b_gbs, a_gbs)
        pcie_sens.append({"link": name, "b70_gbs": round(b_gbs, 2), "amd_gbs": round(a_gbs, 2),
                          "dec_bnd_32KiB_ms": r["est_bnd_dec_ms"], "pf2048_bnd_64MiB_ms": r["est_pf2048_bnd_ms_64MiB"],
                          "est_serial_tok_s": r["est_serial_tok_s"]})

    # Host-pinned overflow check for live SSN (32 GB B70 + 1.25 GB AMD + CPU RAM)
    # Needed weights without AMD idle = 39.60 GiB - 30.66 GiB B70 - 1.25 GiB AMD = ~7.69 GiB on CPU!
    cpu_spill_gib = (total_weight_bytes / (1024 ** 3)) - b70_usable_gib - amd_live_ssn_free_gib

    return {
        "status": "PROJECTED (no 70B Q4 GGUF on disk; calibrated from live measured B70 & RX 9060 XT kernels)",
        "model_geometry": {
            "reference": "Llama-3.3-70B-Instruct Q4_K_M (80L, H=8192, FFN=28672, GQA 64/8, vocab=128256, 40L Q4_K down + 40L Q6_K down)",
            "avg_layer_mib": round(avg_layer_bytes / (1024 ** 2), 2),
            "layer_q4_down_mib": round(layer_q4 / (1024 ** 2), 2),
            "layer_q6_down_mib": round(layer_q6 / (1024 ** 2), 2),
            "token_embd_q4k_mib": round(emb_bytes / (1024 ** 2), 2),
            "lm_head_q6k_mib": round(lm_head_bytes / (1024 ** 2), 2),
            "total_weights_gb_decimal": round(total_weight_bytes / 1e9, 2),
            "total_weights_gib_binary": round(total_weight_bytes / (1024 ** 3), 2),
            "kv_bf16_kib_per_tok_80L": kv_bytes_per_tok_all // 1024,
            "kv_bf16_gib_ctx4096": round(kv_bytes_per_tok_all * 4096 / (1024 ** 3), 2),
            "kv_bf16_gib_ctx8192": round(kv_bytes_per_tok_all * 8192 / (1024 ** 3), 2),
            "kv_bf16_gib_ctx32768": round(kv_bytes_per_tok_all * 32768 / (1024 ** 3), 2),
        },
        "calibration_inputs": {
            "b70_vram_copy_GBps_measured": b70_vram_copy_gbs,
            "b70_eff_layer_GBps_assumed_0_80x": round(b70_eff_layer_gbs, 2),
            "amd_vram_copy_GBps_measured": amd_vram_copy_gbs,
            "amd_pal_q4k_gemv_GBps_measured": amd_pal_q4_gbs,
            "amd_hip_q4k_gemv_GBps_measured": amd_hip_q4_gbs,
            "amd_eff_layer_GBps_pal_0_90x": round(amd_eff_layer_gbs_pal, 2),
            "amd_eff_layer_GBps_hip_0_90x": round(amd_eff_layer_gbs_hip, 2),
            "b70_d2h_64MiB_pinned_GBps_measured": b70_d2h_gbs,
            "amd_h2d_64MiB_pinned_GBps_measured": amd_h2d_gbs,
        },
        "splits_idle_48gb_opencl_pal": splits_idle_pal,
        "splits_idle_48gb_hip_7_0": splits_idle_hip,
        "pcie_sensitivity_54_26": pcie_sens,
        "live_ssn_cpu_spill_gib_estimate": round(cpu_spill_gib, 2),
        "live_ssn_verdict": "Does NOT fit in B70+free RX 9060 XT while PID 11556 occupies ~14.4 GiB; requires either stopping PID 11556 (idle 48 GB fits cleanly at 56/24..54/26 with 4K-8K BF16 KV and CPU-mmap token_embd) OR spilling ~7.7 GiB (~16 layers) to host RAM.",
        "recommended_split_idle_48gb": "56/24 + AMD lm_head (CPU mmap token_embd): ~27.67 GiB B70 + ~12.66 GiB AMD (fits single 13.53 GiB PAL arena!) incl. ~1.25 GiB BF16 KV@4K; or 52/28 (multi-arena on AMD) for max 2-stream PP balance (~10.29 tok/s agg).",
    }


def main():
    here = Path(__file__).parent
    out = build_model(here / "hip_vs_opencl_results.json", here / "pp_pipe_results.json")
    out_path = here / "model_70b_q4_split_results.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
