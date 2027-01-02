#!/usr/bin/env python3
"""
Track M3 Bench 2: Live Win11 Intel Arc Pro B70 benchmark of Wave 5 arcane.exe
(4ca12270d9 / 6db478aa61+):
- R6 fail-closed contract check (--mode lossless --kv q8_0 -> rc=2)
- Qwen3-4B-Q4_K_M Wide Split-K GQA ABBA (ARC_WIDE_SPLITK=1 vs 0, --slots 4)
- Lossless f16 vs Balanced q8_0 single-slot AND multi-slot (4x / 12x where VRAM fits)
  on Qwen3-30B-A3B-Q4_K_M, gemma-4-12B-it-Q8_0 (+ mtp wide gate),
  and gemma-4-26B-A4B-it-UD-Q8_K_XL (+ mtp).
- Checks WHEA 17 events and live RX 9060 XT llama-server.exe PID 11556 untouched.
"""

import json
import os
import re
import subprocess
import time
from pathlib import Path

ARCANE_EXE = r"C:\Users\Steve\code\b70-optimization-lab\arcane\build\windows-intel_gpu_bmg_g31\arcane.exe"
OUT_JSON = Path(__file__).with_name("b70_wave5_results.json")

M_Q3_4B = r"C:\Models\Arcane\Qwen3-4B-Q4_K_M.gguf"
M_Q3_30B = r"C:\Models\Qwen3-30B-A3B-Q4_K_M.gguf"
M_G4_12B = r"C:\Models\gemma-4-12B-it-Q8_0.gguf"
M_G4_12B_MTP = r"C:\Models\mtp-gemma-4-12b-it.gguf"
M_G4_26B = r"C:\Models\gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf"
M_G4_26B_MTP = r"C:\Models\mtp-gemma-4-26B-A4B-it.gguf"

PROMPT_1X = (
    "Explain the difference between online softmax tiling in FlashAttention and "
    "naive causal attention for long-context grouped-query attention in four concise sentences."
)

def safety_snapshot(label: str):
    ps = (
        "$p = Get-Process -Id 11556 -ErrorAction SilentlyContinue; "
        "if ($p) { Write-Output ('LLAMA_START=' + $p.StartTime.ToString('o')) } else { Write-Output 'LLAMA_START=MISSING' }; "
        "$w = @(Get-WinEvent -FilterHashtable @{LogName='System'; ProviderName='Microsoft-Windows-WHEA-Logger'; Id=17} -MaxEvents 20 -ErrorAction SilentlyContinue).Count; "
        "Write-Output ('WHEA17=' + $w); "
        "(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
        "Where-Object { $_.CookedValue -gt 0 } | ForEach-Object { "
        "Write-Output ('DED=' + $_.InstanceName + ':' + [math]::Round($_.CookedValue/1MB,2)) }"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=20)
    out = {"label": label, "llama_start": None, "whea17_count": 0, "dedicated_mib": {}}
    for line in r.stdout.splitlines():
        if line.startswith("LLAMA_START="):
            out["llama_start"] = line.split("=", 1)[1].strip()
        elif line.startswith("WHEA17="):
            out["whea17_count"] = int(line.split("=", 1)[1].strip())
        elif line.startswith("DED="):
            k, v = line[4:].rsplit(":", 1)
            out["dedicated_mib"][k] = float(v)
    return out

def parse_metrics(text: str):
    m = {}
    # Single-slot patterns
    for pat, key in [
        (r"PREFILL\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", "prefill"),
        (r"DECODE\s+(\d+)\s+tok\s+in\s+([\d.]+)\s+ms\s+\(([\d.]+)\s+tok/s\)", "decode"),
        (r"VRAM[=:\s]+([\d.]+)\s*GiB", "vram_gib"),
    ]:
        hit = re.search(pat, text, re.IGNORECASE)
        if hit:
            if key == "vram_gib":
                m[key] = float(hit.group(1))
            else:
                m[f"{key}_toks"] = int(hit.group(1))
                m[f"{key}_ms"] = float(hit.group(2))
                m[f"{key}_tok_s"] = float(hit.group(3))
    # Wide bench pattern (from Wave 5 receipt: "3021.56 ms | 338.90 agg tok/s | 84.72 tok/s/slot | 11.80 ms/step")
    wb = re.search(
        r"([\d.]+)\s+ms\s*\|\s*([\d.]+)\s+agg\s+tok/s\s*\|\s*([\d.]+)\s+tok/s/slot\s*\|\s*([\d.]+)\s+ms/step",
        text, re.IGNORECASE,
    )
    if wb:
        m["wide_ms"] = float(wb.group(1))
        m["wide_agg_tok_s"] = float(wb.group(2))
        m["wide_tok_s_per_slot"] = float(wb.group(3))
        m["wide_ms_per_step"] = float(wb.group(4))
    # Fallback wide / MTP / dispatch lines
    lines = []
    for ln in text.splitlines():
        if any(tok in ln for tok in ("PREFILL", "DECODE", "VRAM", "agg tok/s", "MTP", "WARN", "ERROR", "wide", "ACCEPT", "SPEC", "DISPATCH", "TEXT", "tok/s", "slot")):
            lines.append(ln.strip())
    m["summary_lines"] = lines[:30]
    return m

def run_case(name: str, args: list, extra_env=None, timeout_s=240, expect_rc=0):
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    cmd = [ARCANE_EXE] + args
    t0 = time.perf_counter()
    try:
        r = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=timeout_s, encoding="utf-8", errors="replace")
        dt = time.perf_counter() - t0
        combined = (r.stdout or "") + "\n" + (r.stderr or "")
        rc = r.returncode
        timed_out = False
    except subprocess.TimeoutExpired as e:
        dt = time.perf_counter() - t0
        combined = ((e.stdout or b"") if isinstance(e.stdout, bytes) else (e.stdout or ""))
        if isinstance(combined, bytes): combined = combined.decode("utf-8", "replace")
        rc = -999
        timed_out = True
    metrics = parse_metrics(combined)
    ok = (rc == expect_rc) and not timed_out
    print(
        f"[{name}] rc={rc} wall={dt:.1f}s ok={ok} "
        + (f"prefill={metrics.get('prefill_tok_s')} dec={metrics.get('decode_tok_s')} " if "prefill_tok_s" in metrics or "decode_tok_s" in metrics else "")
        + (f"wide_agg={metrics.get('wide_agg_tok_s')} ({metrics.get('wide_tok_s_per_slot')}/slot, {metrics.get('wide_ms_per_step')}ms/step) " if "wide_agg_tok_s" in metrics else "")
        + (f"vram={metrics.get('vram_gib')}GiB" if "vram_gib" in metrics else ""),
        flush=True,
    )
    if not ok or ("wide_agg_tok_s" not in metrics and "decode_tok_s" not in metrics and expect_rc == 0):
        print("  LINES:", " | ".join(metrics["summary_lines"][:8]), flush=True)
    return {
        "name": name,
        "cmd": " ".join(cmd),
        "extra_env": extra_env or {},
        "rc": rc,
        "expect_rc": expect_rc,
        "timed_out": timed_out,
        "wall_s": round(dt, 3),
        "ok": ok,
        "metrics": metrics,
        "stdout_tail": combined[-2000:],
    }

def main():
    before = safety_snapshot("before")
    print(f"[SAFETY before] llama_start={before['llama_start']} whea17={before['whea17_count']} ded={before['dedicated_mib']}", flush=True)
    if before["llama_start"] in (None, "MISSING"):
        raise RuntimeError("ABORT: PID 11556 not running!")

    cases = [
        # 1. R6 fail-closed contract check
        ("q3_4b_r6_lossless_q8_reject",
         ["--model", M_Q3_4B, "--card", "0", "--mode", "lossless", "--kv", "q8_0", "--ctx", "4096", "--prompt", "hi", "--gen", "8"],
         None, 60, 2),

        # 2. Wave 5 Wide Split-K ABBA on Qwen3-4B (mirrors Linux r6 receipt!)
        ("q3_4b_splitk_A1_on_4x",
         ["--model", M_Q3_4B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--slots", "4", "--ctx", "4096", "--wide-bench", "4", "--gen", "256"],
         {"ARC_WIDE_SPLITK": "1"}, 180, 0),
        ("q3_4b_splitk_B1_off_4x",
         ["--model", M_Q3_4B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--slots", "4", "--ctx", "4096", "--wide-bench", "4", "--gen", "256"],
         {"ARC_WIDE_SPLITK": "0"}, 180, 0),
        ("q3_4b_splitk_B2_off_4x",
         ["--model", M_Q3_4B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--slots", "4", "--ctx", "4096", "--wide-bench", "4", "--gen", "256"],
         {"ARC_WIDE_SPLITK": "0"}, 180, 0),
        ("q3_4b_splitk_A2_on_4x",
         ["--model", M_Q3_4B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--slots", "4", "--ctx", "4096", "--wide-bench", "4", "--gen", "256"],
         {"ARC_WIDE_SPLITK": "1"}, 180, 0),

        # 3. Qwen3-30B-A3B-Q4_K_M (17.28 GiB) Lossless f16 vs Balanced q8_0: 1x, 4x, 12x
        ("q3_30b_lossless_f16_1x",
         ["--model", M_Q3_30B, "--card", "0", "--mode", "lossless", "--kv", "f16", "--ctx", "4096", "--chat", PROMPT_1X, "--gen", "64"],
         None, 180, 0),
        ("q3_30b_balanced_q8_1x",
         ["--model", M_Q3_30B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--ctx", "4096", "--chat", PROMPT_1X, "--gen", "64"],
         None, 180, 0),
        ("q3_30b_lossless_f16_4x",
         ["--model", M_Q3_30B, "--card", "0", "--mode", "lossless", "--kv", "f16", "--slots", "4", "--ctx", "4096", "--wide-bench", "4", "--gen", "64"],
         None, 240, 0),
        ("q3_30b_balanced_q8_4x",
         ["--model", M_Q3_30B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--slots", "4", "--ctx", "4096", "--wide-bench", "4", "--gen", "64"],
         None, 240, 0),
        ("q3_30b_balanced_q8_12x",
         ["--model", M_Q3_30B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--slots", "12", "--ctx", "2048", "--wide-bench", "12", "--gen", "64"],
         None, 240, 0),
        ("q3_30b_lossless_f16_12x",
         ["--model", M_Q3_30B, "--card", "0", "--mode", "lossless", "--kv", "f16", "--slots", "12", "--ctx", "2048", "--wide-bench", "12", "--gen", "64"],
         None, 240, 0),

        # 4. gemma-4-12B-it-Q8_0 (11.8 GiB) Lossless f16 vs Balanced q8_0 + wide MTP gate
        ("g4_12b_lossless_f16_1x",
         ["--model", M_G4_12B, "--card", "0", "--mode", "lossless", "--kv", "f16", "--ctx", "4096", "--chat", PROMPT_1X, "--gen", "64"],
         None, 240, 0),
        ("g4_12b_balanced_q8_1x",
         ["--model", M_G4_12B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--ctx", "4096", "--chat", PROMPT_1X, "--gen", "64"],
         None, 240, 0),
        ("g4_12b_balanced_q8_mtp_1x",
         ["--model", M_G4_12B, "--draft", M_G4_12B_MTP, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--ctx", "4096", "--chat", PROMPT_1X, "--gen", "64"],
         None, 240, 0),
        ("g4_12b_lossless_f16_4x",
         ["--model", M_G4_12B, "--card", "0", "--mode", "lossless", "--kv", "f16", "--slots", "4", "--ctx", "4096", "--wide-bench", "4", "--gen", "64"],
         None, 240, 0),
        ("g4_12b_balanced_q8_4x",
         ["--model", M_G4_12B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--slots", "4", "--ctx", "4096", "--wide-bench", "4", "--gen", "64"],
         None, 240, 0),
        ("g4_12b_balanced_q8_mtp_4x",
         ["--model", M_G4_12B, "--draft", M_G4_12B_MTP, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--slots", "4", "--ctx", "4096", "--wide-bench", "4", "--gen", "64"],
         None, 240, 0),
        ("g4_12b_balanced_q8_12x",
         ["--model", M_G4_12B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--slots", "12", "--ctx", "2048", "--wide-bench", "12", "--gen", "64"],
         None, 240, 0),

        # 5. gemma-4-26B-A4B-it-UD-Q8_K_XL (25.74 GiB) Lossless f16 vs Balanced q8_0 + MTP
        ("g4_26b_lossless_f16_1x",
         ["--model", M_G4_26B, "--card", "0", "--mode", "lossless", "--kv", "f16", "--ctx", "4096", "--chat", PROMPT_1X, "--gen", "64"],
         None, 300, 0),
        ("g4_26b_balanced_q8_1x",
         ["--model", M_G4_26B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--ctx", "4096", "--chat", PROMPT_1X, "--gen", "64"],
         None, 300, 0),
        ("g4_26b_balanced_q8_mtp_1x",
         ["--model", M_G4_26B, "--draft", M_G4_26B_MTP, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--ctx", "4096", "--chat", PROMPT_1X, "--gen", "64"],
         None, 300, 0),
        ("g4_26b_balanced_q8_4x",
         ["--model", M_G4_26B, "--card", "0", "--mode", "balanced", "--kv", "q8_0", "--slots", "4", "--ctx", "2048", "--wide-bench", "4", "--gen", "64"],
         None, 300, 0),
    ]

    results = []
    for name, args, env, tout, erc in cases:
        results.append(run_case(name, args, env, tout, erc))

    after = safety_snapshot("after")
    print(f"[SAFETY after] llama_start={after['llama_start']} whea17={after['whea17_count']} ded={after['dedicated_mib']}", flush=True)
    assert after["llama_start"] == before["llama_start"], "PID 11556 restarted or disappeared!"

    payload = {
        "arcane_exe": ARCANE_EXE,
        "safety_before": before,
        "safety_after": after,
        "whea17_delta": after["whea17_count"] - before["whea17_count"],
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_JSON}", flush=True)

if __name__ == "__main__":
    main()
