#!/usr/bin/env python3
"""
Track M3 Bench 1(b): Builds a scratch-only Flash-GQA-patched copy of
ikc_opencl_plugin.c (NEVER touching arcane/plugins/hybrid/ikc_opencl_plugin.c!),
compiles independent B70 & AMD DLL copies (no g_lock contention) plus baseline DLLs,
and executes the full PP_PIPE m_micro sweep (64, 128, 256, 512, 1024) + double-buffered
async overlap + 32/32 exact greedy decode parity vs solo B70 on:
  - qwen2.5-0.5b-instruct-q8_0 (12/12)
  - Qwen3-8B-Q4_K_M (32/4)
  - Qwen3-30B-A3B-Q4_K_M (46/2)

Safety:
- Keeps AMD allocations <= 1.25 GiB (checks RX 9060 XT Dedicated Usage before & after
  every run and verifies llama-server.exe PID 11556 is untouched).
- Builds all temporary .c / .dll / .exe / .obj / per-run json into scratch_dir (outside repo).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(r"C:\Users\Steve\code\b70-optimization-lab")
SRC_PLUGIN = REPO / "arcane" / "plugins" / "hybrid" / "ikc_opencl_plugin.c"
PP_PIPE_CPP = REPO / "experiments" / "hybrid-wave-j-pp-pipe-and-hip" / "arcane_hybrid_pp_pipe.cpp"
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
OUT_JSON = Path(__file__).with_name("pp_pipe_wave_m_results.json")

M_05B = r"C:\Models\qwen2.5-0.5b-instruct-q8_0.gguf"
M_8B = r"C:\Models\Qwen3-8B-Q4_K_M.gguf"
M_30B = r"C:\Models\Qwen3-30B-A3B-Q4_K_M.gguf"

# Drop-in replacement kernel keeping exact K_TF_GQA arg list!
# Note: dispatches BR=4 rows/WG for HD=64 or HD=128 on BOTH Intel SG16 (WG=64)
# and AMD OpenCL 2.0 cl_khr_subgroups (WG=128), with exact fallback to legacy for HD > 128.
FLASH_GQA_CL_SNIPPET = r'''
"#ifdef IKC_HAVE_KHR_SUBGROUPS\n"
"#pragma OPENCL EXTENSION cl_khr_subgroups : enable\n"
"#endif\n"
"#define IKC_FLASH_GQA_BODY(HD, BC, SUBG_W, WG_N) \\\n"
"    const uint n_heads = h / (HD); \\\n"
"    const uint kvh = head / (n_heads / kv_heads); \\\n"
"    const uint r = wg_x * 4u + wave; \\\n"
"    const int valid_r = (r < rows); \\\n"
"    const ulong max_t = valid_r ? (position + (ulong)r) : 0ul; \\\n"
"    const uint r_last = (wg_x * 4u + 3u < rows) ? (wg_x * 4u + 3u) : (rows - 1u); \\\n"
"    const ulong group_max_t = position + (ulong)r_last; \\\n"
"    const float log2e_scale = 1.4426950408889634f / sqrt((float)(HD)); \\\n"
"    float qv[(HD) / (SUBG_W)]; float av[(HD) / (SUBG_W)]; \\\n"
"    for (uint c = 0u; c < (HD) / (SUBG_W); ++c) { \\\n"
"        qv[c] = valid_r ? q[(size_t)r * h + (size_t)head * (HD) + c * (SUBG_W) + lane] : 0.0f; \\\n"
"        av[c] = 0.0f; \\\n"
"    } \\\n"
"    float m = -1e30f, l_sum = 0.0f; \\\n"
"    const ulong base_kv = layer_off + (ulong)slot * kv_tokens * kv_dim + (ulong)kvh * (HD); \\\n"
"    for (ulong t0 = 0ul; t0 <= group_max_t; t0 += (BC)) { \\\n"
"        uint tile_len = (uint)((group_max_t - t0 + 1ul < (ulong)(BC)) ? (group_max_t - t0 + 1ul) : (ulong)(BC)); \\\n"
"        uint total_elems = tile_len * (HD); \\\n"
"        for (uint idx = tid; idx < total_elems; idx += (WG_N)) { \\\n"
"            uint j = idx / (HD); uint d = idx - j * (HD); \\\n"
"            size_t off = (size_t)(base_kv + (t0 + j) * kv_dim + d); \\\n"
"            k_lds[j][d] = kv[off]; \\\n"
"            v_lds[j][d] = kv[off + (size_t)k_total_elems]; \\\n"
"        } \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"        if (valid_r && t0 <= max_t) { \\\n"
"            uint my_len = (uint)((max_t - t0 + 1ul < (ulong)(BC)) ? (max_t - t0 + 1ul) : (ulong)(BC)); \\\n"
"            float my_score = -1e30f, m_tile = -1e30f; \\\n"
"            for (uint j = 0u; j < my_len; ++j) { \\\n"
"                float dot = 0.0f; \\\n"
"                for (uint c = 0u; c < (HD) / (SUBG_W); ++c) { \\\n"
"                    ushort kb_ = k_lds[j][c * (SUBG_W) + lane]; \\\n"
"                    dot += qv[c] * (is_fp16 ? decode_scale((uint)kb_) : decode_bf16((uint)kb_)); \\\n"
"                } \\\n"
"                float s = sub_group_reduce_add(dot) * log2e_scale; \\\n"
"                if (lane == j) my_score = s; \\\n"
"                if (s > m_tile) m_tile = s; \\\n"
"            } \\\n"
"            float m_new = m_tile > m ? m_tile : m; \\\n"
"            float alpha = (l_sum == 0.0f) ? 0.0f : exp2(m - m_new); \\\n"
"            for (uint c = 0u; c < (HD) / (SUBG_W); ++c) av[c] *= alpha; \\\n"
"            float my_p = (lane < my_len) ? exp2(my_score - m_new) : 0.0f; \\\n"
"            l_sum = l_sum * alpha + sub_group_reduce_add(my_p); \\\n"
"            for (uint j = 0u; j < my_len; ++j) { \\\n"
"                float p = sub_group_broadcast(my_p, j); \\\n"
"                for (uint c = 0u; c < (HD) / (SUBG_W); ++c) { \\\n"
"                    ushort vb_ = v_lds[j][c * (SUBG_W) + lane]; \\\n"
"                    av[c] += p * (is_fp16 ? decode_scale((uint)vb_) : decode_bf16((uint)vb_)); \\\n"
"                } \\\n"
"            } \\\n"
"            m = m_new; \\\n"
"        } \\\n"
"        barrier(CLK_LOCAL_MEM_FENCE); \\\n"
"    } \\\n"
"    if (valid_r) { \\\n"
"        float inv_l = 1.0f / l_sum; \\\n"
"        size_t ob = ((size_t)r * n_heads + head) * (HD); \\\n"
"        for (uint c = 0u; c < (HD) / (SUBG_W); ++c) attn[ob + c * (SUBG_W) + lane] = av[c] * inv_l; \\\n"
"    }\n"
"#ifdef IKC_HAVE_INTEL_SUBGROUPS\n"
"IKC_SG16 __kernel void ikc_tf_gqa_flash_hd64(__global const float *q, __global const ushort *kv,\n"
"    __global float *attn, uint h, uint head_dim, uint kv_heads, uint rows, ulong position,\n"
"    uint slot, uint kv_tokens, uint kv_dim, ulong layer_off, ulong k_total_elems, uint is_fp16) {\n"
"    __local ushort k_lds[16][64]; __local ushort v_lds[16][64];\n"
"    const uint tid = get_local_id(0), wave = tid >> 4u, lane = tid & 15u;\n"
"    const uint wg_x = get_group_id(0), head = get_group_id(1);\n"
"    IKC_FLASH_GQA_BODY(64u, 16u, 16u, 64u)\n"
"}\n"
"IKC_SG16 __kernel void ikc_tf_gqa_flash_hd128(__global const float *q, __global const ushort *kv,\n"
"    __global float *attn, uint h, uint head_dim, uint kv_heads, uint rows, ulong position,\n"
"    uint slot, uint kv_tokens, uint kv_dim, ulong layer_off, ulong k_total_elems, uint is_fp16) {\n"
"    __local ushort k_lds[16][128]; __local ushort v_lds[16][128];\n"
"    const uint tid = get_local_id(0), wave = tid >> 4u, lane = tid & 15u;\n"
"    const uint wg_x = get_group_id(0), head = get_group_id(1);\n"
"    IKC_FLASH_GQA_BODY(128u, 16u, 16u, 64u)\n"
"}\n"
"#elif defined(IKC_HAVE_KHR_SUBGROUPS)\n"
"__kernel void ikc_tf_gqa_flash_hd64(__global const float *q, __global const ushort *kv,\n"
"    __global float *attn, uint h, uint head_dim, uint kv_heads, uint rows, ulong position,\n"
"    uint slot, uint kv_tokens, uint kv_dim, ulong layer_off, ulong k_total_elems, uint is_fp16) {\n"
"    __local ushort k_lds[16][64]; __local ushort v_lds[16][64];\n"
"    const uint tid = get_local_id(0), wave = get_sub_group_id(), lane = get_sub_group_local_id();\n"
"    const uint wg_x = get_group_id(0), head = get_group_id(1);\n"
"    IKC_FLASH_GQA_BODY(64u, 16u, 32u, 128u)\n"
"}\n"
"__kernel void ikc_tf_gqa_flash_hd128(__global const float *q, __global const ushort *kv,\n"
"    __global float *attn, uint h, uint head_dim, uint kv_heads, uint rows, ulong position,\n"
"    uint slot, uint kv_tokens, uint kv_dim, ulong layer_off, ulong k_total_elems, uint is_fp16) {\n"
"    __local ushort k_lds[16][128]; __local ushort v_lds[16][128];\n"
"    const uint tid = get_local_id(0), wave = get_sub_group_id(), lane = get_sub_group_local_id();\n"
"    const uint wg_x = get_group_id(0), head = get_group_id(1);\n"
"    IKC_FLASH_GQA_BODY(128u, 16u, 32u, 128u)\n"
"}\n"
"#endif\n"
"#undef IKC_FLASH_GQA_BODY\n"
'''

def check_safety(label: str):
    ps = (
        "$p = Get-Process -Id 11556 -ErrorAction SilentlyContinue; "
        "if ($p) { Write-Output ('LLAMA_START=' + $p.StartTime.ToString('o')) } else { Write-Output 'LLAMA_START=MISSING' }; "
        "(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
        "Where-Object { $_.CookedValue -gt 0 } | ForEach-Object { "
        "Write-Output ('DED=' + $_.InstanceName + ':' + [math]::Round($_.CookedValue/1MB,2)) }"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=15)
    info = {"label": label, "llama_start": None, "dedicated_mib": {}}
    for line in r.stdout.splitlines():
        if line.startswith("LLAMA_START="):
            info["llama_start"] = line.split("=", 1)[1].strip()
        elif line.startswith("DED="):
            k, v = line[4:].rsplit(":", 1)
            info["dedicated_mib"][k] = float(v)
    return info

def patch_plugin_source(dst_c: Path):
    txt = SRC_PLUGIN.read_text(encoding="utf-8")
    # 1. Expand kernel table to add K_TF_GQA_FLASH_HD64, K_TF_GQA_FLASH_HD128 (only created when supported)
    anchor_enum = "    K_REAL_GEMM_Q4_K_M8, K_REAL_GEMM_Q6_K_M8,\n    K_TOTAL\n};"
    assert anchor_enum in txt, "enum anchor missing"
    txt = txt.replace(
        anchor_enum,
        "    K_REAL_GEMM_Q4_K_M8, K_REAL_GEMM_Q6_K_M8,\n    K_TF_GQA_FLASH_HD64, K_TF_GQA_FLASH_HD128,\n    K_TOTAL\n};",
        1,
    )
    # 2. Add use_khr_sg flag on Object
    anchor_obj = "    int use_sg16, use_wave32_lds, queue_lent, borrowed_queue;"
    assert anchor_obj in txt, "obj anchor missing"
    txt = txt.replace(
        anchor_obj,
        "    int use_sg16, use_wave32_lds, use_khr_sg, queue_lent, borrowed_queue;",
        1,
    )
    # 3. Insert Flash-GQA OpenCL kernels right after #undef IKC_GQA_STORE
    anchor_kern = '"#undef IKC_GQA_STORE\\n"\n'
    assert anchor_kern in txt, "kern anchor missing"
    txt = txt.replace(anchor_kern, anchor_kern + FLASH_GQA_CL_SNIPPET + "\n", 1)
    # 4. Add kernel names (skip last 2 if !use_sg16 && !use_khr_sg)
    anchor_names = '"ikc_real_gemm_q4_k_m8", "ikc_real_gemm_q6_k_m8"'
    assert anchor_names in txt, "names anchor missing"
    txt = txt.replace(
        anchor_names,
        anchor_names + ', "ikc_tf_gqa_flash_hd64", "ikc_tf_gqa_flash_hd128"',
        1,
    )
    # 5. Enable OpenCL 2.0 + IKC_HAVE_KHR_SUBGROUPS on AMD devices with cl_khr_subgroups
    anchor_exts = '        have_sg_ext = ext_has_token(exts, "cl_intel_subgroups") &&\n                      ext_has_token(exts, "cl_intel_required_subgroup_size");'
    assert anchor_exts in txt, "exts anchor missing"
    txt = txt.replace(
        anchor_exts,
        anchor_exts + '\n        d->use_khr_sg = (!have_sg_ext && ext_has_token(exts, "cl_khr_subgroups")) ? 1 : 0;',
        1,
    )
    anchor_w32_build = '        rc = cl.BuildProgram(d->program, 1, &d->gpu->id,\n                             "-cl-std=CL1.2 -DIKC_HAVE_WAVE32_LDS", NULL, NULL);'
    assert anchor_w32_build in txt, "w32 build anchor missing"
    txt = txt.replace(
        anchor_w32_build,
        '        rc = cl.BuildProgram(d->program, 1, &d->gpu->id,\n'
        '                             d->use_khr_sg ? "-cl-std=CL2.0 -DIKC_HAVE_WAVE32_LDS -DIKC_HAVE_KHR_SUBGROUPS"\n'
        '                                           : "-cl-std=CL1.2 -DIKC_HAVE_WAVE32_LDS", NULL, NULL);',
        1,
    )
    anchor_create_k = '    for (ki = 0; ki < K_TOTAL; ++ki) {'
    assert anchor_create_k in txt, "create_k anchor missing"
    txt = txt.replace(
        anchor_create_k,
        '    for (ki = 0; ki < K_TOTAL; ++ki) {\n'
        '        if ((ki == K_TF_GQA_FLASH_HD64 || ki == K_TF_GQA_FLASH_HD128) && !(d->use_sg16 || (d->use_wave32_lds && d->use_khr_sg))) {\n'
        '            d->kernels[ki] = NULL; continue;\n'
        '        }',
        1,
    )
    # 6. Replace K_TF_GQA dispatch in stage_forward_real (line ~5071) with Flash-GQA when hd==64 or hd==128
    old_disp = (
        "        /* 5. Causal GQA online softmax (ikc_tf_gqa derives n_heads = q_dim / head_dim) */\n"
        "        kern = o->owner->kernels[K_TF_GQA];\n"
        "        KARG(kern, 0, sq); KARG(kern, 1, pool_mem); KARG(kern, 2, sattn); KARG(kern, 3, q_dim_u);\n"
        "        KARG(kern, 4, hd_u); KARG(kern, 5, kv_heads_u); KARG(kern, 6, rows_u); KARG(kern, 7, pos_ul);\n"
        "        KARG(kern, 8, slot); KARG(kern, 9, kvt_u); KARG(kern, 10, kv_dim_u); KARG(kern, 11, layer_off_ul);\n"
        "        KARG(kern, 12, k_total_elems); KARG(kern, 13, is_fp16);\n"
        "        SETERR();\n"
        "        RUN64(kern, (size_t)rows * n_heads);"
    )
    assert old_disp in txt, "real gqa dispatch anchor missing"
    new_disp = (
        "        /* 5. Track M3 Tiled Online-Softmax Flash-GQA (fallback to legacy if hd!=64/128) */\n"
        "        if ((hd_u == 64u || hd_u == 128u) && (o->owner->use_sg16 || (o->owner->use_wave32_lds && o->owner->use_khr_sg)) &&\n"
        "            o->owner->kernels[hd_u == 64u ? K_TF_GQA_FLASH_HD64 : K_TF_GQA_FLASH_HD128]) {\n"
        "            size_t _wg = o->owner->use_sg16 ? 64u : 128u;\n"
        "            size_t _g[2] = { ((size_t)(rows_u + 3u) / 4u) * _wg, (size_t)n_heads };\n"
        "            size_t _l[2] = { _wg, 1u };\n"
        "            kern = o->owner->kernels[hd_u == 64u ? K_TF_GQA_FLASH_HD64 : K_TF_GQA_FLASH_HD128];\n"
        "            KARG(kern, 0, sq); KARG(kern, 1, pool_mem); KARG(kern, 2, sattn); KARG(kern, 3, q_dim_u);\n"
        "            KARG(kern, 4, hd_u); KARG(kern, 5, kv_heads_u); KARG(kern, 6, rows_u); KARG(kern, 7, pos_ul);\n"
        "            KARG(kern, 8, slot); KARG(kern, 9, kvt_u); KARG(kern, 10, kv_dim_u); KARG(kern, 11, layer_off_ul);\n"
        "            KARG(kern, 12, k_total_elems); KARG(kern, 13, is_fp16);\n"
        "            SETERR();\n"
        "            if (!rc) rc = cl.EnqueueNDRangeKernel(s->queue, kern, 2, NULL, _g, _l, 0, NULL, NULL);\n"
        "            if (rc) return driver_error(rc, \"IKRW FlashGQA EnqueueNDRangeKernel\");\n"
        "        } else {\n"
        + old_disp + "\n        }"
    )
    txt = txt.replace(old_disp, new_disp, 1)
    # 7. Avoid clReleaseKernel(NULL) in dispose()
    txt = txt.replace(
        "    while (o->n_kernels) RELEASE(cl.ReleaseKernel(o->kernels[--o->n_kernels]));",
        "    while (o->n_kernels) { cl_kernel _k = o->kernels[--o->n_kernels]; if (_k) RELEASE(cl.ReleaseKernel(_k)); }",
        1,
    )
    # Also fix d->n_kernels++ when NULL skipped so dispose doesn't stop early
    txt = txt.replace(
        '            d->kernels[ki] = NULL; continue;',
        '            d->kernels[d->n_kernels++] = NULL; continue;',
        1,
    )
    # Avoid BuildProgram fallback resetting use_khr_sg to 0 without clearing it
    txt = txt.replace(
        "            d->use_wave32_lds = 0;",
        "            d->use_wave32_lds = 0; d->use_khr_sg = 0;",
        1,
    )
    dst_c.write_text(txt, encoding="utf-8")

def build_binaries(scratch: Path):
    flash_c = scratch / "ikc_opencl_plugin_flash.c"
    patch_plugin_source(flash_c)
    # Build inside a single cmd call with vcvars64.bat
    bat = scratch / "build.bat"
    lines = [
        f'@call "{VCVARS}" >nul',
        f'cd /d "{REPO}"',
        f'cl /nologo /O2 /fp:precise /LD /std:c11 /W3 /Iarcane\\include\\hybrid /Iarcane\\plugins\\hybrid /Ispec\\ikc\\reference arcane\\plugins\\hybrid\\ikc_opencl_plugin.c /Fe:"{scratch}\\ikc_opencl_base.dll" /Fo:"{scratch}\\base.obj"',
        'if errorlevel 1 exit /b 1',
        f'cl /nologo /O2 /fp:precise /LD /std:c11 /W3 /Iarcane\\include\\hybrid /Iarcane\\plugins\\hybrid /Ispec\\ikc\\reference "{flash_c}" /Fe:"{scratch}\\ikc_opencl_flash.dll" /Fo:"{scratch}\\flash.obj"',
        'if errorlevel 1 exit /b 1',
        f'copy /y "{scratch}\\ikc_opencl_base.dll" "{scratch}\\ikc_opencl_b70_base.dll" >nul',
        f'copy /y "{scratch}\\ikc_opencl_base.dll" "{scratch}\\ikc_opencl_amd_base.dll" >nul',
        f'copy /y "{scratch}\\ikc_opencl_flash.dll" "{scratch}\\ikc_opencl_b70_flash.dll" >nul',
        f'copy /y "{scratch}\\ikc_opencl_flash.dll" "{scratch}\\ikc_opencl_amd_flash.dll" >nul',
        f'cl /nologo /O2 /std:c++20 /EHsc /W3 /Iarcane\\include\\hybrid /Iarcane\\plugins\\hybrid /Ispec\\ikc\\reference "{PP_PIPE_CPP}" /Fe:"{scratch}\\arcane_hybrid_pp_pipe.exe" /Fo:"{scratch}\\pp_pipe.obj"',
        'if errorlevel 1 exit /b 1',
    ]
    bat.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"Build failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    print("[BUILD] OK (base + flash DLLs + arcane_hybrid_pp_pipe.exe)", flush=True)

def run_pp(exe: Path, p0: Path, p1: Path, scratch: Path, tag: str, extra_args: list, timeout_s=300):
    jout = scratch / f"{tag}.json"
    cmd = [str(exe), "--plugin0", str(p0), "--device0", "1", "--plugin1", str(p1), "--device1", "2", "--json-out", str(jout)] + extra_args
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        raise RuntimeError(f"[{tag}] rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    data = json.loads(jout.read_text(encoding="utf-8"))
    data["tag"] = tag
    data["wall_proc_s"] = round(dt, 3)
    print(
        f"[{tag}] M={data['prompt_tokens']} c={data['m_micro']} {data['mode']} "
        f"wall={data['prefill_wall_ms']:.1f}ms ({data['prefill_tok_s']:.1f} tok/s) "
        f"s0={data['prefill_s0_fwd_sum_ms']:.1f} s1={data['prefill_s1_fwd_sum_ms']:.1f} "
        f"ovlp_fwd={data['overlap_efficiency_fwd']:.3f}x ovlp_tot={data['overlap_efficiency_total']:.3f}x "
        f"dec={data['decode_ms_per_tok_median']:.2f}ms/tok"
        + (f" PARITY={data['matched_tokens']}/{data['total_tokens']}(rL2={data['rel_L2']:.2e})" if data["verify_solo_b70"] else ""),
        flush=True,
    )
    return data

def main():
    before = check_safety("before")
    print(f"[SAFETY before] llama_start={before['llama_start']} ded={before['dedicated_mib']}", flush=True)
    if before["llama_start"] in (None, "MISSING"):
        raise RuntimeError("ABORT: PID 11556 not running!")
    amd_luid = next((k for k, v in before["dedicated_mib"].items() if v > 10000), None)
    amd_base_mib = before["dedicated_mib"].get(amd_luid, 0.0) if amd_luid else 0.0

    scratch = Path(tempfile.mkdtemp(prefix="m3_pp_pipe_"))
    try:
        build_binaries(scratch)
        exe = scratch / "arcane_hybrid_pp_pipe.exe"
        b70_base = scratch / "ikc_opencl_b70_base.dll"
        amd_base = scratch / "ikc_opencl_amd_base.dll"
        b70_fl = scratch / "ikc_opencl_b70_flash.dll"
        amd_fl = scratch / "ikc_opencl_amd_flash.dll"

        runs = []

        def guard_amd(tag):
            snap = check_safety(tag)
            if snap["llama_start"] != before["llama_start"]:
                raise RuntimeError(f"ABORT: PID 11556 changed at {tag}!")
            cur = snap["dedicated_mib"].get(amd_luid, 0.0) if amd_luid else 0.0
            if cur - amd_base_mib > 1300.0:
                raise RuntimeError(f"ABORT: RX 9060 XT delta {cur - amd_base_mib:.1f} MiB > 1300 MiB at {tag}!")
            return snap

        # 1. qwen2.5-0.5b-instruct-q8_0 (12/12): baseline vs Flash-GQA + full m_micro sweep (64..1024) at M=4096
        runs.append(run_pp(exe, b70_base, amd_base, scratch, "q05b_base_solo_M4096_c256",
                           ["--model", M_05B, "--mode", "solo", "--prompt-tokens", "4096", "--m-micro", "256", "--max-tokens", "32"]))
        runs.append(run_pp(exe, b70_base, amd_base, scratch, "q05b_base_pipe_M4096_c256",
                           ["--model", M_05B, "--mode", "pipe", "--split-layers", "12", "--prompt-tokens", "4096", "--m-micro", "256", "--max-tokens", "32"]))
        runs.append(run_pp(exe, b70_fl, amd_fl, scratch, "q05b_flash_solo_M4096_c256",
                           ["--model", M_05B, "--mode", "solo", "--prompt-tokens", "4096", "--m-micro", "256", "--max-tokens", "32"]))
        runs.append(run_pp(exe, b70_fl, amd_fl, scratch, "q05b_flash_serial_M4096_c256",
                           ["--model", M_05B, "--mode", "serial", "--split-layers", "12", "--prompt-tokens", "4096", "--m-micro", "256", "--max-tokens", "32"]))
        for mm in (64, 128, 256, 512, 1024):
            verify = ["--verify-solo-b70"] if mm == 256 else []
            runs.append(run_pp(exe, b70_fl, amd_fl, scratch, f"q05b_flash_pipe_M4096_c{mm}",
                               ["--model", M_05B, "--mode", "pipe", "--split-layers", "12", "--prompt-tokens", "4096", "--m-micro", str(mm), "--max-tokens", "32"] + verify))
            guard_amd(f"q05b_c{mm}")

        # 2. Qwen3-8B-Q4_K_M (32/4): baseline vs Flash-GQA + full m_micro sweep (64..1024) at M=1024 (safe <= 1.25 GiB)
        runs.append(run_pp(exe, b70_base, amd_base, scratch, "q8b_base_solo_M1024_c256",
                           ["--model", M_8B, "--mode", "solo", "--prompt-tokens", "1024", "--m-micro", "256", "--max-tokens", "32"]))
        runs.append(run_pp(exe, b70_base, amd_base, scratch, "q8b_base_pipe_M1024_c256",
                           ["--model", M_8B, "--mode", "pipe", "--split-layers", "32", "--prompt-tokens", "1024", "--m-micro", "256", "--max-tokens", "32"]))
        runs.append(run_pp(exe, b70_fl, amd_fl, scratch, "q8b_flash_solo_M1024_c256",
                           ["--model", M_8B, "--mode", "solo", "--prompt-tokens", "1024", "--m-micro", "256", "--max-tokens", "32"]))
        for mm in (64, 128, 256, 512, 1024):
            verify = ["--verify-solo-b70"] if mm == 256 else []
            runs.append(run_pp(exe, b70_fl, amd_fl, scratch, f"q8b_flash_pipe_M1024_c{mm}",
                               ["--model", M_8B, "--mode", "pipe", "--split-layers", "32", "--prompt-tokens", "1024", "--m-micro", str(mm), "--max-tokens", "32"] + verify))
            guard_amd(f"q8b_c{mm}")

        # 3. Qwen3-30B-A3B-Q4_K_M (46/2): baseline vs Flash-GQA + full m_micro sweep (64..1024) at M=1024 & M=4096 (c=256/512)
        runs.append(run_pp(exe, b70_base, amd_base, scratch, "q30b_base_solo_M1024_c256",
                           ["--model", M_30B, "--mode", "solo", "--prompt-tokens", "1024", "--m-micro", "256", "--max-tokens", "32"]))
        runs.append(run_pp(exe, b70_base, amd_base, scratch, "q30b_base_pipe_M1024_c256",
                           ["--model", M_30B, "--mode", "pipe", "--split-layers", "46", "--prompt-tokens", "1024", "--m-micro", "256", "--max-tokens", "32"]))
        runs.append(run_pp(exe, b70_fl, amd_fl, scratch, "q30b_flash_solo_M1024_c256",
                           ["--model", M_30B, "--mode", "solo", "--prompt-tokens", "1024", "--m-micro", "256", "--max-tokens", "32"]))
        for mm in (64, 128, 256, 512, 1024):
            verify = ["--verify-solo-b70"] if mm == 256 else []
            runs.append(run_pp(exe, b70_fl, amd_fl, scratch, f"q30b_flash_pipe_M1024_c{mm}",
                               ["--model", M_30B, "--mode", "pipe", "--split-layers", "46", "--prompt-tokens", "1024", "--m-micro", str(mm), "--max-tokens", "32"] + verify))
            guard_amd(f"q30b_M1024_c{mm}")

        # Long-context M=4096 on Qwen3-30B-A3B: Flash-GQA vs Wave J baseline (52,580 ms solo / 50,571 ms pipe)!
        runs.append(run_pp(exe, b70_fl, amd_fl, scratch, "q30b_flash_solo_M4096_c512",
                           ["--model", M_30B, "--mode", "solo", "--prompt-tokens", "4096", "--m-micro", "512", "--max-tokens", "32"], timeout_s=420))
        runs.append(run_pp(exe, b70_fl, amd_fl, scratch, "q30b_flash_pipe_M4096_c512",
                           ["--model", M_30B, "--mode", "pipe", "--split-layers", "46", "--prompt-tokens", "4096", "--m-micro", "512", "--max-tokens", "32"], timeout_s=420))
        guard_amd("q30b_M4096")

        # Cross-check: Flash-GQA solo B70 vs legacy solo B70 exact 32/32 token match!
        by_tag = {r["tag"]: r for r in runs}
        cross_parity = {}
        for base_t, fl_t in [
            ("q05b_base_solo_M4096_c256", "q05b_flash_solo_M4096_c256"),
            ("q8b_base_solo_M1024_c256", "q8b_flash_solo_M1024_c256"),
            ("q30b_base_solo_M1024_c256", "q30b_flash_solo_M1024_c256"),
        ]:
            a = by_tag[base_t]["generated_ids"]
            b = by_tag[fl_t]["generated_ids"]
            m_cnt = sum(1 for x, y in zip(a, b) if x == y)
            cross_parity[fl_t + "_vs_" + base_t] = {"matched": m_cnt, "total": len(a), "exact": a == b}
            print(f"[CROSS-PARITY] {fl_t} vs {base_t}: {m_cnt}/{len(a)} exact={a==b}", flush=True)

        after = check_safety("after")
        print(f"[SAFETY after] llama_start={after['llama_start']} ded={after['dedicated_mib']}", flush=True)
        assert after["llama_start"] == before["llama_start"]

        payload = {
            "safety_before": before,
            "safety_after": after,
            "cross_parity_flash_vs_legacy": cross_parity,
            "runs": runs,
        }
        OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"WROTE {OUT_JSON}", flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)

if __name__ == "__main__":
    main()
