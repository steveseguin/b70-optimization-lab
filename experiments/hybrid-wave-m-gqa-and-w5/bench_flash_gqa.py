#!/usr/bin/env python3
"""
Track M3 Bench 1(a): Zero-spill, zero-scratch Tiled Online-Softmax Flash-GQA
(drop-in single-pass + Split-K decode) vs verbatim legacy `ikc_tf_gqa`.

Audits:
- AMDHSA ELF msgpack metadata on gfx1200 (HIP via amd_comgr_3.dll v3.0):
  VGPR, SGPR, LDS, vgpr_spill_count, sgpr_spill_count, private_segment_fixed_size,
  plus disassembly scratch_load_/scratch_store_ instruction count.
- OpenCL PAL 3661.0 (gfx1200) and Intel OpenCL 3.0 NEO SG16 (Arc Pro B70).
- Exact numerical accuracy (rel_L2, max_abs) against FP64 NumPy reference
  (BF16 KV decode in FP64 + FP64 softmax).

Safety:
- Keeps ALL AMD allocations <= 128 MiB (well below 1.25 GiB cap).
- Checks llama-server.exe (PID 11556) and RX 9060 XT Dedicated Usage before & after.
"""

import ctypes
from ctypes import (
    c_bool, c_char_p, c_int, c_size_t, c_uint, c_uint64, c_ulong,
    c_ulonglong, c_void_p, byref, POINTER, create_string_buffer,
)
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from pathlib import Path
import numpy as np

COMGR_PATH = r"C:\Windows\System32\DriverStore\FileRepository\amdocl.inf_amd64_cca8bb94041cc1fc\amd_comgr_3.dll"
OUT_JSON = Path(__file__).with_name("flash_gqa_bench_results.json")

# ---------------------------------------------------------------------------
# Safety helpers
# ---------------------------------------------------------------------------
def check_gpu_safety(label: str):
    ps = (
        "$p = Get-Process -Id 11556 -ErrorAction SilentlyContinue; "
        "if ($p) { Write-Output ('LLAMA_PID=' + $p.Id + ' START=' + $p.StartTime.ToString('o')) } "
        "else { Write-Output 'LLAMA_PID=MISSING' }; "
        "(Get-Counter '\\GPU Adapter Memory(*)\\Dedicated Usage' -ErrorAction SilentlyContinue).CounterSamples | "
        "Where-Object { $_.CookedValue -gt 0 } | ForEach-Object { "
        "Write-Output ('DED=' + $_.InstanceName + ':' + [math]::Round($_.CookedValue/1MB,2)) }"
    )
    r = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=15)
    info = {"label": label, "llama_alive": False, "llama_start": None, "dedicated_mib": {}}
    for line in r.stdout.splitlines():
        if line.startswith("LLAMA_PID=11556"):
            info["llama_alive"] = True
            info["llama_start"] = line.split("START=")[-1].strip()
        elif line.startswith("DED="):
            k, v = line[4:].rsplit(":", 1)
            info["dedicated_mib"][k] = float(v)
    return info


# ---------------------------------------------------------------------------
# Reference BF16 / FP16 KV pack + FP64 causal GQA oracle
# ---------------------------------------------------------------------------
def f32_to_bf16_u16(x: np.ndarray) -> np.ndarray:
    u = x.astype(np.float32).view(np.uint32)
    # RNE matching ikc_opencl_plugin.c to_bf16_rne
    rnd = u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))
    return (rnd >> np.uint32(16)).astype(np.uint16)

def bf16_u16_to_f64(h: np.ndarray) -> np.ndarray:
    return (h.astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)

def make_kv_pool_and_q(n_heads, kv_heads, head_dim, ctx_len, rows, pos, seed=42, is_fp16=0):
    rng = np.random.default_rng(seed)
    kv_dim = kv_heads * head_dim
    # Pool holds K plane then V plane, slot=0, layer_off=0, kv_tokens=ctx_len
    k_f32 = rng.standard_normal((ctx_len, kv_heads, head_dim), dtype=np.float32) * 0.5
    v_f32 = rng.standard_normal((ctx_len, kv_heads, head_dim), dtype=np.float32) * 0.5
    q_f32 = rng.standard_normal((rows, n_heads, head_dim), dtype=np.float32) * 0.5
    if is_fp16:
        k_u16 = k_f32.astype(np.float16).view(np.uint16)
        v_u16 = v_f32.astype(np.float16).view(np.uint16)
    else:
        k_u16 = f32_to_bf16_u16(k_f32)
        v_u16 = f32_to_bf16_u16(v_f32)
    k_total = ctx_len * kv_dim
    pool = np.empty(2 * k_total, dtype=np.uint16)
    pool[:k_total] = k_u16.reshape(-1)
    pool[k_total:] = v_u16.reshape(-1)
    return q_f32.reshape(-1), pool, k_u16, v_u16, k_total

def ref_gqa_fp64(q_f32, k_u16, v_u16, n_heads, kv_heads, head_dim, rows, pos, is_fp16=0):
    q = q_f32.reshape(rows, n_heads, head_dim).astype(np.float64)
    if is_fp16:
        k = k_u16.view(np.float16).astype(np.float64)
        v = v_u16.view(np.float16).astype(np.float64)
    else:
        k = bf16_u16_to_f64(k_u16)
        v = bf16_u16_to_f64(v_u16)
    scale = 1.0 / math.sqrt(float(head_dim))
    group = n_heads // kv_heads
    out = np.zeros((rows, n_heads, head_dim), dtype=np.float64)
    # Sample rows cleanly if rows > 16 to keep CPU FP64 fast, else all rows
    sample_rows = list(range(rows)) if rows <= 16 else [0, 1, 2, 3, rows // 2 - 1, rows // 2, rows - 4, rows - 3, rows - 2, rows - 1]
    for r in sample_rows:
        mt = pos + r + 1
        for h in range(n_heads):
            kvh = h // group
            scores = (k[:mt, kvh, :] @ q[r, h, :]) * scale
            m = scores.max()
            p = np.exp(scores - m)
            p /= p.sum()
            out[r, h, :] = p @ v[:mt, kvh, :]
    return out, sample_rows

def err_metrics(got_f32, ref_f64, rows, n_heads, head_dim, sample_rows):
    g = got_f32.reshape(rows, n_heads, head_dim)[sample_rows].astype(np.float64)
    r = ref_f64[sample_rows]
    if not np.all(np.isfinite(g)):
        return float("inf"), float("inf")
    diff = g - r
    num = float(np.sqrt(np.sum(diff * diff)))
    den = float(np.sqrt(np.sum(r * r)))
    rl2 = num / den if den > 0 else num
    mabs = float(np.max(np.abs(diff)))
    return rl2, mabs


# ---------------------------------------------------------------------------
# COMGR v3 Compiler + AMDHSA ELF msgpack spill auditor
# ---------------------------------------------------------------------------
class ComgrHandle(ctypes.Structure):
    _fields_ = [("handle", c_uint64)]

class ComgrCompiler:
    def __init__(self, path=COMGR_PATH):
        self.lib = ctypes.WinDLL(path)
        maj = c_size_t(0); minv = c_size_t(0)
        self.lib.amd_comgr_get_version(byref(maj), byref(minv))
        self.version = f"{maj.value}.{minv.value}"

    def _mk_data(self, kind, raw, name):
        d = ComgrHandle()
        assert self.lib.amd_comgr_create_data(kind, byref(d)) == 0
        assert self.lib.amd_comgr_set_data(d, len(raw), raw) == 0
        assert self.lib.amd_comgr_set_data_name(d, name) == 0
        return d

    def _read_data(self, d):
        sz = c_size_t(0)
        self.lib.amd_comgr_get_data(d, byref(sz), None)
        buf = create_string_buffer(sz.value)
        self.lib.amd_comgr_get_data(d, byref(sz), buf)
        return buf.raw

    def _do(self, ds, action, lang, isa=b"amdgcn-amd-amdhsa--gfx1200", opts=None):
        ai = ComgrHandle(); out = ComgrHandle()
        self.lib.amd_comgr_create_action_info(byref(ai))
        self.lib.amd_comgr_create_data_set(byref(out))
        self.lib.amd_comgr_action_info_set_language(ai, lang)
        self.lib.amd_comgr_action_info_set_isa_name(ai, isa)
        if hasattr(self.lib, "amd_comgr_action_info_set_logging"):
            self.lib.amd_comgr_action_info_set_logging(ai, c_bool(True))
        if opts:
            arr = (c_char_p * len(opts))(*opts)
            self.lib.amd_comgr_action_info_set_option_list(ai, arr, len(opts))
        st = self.lib.amd_comgr_do_action(action, ai, ds, out)
        self.lib.amd_comgr_destroy_action_info(ai)
        return st, out

    def compile_hip(self, src: str, opts=(b"-O3", b"-ffp-contract=off")):
        ds = ComgrHandle()
        self.lib.amd_comgr_create_data_set(byref(ds))
        d = self._mk_data(1, src.encode("utf-8"), b"flash_gqa.hip")
        self.lib.amd_comgr_data_set_add(ds, d)
        st, rel = self._do(ds, 13, 3, opts=list(opts))
        if st != 0:
            msg = ""
            for k in range(20):
                cnt = c_size_t(0)
                if self.lib.amd_comgr_action_data_count(rel, k, byref(cnt)) == 0 and cnt.value:
                    ld = ComgrHandle()
                    self.lib.amd_comgr_action_data_get_data(rel, k, 0, byref(ld))
                    msg += f"[kind={k}] " + self._read_data(ld).decode("utf-8", "replace")[:4000]
                    self.lib.amd_comgr_release_data(ld)
            raise RuntimeError(f"COMGR HIP compile failed ({st}):\n{msg}")
        st2, exe = self._do(rel, 7, 3)
        if st2 != 0:
            raise RuntimeError(f"COMGR HIP link failed ({st2})")
        ed = ComgrHandle()
        assert self.lib.amd_comgr_action_data_get_data(exe, 8, 0, byref(ed)) == 0
        hsaco = self._read_data(ed)
        _, dis = self._do(exe, 10, 3)
        asm = ""
        cnt = c_size_t(0)
        if self.lib.amd_comgr_action_data_count(dis, 1, byref(cnt)) == 0 and cnt.value:
            ad = ComgrHandle()
            self.lib.amd_comgr_action_data_get_data(dis, 1, 0, byref(ad))
            asm = self._read_data(ad).decode("utf-8", "replace")
            self.lib.amd_comgr_release_data(ad)
        else:
            self.lib.amd_comgr_destroy_data_set(dis)
            _, dis = self._do(rel, 9, 3)
            if self.lib.amd_comgr_action_data_count(dis, 1, byref(cnt)) == 0 and cnt.value:
                ad = ComgrHandle()
                self.lib.amd_comgr_action_data_get_data(dis, 1, 0, byref(ad))
                asm = self._read_data(ad).decode("utf-8", "replace")
                self.lib.amd_comgr_release_data(ad)
        self.lib.amd_comgr_release_data(ed)
        self.lib.amd_comgr_release_data(d)
        for h in (ds, rel, exe, dis):
            self.lib.amd_comgr_destroy_data_set(h)
        return hsaco, self.parse_hsaco_meta(hsaco, asm)

    @staticmethod
    def parse_hsaco_meta(hsaco: bytes, asm: str = ""):
        def read_mp(buf, i):
            b = buf[i]; i += 1
            if b <= 0x7f: return b, i
            if 0x80 <= b <= 0x8f:
                n = b & 0x0f; d = {}
                for _ in range(n):
                    k, i = read_mp(buf, i); v, i = read_mp(buf, i); d[k] = v
                return d, i
            if 0x90 <= b <= 0x9f:
                n = b & 0x0f; arr = []
                for _ in range(n):
                    v, i = read_mp(buf, i); arr.append(v)
                return arr, i
            if 0xa0 <= b <= 0xbf:
                n = b & 0x1f; return buf[i:i+n].decode("utf-8", "replace"), i+n
            if b == 0xc0: return None, i
            if b == 0xc2: return False, i
            if b == 0xc3: return True, i
            if b == 0xcc: return buf[i], i+1
            if b == 0xcd: return struct.unpack_from(">H", buf, i)[0], i+2
            if b == 0xce: return struct.unpack_from(">I", buf, i)[0], i+4
            if b == 0xcf: return struct.unpack_from(">Q", buf, i)[0], i+8
            if b == 0xd9:
                n = buf[i]; i += 1; return buf[i:i+n].decode("utf-8", "replace"), i+n
            if b == 0xda:
                n = struct.unpack_from(">H", buf, i)[0]; i += 2; return buf[i:i+n].decode("utf-8", "replace"), i+n
            if b == 0xdc:
                n = struct.unpack_from(">H", buf, i)[0]; i += 2; arr = []
                for _ in range(n):
                    v, i = read_mp(buf, i); arr.append(v)
                return arr, i
            if b == 0xde:
                n = struct.unpack_from(">H", buf, i)[0]; i += 2; d = {}
                for _ in range(n):
                    k, i = read_mp(buf, i); v, i = read_mp(buf, i); d[k] = v
                return d, i
            if b >= 0xe0: return b - 256, i
            raise ValueError(f"unsupported msgpack tag 0x{b:02x}")
        kernels = {}
        idx = hsaco.find(b"amdhsa.kernels")
        if idx >= 0:
            for start in range(max(0, idx - 64), idx):
                try:
                    obj, _ = read_mp(hsaco, start)
                    if isinstance(obj, dict) and "amdhsa.kernels" in obj:
                        for kd in obj["amdhsa.kernels"]:
                            nm = kd.get(".name", "?")
                            kernels[nm] = {
                                "vgpr_count": kd.get(".vgpr_count"),
                                "vgpr_spill_count": kd.get(".vgpr_spill_count"),
                                "sgpr_count": kd.get(".sgpr_count"),
                                "sgpr_spill_count": kd.get(".sgpr_spill_count"),
                                "group_segment_fixed_size": kd.get(".group_segment_fixed_size"),
                                "private_segment_fixed_size": kd.get(".private_segment_fixed_size"),
                                "wavefront_size": kd.get(".wavefront_size"),
                            }
                        break
                except Exception:
                    continue
        scratch_ops = len(re.findall(r"\b(?:scratch_load|scratch_store)_", asm))
        return {"kernels": kernels, "scratch_inst_count": scratch_ops}


# ---------------------------------------------------------------------------
# HIP Kernels (gfx1200 wave32, ds_bpermute reduction, 0-spill, 0-scratch)
# ---------------------------------------------------------------------------
HIP_SRC = r'''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned long long u64;
typedef int i32;

__attribute__((device, always_inline)) static float decode_fp16(u32 h) {
    u32 s = (h & 0x8000u) << 16u, e = (h >> 10u) & 31u, m = h & 1023u;
    if (e == 31u) return __builtin_bit_cast(float, s | 0x7f800000u | (m << 13u) | (m ? 0x00400000u : 0u));
    if (e == 0u) {
        if (!m) return __builtin_bit_cast(float, s);
        e = 113u;
        while (!(m & 1024u)) { m <<= 1u; --e; }
        m &= 1023u;
    } else e += 112u;
    return __builtin_bit_cast(float, s | (e << 23u) | (m << 13u));
}

__attribute__((device, always_inline)) static float decode_bf16(u32 b) {
    return __builtin_bit_cast(float, b << 16u);
}

__attribute__((device, always_inline)) static float kv_dec(u16 raw, u32 is_fp16) {
    return is_fp16 ? decode_fp16((u32)raw) : decode_bf16((u32)raw);
}

__attribute__((device, always_inline)) static float wave32_sum(float v) {
    // gfx1200 wave32 XOR butterfly using ds_bpermute (no barriers, no LDS array!)
    u32 lane = __builtin_amdgcn_workitem_id_x() & 31u;
    float tmp;
    #pragma unroll
    for (u32 off = 16u; off > 0u; off >>= 1u) {
        i32 src = (i32)((lane ^ off) << 2u);
        tmp = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(src, __builtin_bit_cast(i32, v)));
        v += tmp;
    }
    return v;
}

__attribute__((device, always_inline)) static float fast_exp2(float x) {
    return __builtin_amdgcn_exp2f(x);
}

__attribute__((device, always_inline)) static float fast_exp(float x) {
    return __builtin_amdgcn_exp2f(x * 1.4426950408889634f);
}

// 1. Verbatim legacy ikc_tf_gqa equivalent (WG=64, 1 token/barrier, serial 64-sum)
extern "C" __attribute__((global, amdgpu_flat_work_group_size(64, 64)))
void legacy_tf_gqa(const float *q, const u16 *kv, float *attn,
                   u32 q_dim, u32 head_dim, u32 kv_heads, u32 rows,
                   u64 position, u32 slot, u32 kv_tokens, u32 kv_dim,
                   u64 layer_off, u64 k_total_elems, u32 is_fp16) {
    __attribute__((shared)) float lsum[2][64];
    u32 idx = __builtin_amdgcn_workgroup_id_y();
    u32 lid = __builtin_amdgcn_workitem_id_x();
    u32 n_heads = q_dim / head_dim;
    if (idx >= rows * n_heads) return;
    u32 r = idx / n_heads, head = idx % n_heads;
    u32 kvh = head / (n_heads / kv_heads);
    u32 n_chunks = (head_dim + 63u) >> 6u;
    u64 max_t = position + (u64)r;
    float scale = 1.0f / __builtin_sqrtf((float)head_dim);
    float m = __builtin_bit_cast(float, 0xff800000u), l_sum = 0.0f;
    u32 buf = 0u;
    float qv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float av[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const float *qp = q + (u64)r * q_dim + (u64)head * head_dim;
    #pragma unroll
    for (u32 c = 0; c < 4u; ++c)
        if (c < n_chunks && c * 64u + lid < head_dim) qv[c] = qp[c * 64u + lid];
    for (u64 t = 0ull; t <= max_t; ++t) {
        u64 off = layer_off + ((u64)slot * kv_tokens + t) * kv_dim + (u64)kvh * head_dim;
        float dot = 0.0f;
        #pragma unroll
        for (u32 c = 0; c < 4u; ++c)
            if (c < n_chunks && c * 64u + lid < head_dim)
                dot += qv[c] * kv_dec(kv[off + c * 64u + lid], is_fp16);
        lsum[buf][lid] = dot;
        __builtin_amdgcn_s_barrier();
        float dsum = 0.0f;
        for (u32 i = 0; i < 64u; ++i) dsum += lsum[buf][i];
        float score = dsum * scale;
        float m_new = score > m ? score : m;
        float alpha = (m == __builtin_bit_cast(float, 0xff800000u)) ? 0.0f : fast_exp(m - m_new);
        float beta = fast_exp(score - m_new);
        #pragma unroll
        for (u32 c = 0; c < 4u; ++c)
            if (c < n_chunks && c * 64u + lid < head_dim)
                av[c] = av[c] * alpha + beta * kv_dec(kv[off + k_total_elems + c * 64u + lid], is_fp16);
        l_sum = l_sum * alpha + beta;
        m = m_new;
        buf ^= 1u;
    }
    float inv_l = 1.0f / l_sum;
    #pragma unroll
    for (u32 c = 0; c < 4u; ++c)
        if (c < n_chunks && c * 64u + lid < head_dim)
            attn[(u64)idx * head_dim + c * 64u + lid] = av[c] * inv_l;
}

// 2. Tiled Online-Softmax Flash-GQA (WG=128 = 4 wave32s, 1 wave/row sharing K/V tiles in LDS)
// Template macro for exact HD=64 (D=2) or HD=128 (D=4), BC=32 keys/tile in ushort LDS (16 KiB total!)
// Zero spills, zero private bytes, zero reduction barriers!
#define DEF_FLASH_GQA_HIP(NAME, HD, BC) \
extern "C" __attribute__((global, amdgpu_flat_work_group_size(128, 128))) \
void NAME(const float *q, const u16 *kv, float *attn, \
          u32 q_dim, u32 kv_heads, u32 rows, \
          u64 position, u32 slot, u32 kv_tokens, u32 kv_dim, \
          u64 layer_off, u64 k_total_elems, u32 is_fp16) { \
    __attribute__((shared)) u16 k_lds[BC][HD]; \
    __attribute__((shared)) u16 v_lds[BC][HD]; \
    const u32 tid = __builtin_amdgcn_workitem_id_x(); \
    const u32 wave = tid >> 5u; \
    const u32 lane = tid & 31u; \
    const u32 wg_x = __builtin_amdgcn_workgroup_id_x(); \
    const u32 head = __builtin_amdgcn_workgroup_id_y(); \
    const u32 n_heads = q_dim / (HD); \
    const u32 gqa_group = n_heads / kv_heads; \
    const u32 kvh = head / gqa_group; \
    const u32 r = wg_x * 4u + wave; \
    const int valid_r = (r < rows); \
    const u64 max_t = valid_r ? (position + (u64)r) : 0ull; \
    const u32 r_last = (wg_x * 4u + 3u < rows) ? (wg_x * 4u + 3u) : (rows - 1u); \
    const u64 group_max_t = position + (u64)r_last; \
    const float log2e_scale = (1.4426950408889634f / __builtin_sqrtf((float)(HD))); \
    constexpr u32 D = (HD) / 32u; \
    float qv[D]; \
    float av[D]; \
    _Pragma("unroll") \
    for (u32 c = 0; c < D; ++c) { \
        qv[c] = valid_r ? q[(u64)r * q_dim + (u64)head * (HD) + c * 32u + lane] : 0.0f; \
        av[c] = 0.0f; \
    } \
    float m = -1e30f; \
    float l_sum = 0.0f; \
    const u64 base_kv = layer_off + (u64)slot * kv_tokens * kv_dim + (u64)kvh * (HD); \
    for (u64 t0 = 0ull; t0 <= group_max_t; t0 += (BC)) { \
        u32 tile_len = (u32)((group_max_t - t0 + 1ull < (u64)(BC)) ? (group_max_t - t0 + 1ull) : (u64)(BC)); \
        /* Cooperative coalesced load of BC x HD u16 (2 elems per load for HD=64, 4 for HD=128) */ \
        u32 total_elems = tile_len * (HD); \
        for (u32 idx = tid * 2u; idx < total_elems; idx += 256u) { \
            u32 j = idx / (HD); \
            u32 d = idx - j * (HD); \
            u64 off = base_kv + (t0 + j) * kv_dim + d; \
            *(u32*)(&k_lds[j][d]) = *(const u32*)(&kv[off]); \
            *(u32*)(&v_lds[j][d]) = *(const u32*)(&kv[off + k_total_elems]); \
        } \
        __builtin_amdgcn_s_barrier(); \
        if (valid_r && t0 <= max_t) { \
            u32 my_len = (u32)((max_t - t0 + 1ull < (u64)(BC)) ? (max_t - t0 + 1ull) : (u64)(BC)); \
            float my_score = -1e30f; \
            float m_tile = -1e30f; \
            for (u32 j = 0; j < my_len; ++j) { \
                float dot = 0.0f; \
                _Pragma("unroll") \
                for (u32 c = 0; c < D; ++c) \
                    dot += qv[c] * kv_dec(k_lds[j][c * 32u + lane], is_fp16); \
                float s = wave32_sum(dot) * log2e_scale; \
                if (lane == j) my_score = s; \
                if (s > m_tile) m_tile = s; \
            } \
            float m_new = m_tile > m ? m_tile : m; \
            float alpha = (l_sum == 0.0f) ? 0.0f : fast_exp2(m - m_new); \
            _Pragma("unroll") \
            for (u32 c = 0; c < D; ++c) av[c] *= alpha; \
            float my_p = (lane < my_len) ? fast_exp2(my_score - m_new) : 0.0f; \
            l_sum = l_sum * alpha + wave32_sum(my_p); \
            i32 my_p_bits = __builtin_bit_cast(i32, my_p); \
            for (u32 j = 0; j < my_len; ++j) { \
                float p = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((i32)(j << 2u), my_p_bits)); \
                _Pragma("unroll") \
                for (u32 c = 0; c < D; ++c) \
                    av[c] += p * kv_dec(v_lds[j][c * 32u + lane], is_fp16); \
            } \
            m = m_new; \
        } \
        __builtin_amdgcn_s_barrier(); \
    } \
    if (valid_r) { \
        float inv_l = 1.0f / l_sum; \
        u64 out_base = ((u64)r * n_heads + head) * (HD); \
        _Pragma("unroll") \
        for (u32 c = 0; c < D; ++c) \
            attn[out_base + c * 32u + lane] = av[c] * inv_l; \
    } \
}

DEF_FLASH_GQA_HIP(flash_gqa_hd64_bc32, 64, 32)
DEF_FLASH_GQA_HIP(flash_gqa_hd128_bc16, 128, 16)
DEF_FLASH_GQA_HIP(flash_gqa_hd128_bc32, 128, 32)

// 3. Split-K Flash-GQA for Decode (rows=1, 1 wave32 per (head, split), direct vectorized global loads, 0 LDS!)
#define DEF_SPLITK_HIP(NAME, HD, BC) \
extern "C" __attribute__((global, amdgpu_flat_work_group_size(32, 32))) \
void NAME(const float *q, const u16 *kv, float *partials, \
          u32 q_dim, u32 kv_heads, u32 splits, \
          u64 position, u32 slot, u32 kv_tokens, u32 kv_dim, \
          u64 layer_off, u64 k_total_elems, u32 is_fp16) { \
    const u32 lane = __builtin_amdgcn_workitem_id_x(); \
    const u32 sp = __builtin_amdgcn_workgroup_id_x(); \
    const u32 head = __builtin_amdgcn_workgroup_id_y(); \
    const u32 n_heads = q_dim / (HD); \
    const u32 kvh = head / (n_heads / kv_heads); \
    const u64 n_tok = position + 1ull; \
    const u64 chunk = (n_tok + splits - 1ull) / splits; \
    const u64 t_beg = (u64)sp * chunk; \
    const u64 t_end = (t_beg + chunk < n_tok) ? (t_beg + chunk) : n_tok; \
    const u64 pbase = ((u64)head * splits + sp) * ((HD) + 2u); \
    if (t_beg >= t_end) { \
        if (lane == 0u) { partials[pbase] = -1e30f; partials[pbase + 1u] = 0.0f; } \
        return; \
    } \
    constexpr u32 D = (HD) / 32u; \
    const float log2e_scale = (1.4426950408889634f / __builtin_sqrtf((float)(HD))); \
    float qv[D], av[D]; \
    _Pragma("unroll") \
    for (u32 c = 0; c < D; ++c) { \
        qv[c] = q[(u64)head * (HD) + c * 32u + lane]; \
        av[c] = 0.0f; \
    } \
    float m = -1e30f, l_sum = 0.0f; \
    const u64 base_kv = layer_off + (u64)slot * kv_tokens * kv_dim + (u64)kvh * (HD); \
    for (u64 t0 = t_beg; t0 < t_end; t0 += (BC)) { \
        u32 tile_len = (u32)((t_end - t0 < (u64)(BC)) ? (t_end - t0) : (u64)(BC)); \
        float my_score = -1e30f; \
        float m_tile = -1e30f; \
        for (u32 j = 0; j < tile_len; ++j) { \
            u64 off = base_kv + (t0 + j) * kv_dim; \
            float dot = 0.0f; \
            _Pragma("unroll") \
            for (u32 c = 0; c < D; ++c) \
                dot += qv[c] * kv_dec(kv[off + c * 32u + lane], is_fp16); \
            float s = wave32_sum(dot) * log2e_scale; \
            if (lane == j) my_score = s; \
            if (s > m_tile) m_tile = s; \
        } \
        float m_new = m_tile > m ? m_tile : m; \
        float alpha = (l_sum == 0.0f) ? 0.0f : fast_exp2(m - m_new); \
        _Pragma("unroll") \
        for (u32 c = 0; c < D; ++c) av[c] *= alpha; \
        float my_p = (lane < tile_len) ? fast_exp2(my_score - m_new) : 0.0f; \
        l_sum = l_sum * alpha + wave32_sum(my_p); \
        i32 my_p_bits = __builtin_bit_cast(i32, my_p); \
        for (u32 j = 0; j < tile_len; ++j) { \
            u64 off = base_kv + (t0 + j) * kv_dim + k_total_elems; \
            float p = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((i32)(j << 2u), my_p_bits)); \
            _Pragma("unroll") \
            for (u32 c = 0; c < D; ++c) \
                av[c] += p * kv_dec(kv[off + c * 32u + lane], is_fp16); \
        } \
        m = m_new; \
    } \
    if (lane == 0u) { partials[pbase] = m; partials[pbase + 1u] = l_sum; } \
    _Pragma("unroll") \
    for (u32 c = 0; c < D; ++c) \
        partials[pbase + 2u + c * 32u + lane] = av[c]; \
}

DEF_SPLITK_HIP(flash_gqa_splitk_hd64, 64, 32)
DEF_SPLITK_HIP(flash_gqa_splitk_hd128, 128, 32)

// GQA-group-shared Split-K Decode: 1 wave32 handles 1 head, WG=128 (4 heads share K/V in LDS!)
extern "C" __attribute__((global, amdgpu_flat_work_group_size(128, 128)))
void flash_gqa_splitk_g4_hd128(const float *q, const u16 *kv, float *partials,
                               u32 q_dim, u32 kv_heads, u32 splits,
                               u64 position, u32 slot, u32 kv_tokens, u32 kv_dim,
                               u64 layer_off, u64 k_total_elems, u32 is_fp16) {
    __attribute__((shared)) u16 k_lds[16][128];
    __attribute__((shared)) u16 v_lds[16][128];
    const u32 tid = __builtin_amdgcn_workitem_id_x();
    const u32 wave = tid >> 5u;
    const u32 lane = tid & 31u;
    const u32 sp = __builtin_amdgcn_workgroup_id_x();
    const u32 hgrp = __builtin_amdgcn_workgroup_id_y();
    const u32 n_heads = q_dim / 128u;
    const u32 head = hgrp * 4u + wave;
    const u32 kvh = head / (n_heads / kv_heads);
    const u64 n_tok = position + 1ull;
    const u64 chunk = (n_tok + splits - 1ull) / splits;
    const u64 t_beg = (u64)sp * chunk;
    const u64 t_end = (t_beg + chunk < n_tok) ? (t_beg + chunk) : n_tok;
    const u64 pbase = ((u64)head * splits + sp) * 130u;
    if (t_beg >= t_end) {
        if (lane == 0u) { partials[pbase] = -1e30f; partials[pbase + 1u] = 0.0f; }
        return;
    }
    const float log2e_scale = (1.4426950408889634f / __builtin_sqrtf(128.0f));
    float qv[4], av[4];
    #pragma unroll
    for (u32 c = 0; c < 4u; ++c) {
        qv[c] = q[(u64)head * 128u + c * 32u + lane];
        av[c] = 0.0f;
    }
    float m = -1e30f, l_sum = 0.0f;
    const u64 base_kv = layer_off + (u64)slot * kv_tokens * kv_dim + (u64)kvh * 128u;
    for (u64 t0 = t_beg; t0 < t_end; t0 += 16ull) {
        u32 tile_len = (u32)((t_end - t0 < 16ull) ? (t_end - t0) : 16ull);
        u32 total_elems = tile_len * 128u;
        for (u32 idx = tid * 2u; idx < total_elems; idx += 256u) {
            u32 j = idx >> 7u;
            u32 d = idx & 127u;
            u64 off = base_kv + (t0 + j) * kv_dim + d;
            *(u32*)(&k_lds[j][d]) = *(const u32*)(&kv[off]);
            *(u32*)(&v_lds[j][d]) = *(const u32*)(&kv[off + k_total_elems]);
        }
        __builtin_amdgcn_s_barrier();
        float my_score = -1e30f;
        float m_tile = -1e30f;
        for (u32 j = 0; j < tile_len; ++j) {
            float dot = 0.0f;
            #pragma unroll
            for (u32 c = 0; c < 4u; ++c)
                dot += qv[c] * kv_dec(k_lds[j][c * 32u + lane], is_fp16);
            float s = wave32_sum(dot) * log2e_scale;
            if (lane == j) my_score = s;
            if (s > m_tile) m_tile = s;
        }
        float m_new = m_tile > m ? m_tile : m;
        float alpha = (l_sum == 0.0f) ? 0.0f : fast_exp2(m - m_new);
        #pragma unroll
        for (u32 c = 0; c < 4u; ++c) av[c] *= alpha;
        float my_p = (lane < tile_len) ? fast_exp2(my_score - m_new) : 0.0f;
        l_sum = l_sum * alpha + wave32_sum(my_p);
        i32 my_p_bits = __builtin_bit_cast(i32, my_p);
        for (u32 j = 0; j < tile_len; ++j) {
            float p = __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute((i32)(j << 2u), my_p_bits));
            #pragma unroll
            for (u32 c = 0; c < 4u; ++c)
                av[c] += p * kv_dec(v_lds[j][c * 32u + lane], is_fp16);
        }
        m = m_new;
        __builtin_amdgcn_s_barrier();
    }
    if (lane == 0u) { partials[pbase] = m; partials[pbase + 1u] = l_sum; }
    #pragma unroll
    for (u32 c = 0; c < 4u; ++c)
        partials[pbase + 2u + c * 32u + lane] = av[c];
}

extern "C" __attribute__((global, amdgpu_flat_work_group_size(128, 128)))
void flash_gqa_splitk_reduce(const float *partials, float *attn, u32 head_dim, u32 n_heads, u32 splits) {
    u32 head = __builtin_amdgcn_workgroup_id_x();
    u32 d = __builtin_amdgcn_workitem_id_x();
    if (head >= n_heads || d >= head_dim) return;
    u32 stride = head_dim + 2u;
    const float *base = partials + (u64)head * splits * stride;
    float m = -1e30f;
    for (u32 s = 0; s < splits; ++s) {
        float ms = base[s * stride];
        float ls = base[s * stride + 1u];
        if (ls > 0.0f && ms > m) m = ms;
    }
    float l_sum = 0.0f, acc = 0.0f;
    for (u32 s = 0; s < splits; ++s) {
        float ls = base[s * stride + 1u];
        if (ls <= 0.0f) continue;
        float w = fast_exp2(base[s * stride] - m);
        l_sum += ls * w;
        acc += base[s * stride + 2u + d] * w;
    }
    attn[(u64)head * head_dim + d] = acc / l_sum;
}
'''


# ---------------------------------------------------------------------------
# OpenCL Kernel Source (portable legacy + Flash-GQA SG16 Intel / batched-LDS AMD)
# ---------------------------------------------------------------------------
OCL_SRC = r'''
#pragma OPENCL FP_CONTRACT OFF
#ifdef IKC_HAVE_INTEL_SUBGROUPS
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_required_subgroup_size : enable
#define IKC_SG16 __attribute__((intel_reqd_sub_group_size(16)))
#else
#define IKC_SG16
#endif
#ifdef IKC_HAVE_KHR_SUBGROUPS
#pragma OPENCL EXTENSION cl_khr_subgroups : enable
#endif

static inline float decode_scale(uint h) {
    uint s = (h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 31u) return as_float(s | 0x7f800000u | (m << 13) | (m ? 0x00400000u : 0u));
    if (e == 0u) {
        if (!m) return as_float(s);
        e = 113u;
        while (!(m & 1024u)) { m <<= 1; --e; }
        m &= 1023u;
    } else e += 112u;
    return as_float(s | (e << 23) | (m << 13));
}
static inline float decode_bf16(uint b) { return as_float(b << 16); }
static inline float kv_dec(ushort raw, uint is_fp16) {
    return is_fp16 ? decode_scale((uint)raw) : decode_bf16((uint)raw);
}

#define IKC_GQA_QLOAD(C) q##C = ((uint)(C) < n_chunks && (size_t)(C) * 64u + (size_t)lid < (size_t)head_dim) ? qp[(size_t)(C) * 64u + lid] : 0.0f
#define IKC_GQA_KACC(C) if ((uint)(C) < n_chunks && (size_t)(C) * 64u + (size_t)lid < (size_t)head_dim) { \
    ushort kb_ = kv[off + (size_t)(C) * 64u + (size_t)lid]; \
    float kf_ = is_fp16 ? decode_scale(kb_) : decode_bf16((uint)kb_); \
    dot += q##C * kf_; }
#define IKC_GQA_VACC(C) if ((uint)(C) < n_chunks && (size_t)(C) * 64u + (size_t)lid < (size_t)head_dim) { \
    ushort vb_ = kv[off + ktot + (size_t)(C) * 64u + (size_t)lid]; \
    float vf_ = is_fp16 ? decode_scale(vb_) : decode_bf16((uint)vb_); \
    a##C = a##C * alpha + beta * vf_; }
#define IKC_GQA_STORE(C) if ((uint)(C) < n_chunks && (size_t)(C) * 64u + (size_t)lid < (size_t)head_dim) \
    attn[(size_t)idx * head_dim + (size_t)(C) * 64u + lid] = a##C / l_sum

IKC_SG16 __kernel void legacy_tf_gqa(__global const float *q, __global const ushort *kv,
                                     __global float *attn, uint h, uint head_dim, uint kv_heads,
                                     uint rows, ulong position, uint slot, uint kv_tokens,
                                     uint kv_dim, ulong layer_off, ulong k_total_elems, uint is_fp16) {
#ifdef IKC_HAVE_INTEL_SUBGROUPS
    __local float s_sg[2][4];
#else
    __local float lsum[2][64];
#endif
    uint idx = get_global_id(1), lid = get_local_id(0), n_heads = h / head_dim, r, head, kvh;
    uint gqa_group, n_chunks = (head_dim + 63u) >> 6u, buf = 0u;
    ulong max_t, t, ktot = k_total_elems;
    float q0=0,q1=0,q2=0,q3=0,q4=0,q5=0,q6=0,q7=0;
    float a0=0,a1=0,a2=0,a3=0,a4=0,a5=0,a6=0,a7=0;
    float m, l_sum, scale, neg_inf;
    if (idx >= rows * n_heads) return;
    r = idx / n_heads; head = idx % n_heads;
    gqa_group = n_heads / kv_heads;
    kvh = head / gqa_group;
    max_t = position + (ulong)r;
    scale = 1.0f / sqrt((float)head_dim);
    neg_inf = as_float(0xff800000u);
    m = neg_inf; l_sum = 0.0f;
    {
        const __global float *qp = q + (size_t)r * (size_t)h + (size_t)head * (size_t)head_dim;
        IKC_GQA_QLOAD(0); IKC_GQA_QLOAD(1); IKC_GQA_QLOAD(2); IKC_GQA_QLOAD(3);
        IKC_GQA_QLOAD(4); IKC_GQA_QLOAD(5); IKC_GQA_QLOAD(6); IKC_GQA_QLOAD(7);
    }
    for (t = 0ul; t <= max_t; ++t) {
        size_t off = (size_t)(layer_off + ((ulong)slot * (ulong)kv_tokens + t) * (ulong)kv_dim + (ulong)kvh * (ulong)head_dim);
        float dot = 0.0f, score, m_new, alpha, beta;
        IKC_GQA_KACC(0); IKC_GQA_KACC(1); IKC_GQA_KACC(2); IKC_GQA_KACC(3);
        IKC_GQA_KACC(4); IKC_GQA_KACC(5); IKC_GQA_KACC(6); IKC_GQA_KACC(7);
#ifdef IKC_HAVE_INTEL_SUBGROUPS
        { float part = sub_group_reduce_add(dot);
          if ((lid & 15u) == 0u) s_sg[buf][lid >> 4u] = part; }
        barrier(CLK_LOCAL_MEM_FENCE);
        dot = (s_sg[buf][0] + s_sg[buf][1]) + (s_sg[buf][2] + s_sg[buf][3]);
#else
        lsum[buf][lid] = dot;
        barrier(CLK_LOCAL_MEM_FENCE);
        { float dsum = 0.0f;
          for (uint i = 0u; i < 64u; ++i) dsum += lsum[buf][i];
          dot = dsum; }
#endif
        score = dot * scale;
        m_new = score > m ? score : m;
        alpha = isinf(m) ? 0.0f : exp(m - m_new);
        beta = exp(score - m_new);
        IKC_GQA_VACC(0); IKC_GQA_VACC(1); IKC_GQA_VACC(2); IKC_GQA_VACC(3);
        IKC_GQA_VACC(4); IKC_GQA_VACC(5); IKC_GQA_VACC(6); IKC_GQA_VACC(7);
        l_sum = l_sum * alpha + beta;
        m = m_new;
        buf ^= 1u;
    }
    IKC_GQA_STORE(0); IKC_GQA_STORE(1); IKC_GQA_STORE(2); IKC_GQA_STORE(3);
    IKC_GQA_STORE(4); IKC_GQA_STORE(5); IKC_GQA_STORE(6); IKC_GQA_STORE(7);
}

// ---------- Flash-GQA Tiled Online Softmax (Intel SG16: 4 queries/WG=64, 0 red barriers!) ----------
#ifdef IKC_HAVE_INTEL_SUBGROUPS
#define DEF_FLASH_SG16(NAME, HD, BC) \
IKC_SG16 __kernel void NAME(__global const float *q, __global const ushort *kv, \
                            __global float *attn, uint q_dim, uint kv_heads, uint rows, \
                            ulong position, uint slot, uint kv_tokens, uint kv_dim, \
                            ulong layer_off, ulong k_total_elems, uint is_fp16) { \
    __local ushort k_lds[BC][HD]; \
    __local ushort v_lds[BC][HD]; \
    const uint lid = get_local_id(0); \
    const uint sg = lid >> 4u; \
    const uint lane = lid & 15u; \
    const uint wg_x = get_group_id(0); \
    const uint head = get_group_id(1); \
    const uint n_heads = q_dim / (HD); \
    const uint kvh = head / (n_heads / kv_heads); \
    const uint r = wg_x * 4u + sg; \
    const int valid_r = (r < rows); \
    const ulong max_t = valid_r ? (position + (ulong)r) : 0ul; \
    const uint r_last = (wg_x * 4u + 3u < rows) ? (wg_x * 4u + 3u) : (rows - 1u); \
    const ulong group_max_t = position + (ulong)r_last; \
    const float log2e_scale = 1.4426950408889634f / sqrt((float)(HD)); \
    float qv[(HD)/16]; float av[(HD)/16]; \
    for (uint c = 0u; c < (HD)/16u; ++c) { \
        qv[c] = valid_r ? q[(size_t)r * q_dim + (size_t)head * (HD) + c * 16u + lane] : 0.0f; \
        av[c] = 0.0f; \
    } \
    float m = -1e30f, l_sum = 0.0f; \
    const ulong base_kv = layer_off + (ulong)slot * kv_tokens * kv_dim + (ulong)kvh * (HD); \
    for (ulong t0 = 0ul; t0 <= group_max_t; t0 += (BC)) { \
        uint tile_len = (uint)((group_max_t - t0 + 1ul < (ulong)(BC)) ? (group_max_t - t0 + 1ul) : (ulong)(BC)); \
        uint total_elems = tile_len * (HD); \
        for (uint idx = lid; idx < total_elems; idx += 64u) { \
            uint j = idx / (HD); \
            uint d = idx - j * (HD); \
            size_t off = (size_t)(base_kv + (t0 + j) * kv_dim + d); \
            k_lds[j][d] = kv[off]; \
            v_lds[j][d] = kv[off + (size_t)k_total_elems]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (valid_r && t0 <= max_t) { \
            uint my_len = (uint)((max_t - t0 + 1ul < (ulong)(BC)) ? (max_t - t0 + 1ul) : (ulong)(BC)); \
            float scores[BC]; float m_tile = -1e30f; \
            for (uint j = 0u; j < my_len; ++j) { \
                float dot = 0.0f; \
                for (uint c = 0u; c < (HD)/16u; ++c) \
                    dot += qv[c] * kv_dec(k_lds[j][c * 16u + lane], is_fp16); \
                float s = sub_group_reduce_add(dot) * log2e_scale; \
                scores[j] = s; \
                if (s > m_tile) m_tile = s; \
            } \
            float m_new = m_tile > m ? m_tile : m; \
            float alpha = (l_sum == 0.0f) ? 0.0f : exp2(m - m_new); \
            for (uint c = 0u; c < (HD)/16u; ++c) av[c] *= alpha; \
            l_sum *= alpha; \
            for (uint j = 0u; j < my_len; ++j) { \
                float p = exp2(scores[j] - m_new); \
                l_sum += p; \
                for (uint c = 0u; c < (HD)/16u; ++c) \
                    av[c] += p * kv_dec(v_lds[j][c * 16u + lane], is_fp16); \
            } \
            m = m_new; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (valid_r) { \
        float inv_l = 1.0f / l_sum; \
        size_t ob = ((size_t)r * n_heads + head) * (HD); \
        for (uint c = 0u; c < (HD)/16u; ++c) attn[ob + c * 16u + lane] = av[c] * inv_l; \
    } \
}
DEF_FLASH_SG16(flash_gqa_hd64_bc32, 64, 32)
DEF_FLASH_SG16(flash_gqa_hd128_bc16, 128, 16)
DEF_FLASH_SG16(flash_gqa_hd128_bc32, 128, 32)

#define DEF_SPLITK_SG16(NAME, HD, BC) \
IKC_SG16 __kernel void NAME(__global const float *q, __global const ushort *kv, \
                            __global float *partials, uint q_dim, uint kv_heads, uint splits, \
                            ulong position, uint slot, uint kv_tokens, uint kv_dim, \
                            ulong layer_off, ulong k_total_elems, uint is_fp16) { \
    const uint lid = get_local_id(0); \
    const uint lane = lid & 15u; \
    const uint sp = get_group_id(0); \
    const uint head = get_group_id(1); \
    const uint n_heads = q_dim / (HD); \
    const uint kvh = head / (n_heads / kv_heads); \
    const ulong n_tok = position + 1ul; \
    const ulong chunk = (n_tok + splits - 1ul) / splits; \
    const ulong t_beg = (ulong)sp * chunk; \
    const ulong t_end = (t_beg + chunk < n_tok) ? (t_beg + chunk) : n_tok; \
    const size_t pbase = ((size_t)head * splits + sp) * ((HD) + 2u); \
    if (t_beg >= t_end) { \
        if (lane == 0u) { partials[pbase] = -1e30f; partials[pbase + 1u] = 0.0f; } \
        return; \
    } \
    const float log2e_scale = 1.4426950408889634f / sqrt((float)(HD)); \
    float qv[(HD)/16]; float av[(HD)/16]; \
    for (uint c = 0u; c < (HD)/16u; ++c) { \
        qv[c] = q[(size_t)head * (HD) + c * 16u + lane]; \
        av[c] = 0.0f; \
    } \
    float m = -1e30f, l_sum = 0.0f; \
    const ulong base_kv = layer_off + (ulong)slot * kv_tokens * kv_dim + (ulong)kvh * (HD); \
    for (ulong t0 = t_beg; t0 < t_end; t0 += (BC)) { \
        uint tile_len = (uint)((t_end - t0 < (ulong)(BC)) ? (t_end - t0) : (ulong)(BC)); \
        float scores[BC]; float m_tile = -1e30f; \
        for (uint j = 0u; j < tile_len; ++j) { \
            size_t off = (size_t)(base_kv + (t0 + j) * kv_dim); \
            float dot = 0.0f; \
            for (uint c = 0u; c < (HD)/16u; ++c) \
                dot += qv[c] * kv_dec(kv[off + c * 16u + lane], is_fp16); \
            float s = sub_group_reduce_add(dot) * log2e_scale; \
            scores[j] = s; \
            if (s > m_tile) m_tile = s; \
        } \
        float m_new = m_tile > m ? m_tile : m; \
        float alpha = (l_sum == 0.0f) ? 0.0f : exp2(m - m_new); \
        for (uint c = 0u; c < (HD)/16u; ++c) av[c] *= alpha; \
        l_sum *= alpha; \
        for (uint j = 0u; j < tile_len; ++j) { \
            size_t off = (size_t)(base_kv + (t0 + j) * kv_dim + k_total_elems); \
            float p = exp2(scores[j] - m_new); \
            l_sum += p; \
            for (uint c = 0u; c < (HD)/16u; ++c) \
                av[c] += p * kv_dec(kv[off + c * 16u + lane], is_fp16); \
        } \
        m = m_new; \
    } \
    if (lane == 0u) { partials[pbase] = m; partials[pbase + 1u] = l_sum; } \
    for (uint c = 0u; c < (HD)/16u; ++c) partials[pbase + 2u + c * 16u + lane] = av[c]; \
}
DEF_SPLITK_SG16(flash_gqa_splitk_hd64, 64, 16)
DEF_SPLITK_SG16(flash_gqa_splitk_hd128, 128, 16)

#elif defined(IKC_HAVE_KHR_SUBGROUPS)
// ---------- OpenCL 2.0 cl_khr_subgroups (AMD PAL gfx1200 wave32, 0 red barriers!) ----------
#define DEF_FLASH_KHRSG(NAME, HD, BC) \
__kernel void NAME(__global const float *q, __global const ushort *kv, \
                   __global float *attn, uint q_dim, uint kv_heads, uint rows, \
                   ulong position, uint slot, uint kv_tokens, uint kv_dim, \
                   ulong layer_off, ulong k_total_elems, uint is_fp16) { \
    __local ushort k_lds[BC][HD]; \
    __local ushort v_lds[BC][HD]; \
    const uint tid = get_local_id(0); \
    const uint wave = get_sub_group_id(); \
    const uint lane = get_sub_group_local_id(); \
    const uint wg_x = get_group_id(0); \
    const uint head = get_group_id(1); \
    const uint n_heads = q_dim / (HD); \
    const uint kvh = head / (n_heads / kv_heads); \
    const uint r = wg_x * 4u + wave; \
    const int valid_r = (r < rows); \
    const ulong max_t = valid_r ? (position + (ulong)r) : 0ul; \
    const uint r_last = (wg_x * 4u + 3u < rows) ? (wg_x * 4u + 3u) : (rows - 1u); \
    const ulong group_max_t = position + (ulong)r_last; \
    const float log2e_scale = 1.4426950408889634f / sqrt((float)(HD)); \
    float qv[(HD)/32]; float av[(HD)/32]; \
    for (uint c = 0u; c < (HD)/32u; ++c) { \
        qv[c] = valid_r ? q[(size_t)r * q_dim + (size_t)head * (HD) + c * 32u + lane] : 0.0f; \
        av[c] = 0.0f; \
    } \
    float m = -1e30f, l_sum = 0.0f; \
    const ulong base_kv = layer_off + (ulong)slot * kv_tokens * kv_dim + (ulong)kvh * (HD); \
    for (ulong t0 = 0ul; t0 <= group_max_t; t0 += (BC)) { \
        uint tile_len = (uint)((group_max_t - t0 + 1ul < (ulong)(BC)) ? (group_max_t - t0 + 1ul) : (ulong)(BC)); \
        uint total_elems = tile_len * (HD); \
        for (uint idx = tid; idx < total_elems; idx += 128u) { \
            uint j = idx / (HD); \
            uint d = idx - j * (HD); \
            size_t off = (size_t)(base_kv + (t0 + j) * kv_dim + d); \
            k_lds[j][d] = kv[off]; \
            v_lds[j][d] = kv[off + (size_t)k_total_elems]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (valid_r && t0 <= max_t) { \
            uint my_len = (uint)((max_t - t0 + 1ul < (ulong)(BC)) ? (max_t - t0 + 1ul) : (ulong)(BC)); \
            float my_score = -1e30f, m_tile = -1e30f; \
            for (uint j = 0u; j < my_len; ++j) { \
                float dot = 0.0f; \
                for (uint c = 0u; c < (HD)/32u; ++c) \
                    dot += qv[c] * kv_dec(k_lds[j][c * 32u + lane], is_fp16); \
                float s = sub_group_reduce_add(dot) * log2e_scale; \
                if (lane == j) my_score = s; \
                if (s > m_tile) m_tile = s; \
            } \
            float m_new = m_tile > m ? m_tile : m; \
            float alpha = (l_sum == 0.0f) ? 0.0f : exp2(m - m_new); \
            for (uint c = 0u; c < (HD)/32u; ++c) av[c] *= alpha; \
            float my_p = (lane < my_len) ? exp2(my_score - m_new) : 0.0f; \
            l_sum = l_sum * alpha + sub_group_reduce_add(my_p); \
            for (uint j = 0u; j < my_len; ++j) { \
                float p = sub_group_broadcast(my_p, j); \
                for (uint c = 0u; c < (HD)/32u; ++c) \
                    av[c] += p * kv_dec(v_lds[j][c * 32u + lane], is_fp16); \
            } \
            m = m_new; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (valid_r) { \
        float inv_l = 1.0f / l_sum; \
        size_t ob = ((size_t)r * n_heads + head) * (HD); \
        for (uint c = 0u; c < (HD)/32u; ++c) attn[ob + c * 32u + lane] = av[c] * inv_l; \
    } \
}
DEF_FLASH_KHRSG(flash_gqa_hd64_bc32, 64, 32)
DEF_FLASH_KHRSG(flash_gqa_hd128_bc16, 128, 16)
DEF_FLASH_KHRSG(flash_gqa_hd128_bc32, 128, 32)

#define DEF_SPLITK_KHRSG(NAME, HD, BC) \
__kernel void NAME(__global const float *q, __global const ushort *kv, \
                   __global float *partials, uint q_dim, uint kv_heads, uint splits, \
                   ulong position, uint slot, uint kv_tokens, uint kv_dim, \
                   ulong layer_off, ulong k_total_elems, uint is_fp16) { \
    const uint lane = get_sub_group_local_id(); \
    const uint sp = get_group_id(0); \
    const uint head = get_group_id(1); \
    const uint n_heads = q_dim / (HD); \
    const uint kvh = head / (n_heads / kv_heads); \
    const ulong n_tok = position + 1ul; \
    const ulong chunk = (n_tok + splits - 1ul) / splits; \
    const ulong t_beg = (ulong)sp * chunk; \
    const ulong t_end = (t_beg + chunk < n_tok) ? (t_beg + chunk) : n_tok; \
    const size_t pbase = ((size_t)head * splits + sp) * ((HD) + 2u); \
    if (t_beg >= t_end) { \
        if (lane == 0u) { partials[pbase] = -1e30f; partials[pbase + 1u] = 0.0f; } \
        return; \
    } \
    const float log2e_scale = 1.4426950408889634f / sqrt((float)(HD)); \
    float qv[(HD)/32]; float av[(HD)/32]; \
    for (uint c = 0u; c < (HD)/32u; ++c) { \
        qv[c] = q[(size_t)head * (HD) + c * 32u + lane]; \
        av[c] = 0.0f; \
    } \
    float m = -1e30f, l_sum = 0.0f; \
    const ulong base_kv = layer_off + (ulong)slot * kv_tokens * kv_dim + (ulong)kvh * (HD); \
    for (ulong t0 = t_beg; t0 < t_end; t0 += (BC)) { \
        uint tile_len = (uint)((t_end - t0 < (ulong)(BC)) ? (t_end - t0) : (ulong)(BC)); \
        float my_score = -1e30f, m_tile = -1e30f; \
        for (uint j = 0u; j < tile_len; ++j) { \
            size_t off = (size_t)(base_kv + (t0 + j) * kv_dim); \
            float dot = 0.0f; \
            for (uint c = 0u; c < (HD)/32u; ++c) \
                dot += qv[c] * kv_dec(kv[off + c * 32u + lane], is_fp16); \
            float s = sub_group_reduce_add(dot) * log2e_scale; \
            if (lane == j) my_score = s; \
            if (s > m_tile) m_tile = s; \
        } \
        float m_new = m_tile > m ? m_tile : m; \
        float alpha = (l_sum == 0.0f) ? 0.0f : exp2(m - m_new); \
        for (uint c = 0u; c < (HD)/32u; ++c) av[c] *= alpha; \
        float my_p = (lane < tile_len) ? exp2(my_score - m_new) : 0.0f; \
        l_sum = l_sum * alpha + sub_group_reduce_add(my_p); \
        for (uint j = 0u; j < tile_len; ++j) { \
            size_t off = (size_t)(base_kv + (t0 + j) * kv_dim + k_total_elems); \
            float p = sub_group_broadcast(my_p, j); \
            for (uint c = 0u; c < (HD)/32u; ++c) \
                av[c] += p * kv_dec(kv[off + c * 32u + lane], is_fp16); \
        } \
        m = m_new; \
    } \
    if (lane == 0u) { partials[pbase] = m; partials[pbase + 1u] = l_sum; } \
    for (uint c = 0u; c < (HD)/32u; ++c) partials[pbase + 2u + c * 32u + lane] = av[c]; \
}
DEF_SPLITK_KHRSG(flash_gqa_splitk_hd64, 64, 32)
DEF_SPLITK_KHRSG(flash_gqa_splitk_hd128, 128, 32)

#else
// ---------- OpenCL 1.2 Portable Multi-Dot Flash-GQA (AMD PAL, batched LDS reduce = 16x fewer barriers!) ----------
#define DEF_FLASH_OCL12(NAME, HD, BC) \
__kernel void NAME(__global const float *q, __global const ushort *kv, \
                   __global float *attn, uint q_dim, uint kv_heads, uint rows, \
                   ulong position, uint slot, uint kv_tokens, uint kv_dim, \
                   ulong layer_off, ulong k_total_elems, uint is_fp16) { \
    __local ushort k_lds[BC][HD]; \
    __local ushort v_lds[BC][HD]; \
    __local float red[4][BC][32]; \
    __local float sc_lds[4][BC]; \
    const uint tid = get_local_id(0); \
    const uint wave = tid >> 5u; \
    const uint lane = tid & 31u; \
    const uint wg_x = get_group_id(0); \
    const uint head = get_group_id(1); \
    const uint n_heads = q_dim / (HD); \
    const uint kvh = head / (n_heads / kv_heads); \
    const uint r = wg_x * 4u + wave; \
    const int valid_r = (r < rows); \
    const ulong max_t = valid_r ? (position + (ulong)r) : 0ul; \
    const uint r_last = (wg_x * 4u + 3u < rows) ? (wg_x * 4u + 3u) : (rows - 1u); \
    const ulong group_max_t = position + (ulong)r_last; \
    const float log2e_scale = 1.4426950408889634f / sqrt((float)(HD)); \
    float qv[(HD)/32]; float av[(HD)/32]; \
    for (uint c = 0u; c < (HD)/32u; ++c) { \
        qv[c] = valid_r ? q[(size_t)r * q_dim + (size_t)head * (HD) + c * 32u + lane] : 0.0f; \
        av[c] = 0.0f; \
    } \
    float m = -1e30f, l_sum = 0.0f; \
    const ulong base_kv = layer_off + (ulong)slot * kv_tokens * kv_dim + (ulong)kvh * (HD); \
    for (ulong t0 = 0ul; t0 <= group_max_t; t0 += (BC)) { \
        uint tile_len = (uint)((group_max_t - t0 + 1ul < (ulong)(BC)) ? (group_max_t - t0 + 1ul) : (ulong)(BC)); \
        uint total_elems = tile_len * (HD); \
        for (uint idx = tid; idx < total_elems; idx += 128u) { \
            uint j = idx / (HD); \
            uint d = idx - j * (HD); \
            size_t off = (size_t)(base_kv + (t0 + j) * kv_dim + d); \
            k_lds[j][d] = kv[off]; \
            v_lds[j][d] = kv[off + (size_t)k_total_elems]; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (valid_r && t0 <= max_t) { \
            uint my_len = (uint)((max_t - t0 + 1ul < (ulong)(BC)) ? (max_t - t0 + 1ul) : (ulong)(BC)); \
            for (uint j = 0u; j < my_len; ++j) { \
                float dot = 0.0f; \
                for (uint c = 0u; c < (HD)/32u; ++c) \
                    dot += qv[c] * kv_dec(k_lds[j][c * 32u + lane], is_fp16); \
                red[wave][j][lane] = dot; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (valid_r && t0 <= max_t) { \
            uint my_len = (uint)((max_t - t0 + 1ul < (ulong)(BC)) ? (max_t - t0 + 1ul) : (ulong)(BC)); \
            if (lane < my_len) { \
                float s = 0.0f; \
                for (uint k = 0u; k < 32u; ++k) s += red[wave][lane][k]; \
                sc_lds[wave][lane] = s * log2e_scale; \
            } \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (valid_r && t0 <= max_t) { \
            uint my_len = (uint)((max_t - t0 + 1ul < (ulong)(BC)) ? (max_t - t0 + 1ul) : (ulong)(BC)); \
            float m_tile = -1e30f; \
            for (uint j = 0u; j < my_len; ++j) { \
                float s = sc_lds[wave][j]; \
                if (s > m_tile) m_tile = s; \
            } \
            float m_new = m_tile > m ? m_tile : m; \
            float alpha = (l_sum == 0.0f) ? 0.0f : exp2(m - m_new); \
            for (uint c = 0u; c < (HD)/32u; ++c) av[c] *= alpha; \
            l_sum *= alpha; \
            for (uint j = 0u; j < my_len; ++j) { \
                float p = exp2(sc_lds[wave][j] - m_new); \
                l_sum += p; \
                for (uint c = 0u; c < (HD)/32u; ++c) \
                    av[c] += p * kv_dec(v_lds[j][c * 32u + lane], is_fp16); \
            } \
            m = m_new; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (valid_r) { \
        float inv_l = 1.0f / l_sum; \
        size_t ob = ((size_t)r * n_heads + head) * (HD); \
        for (uint c = 0u; c < (HD)/32u; ++c) attn[ob + c * 32u + lane] = av[c] * inv_l; \
    } \
}
DEF_FLASH_OCL12(flash_gqa_hd64_bc32, 64, 16)
DEF_FLASH_OCL12(flash_gqa_hd128_bc16, 128, 16)
DEF_FLASH_OCL12(flash_gqa_hd128_bc32, 128, 16)

#define DEF_SPLITK_OCL12(NAME, HD, BC) \
__kernel void NAME(__global const float *q, __global const ushort *kv, \
                   __global float *partials, uint q_dim, uint kv_heads, uint splits, \
                   ulong position, uint slot, uint kv_tokens, uint kv_dim, \
                   ulong layer_off, ulong k_total_elems, uint is_fp16) { \
    __local float red[BC][32]; \
    __local float sc_lds[BC]; \
    const uint lane = get_local_id(0); \
    const uint sp = get_group_id(0); \
    const uint head = get_group_id(1); \
    const uint n_heads = q_dim / (HD); \
    const uint kvh = head / (n_heads / kv_heads); \
    const ulong n_tok = position + 1ul; \
    const ulong chunk = (n_tok + splits - 1ul) / splits; \
    const ulong t_beg = (ulong)sp * chunk; \
    const ulong t_end = (t_beg + chunk < n_tok) ? (t_beg + chunk) : n_tok; \
    const size_t pbase = ((size_t)head * splits + sp) * ((HD) + 2u); \
    if (t_beg >= t_end) { \
        if (lane == 0u) { partials[pbase] = -1e30f; partials[pbase + 1u] = 0.0f; } \
        return; \
    } \
    const float log2e_scale = 1.4426950408889634f / sqrt((float)(HD)); \
    float qv[(HD)/32]; float av[(HD)/32]; \
    for (uint c = 0u; c < (HD)/32u; ++c) { \
        qv[c] = q[(size_t)head * (HD) + c * 32u + lane]; \
        av[c] = 0.0f; \
    } \
    float m = -1e30f, l_sum = 0.0f; \
    const ulong base_kv = layer_off + (ulong)slot * kv_tokens * kv_dim + (ulong)kvh * (HD); \
    for (ulong t0 = t_beg; t0 < t_end; t0 += (BC)) { \
        uint tile_len = (uint)((t_end - t0 < (ulong)(BC)) ? (t_end - t0) : (ulong)(BC)); \
        for (uint j = 0u; j < tile_len; ++j) { \
            size_t off = (size_t)(base_kv + (t0 + j) * kv_dim); \
            float dot = 0.0f; \
            for (uint c = 0u; c < (HD)/32u; ++c) \
                dot += qv[c] * kv_dec(kv[off + c * 32u + lane], is_fp16); \
            red[j][lane] = dot; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        if (lane < tile_len) { \
            float s = 0.0f; \
            for (uint k = 0u; k < 32u; ++k) s += red[lane][k]; \
            sc_lds[lane] = s * log2e_scale; \
        } \
        barrier(CLK_LOCAL_MEM_FENCE); \
        float m_tile = -1e30f; \
        for (uint j = 0u; j < tile_len; ++j) if (sc_lds[j] > m_tile) m_tile = sc_lds[j]; \
        float m_new = m_tile > m ? m_tile : m; \
        float alpha = (l_sum == 0.0f) ? 0.0f : exp2(m - m_new); \
        for (uint c = 0u; c < (HD)/32u; ++c) av[c] *= alpha; \
        l_sum *= alpha; \
        for (uint j = 0u; j < tile_len; ++j) { \
            size_t off = (size_t)(base_kv + (t0 + j) * kv_dim + k_total_elems); \
            float p = exp2(sc_lds[j] - m_new); \
            l_sum += p; \
            for (uint c = 0u; c < (HD)/32u; ++c) \
                av[c] += p * kv_dec(kv[off + c * 32u + lane], is_fp16); \
        } \
        m = m_new; \
        barrier(CLK_LOCAL_MEM_FENCE); \
    } \
    if (lane == 0u) { partials[pbase] = m; partials[pbase + 1u] = l_sum; } \
    for (uint c = 0u; c < (HD)/32u; ++c) partials[pbase + 2u + c * 32u + lane] = av[c]; \
}
DEF_SPLITK_OCL12(flash_gqa_splitk_hd64, 64, 16)
DEF_SPLITK_OCL12(flash_gqa_splitk_hd128, 128, 16)
#endif

__kernel void flash_gqa_splitk_reduce(__global const float *partials, __global float *attn,
                                      uint head_dim, uint n_heads, uint splits) {
    uint head = get_group_id(0);
    uint d = get_local_id(0);
    if (head >= n_heads || d >= head_dim) return;
    uint stride = head_dim + 2u;
    const __global float *base = partials + (size_t)head * splits * stride;
    float m = -1e30f;
    for (uint s = 0u; s < splits; ++s) {
        float ms = base[s * stride];
        float ls = base[s * stride + 1u];
        if (ls > 0.0f && ms > m) m = ms;
    }
    float l_sum = 0.0f, acc = 0.0f;
    for (uint s = 0u; s < splits; ++s) {
        float ls = base[s * stride + 1u];
        if (ls <= 0.0f) continue;
        float w = exp2(base[s * stride] - m);
        l_sum += ls * w;
        acc += base[s * stride + 2u + d] * w;
    }
    attn[(size_t)head * head_dim + d] = acc / l_sum;
}
'''


# ---------------------------------------------------------------------------
# Minimal HIP ctypes driver
# ---------------------------------------------------------------------------
def pack_hip_args(args_list):
    fmt = "".join(f for f, _ in args_list)
    vals = [v for _, v in args_list]
    # Native C struct alignment (zero prefix '=' or '<' so Python inserts ABI padding!)
    return struct.pack(fmt, *vals)

class HipRunner:
    def __init__(self, hsaco: bytes):
        self.lib = ctypes.WinDLL("amdhip64_7.dll")
        v = c_int(0)
        self.lib.hipRuntimeGetVersion(byref(v))
        self.runtime_version = v.value
        assert self.lib.hipSetDevice(0) == 0
        self.mod = c_void_p()
        assert self.lib.hipModuleLoadData(byref(self.mod), hsaco) == 0
        self.fns = {}
        self.stream = c_void_p()
        assert self.lib.hipStreamCreate(byref(self.stream)) == 0
        self.ev0 = c_void_p(); self.ev1 = c_void_p()
        assert self.lib.hipEventCreate(byref(self.ev0)) == 0
        assert self.lib.hipEventCreate(byref(self.ev1)) == 0

    def fn(self, name: str):
        if name not in self.fns:
            f = c_void_p()
            st = self.lib.hipModuleGetFunction(byref(f), self.mod, name.encode())
            if st != 0:
                raise RuntimeError(f"hipModuleGetFunction({name}) failed: {st}")
            self.fns[name] = f
        return self.fns[name]

    def malloc_copy(self, arr: np.ndarray):
        p = c_void_p()
        nb = arr.nbytes
        assert self.lib.hipMalloc(byref(p), c_size_t(nb)) == 0
        assert self.lib.hipMemcpy(p, arr.ctypes.data_as(c_void_p), c_size_t(nb), 1) == 0
        return p, nb

    def malloc_empty(self, nb: int):
        p = c_void_p()
        assert self.lib.hipMalloc(byref(p), c_size_t(nb)) == 0
        return p

    def d2h(self, ptr, arr: np.ndarray):
        assert self.lib.hipMemcpy(arr.ctypes.data_as(c_void_p), ptr, c_size_t(arr.nbytes), 2) == 0

    def free(self, ptr):
        self.lib.hipFree(ptr)

    def launch(self, name, grid, block, args_list, warmup=2, iters=7):
        f = self.fn(name)
        packed = pack_hip_args(args_list)
        buf = create_string_buffer(packed, len(packed))
        sz = c_size_t(len(packed))
        # HIP_LAUNCH_PARAM_BUFFER_POINTER=1, SIZE=2, END=3
        cfg = (c_void_p * 5)(
            c_void_p(1), ctypes.cast(buf, c_void_p),
            c_void_p(2), ctypes.cast(ctypes.pointer(sz), c_void_p),
            c_void_p(3),
        )
        gx, gy, gz = grid
        bx, by, bz = block
        for _ in range(warmup):
            st = self.lib.hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, 0, self.stream, None, cfg)
            assert st == 0, f"HIP launch {name} failed: {st}"
        assert self.lib.hipStreamSynchronize(self.stream) == 0
        times = []
        for _ in range(iters):
            assert self.lib.hipEventRecord(self.ev0, self.stream) == 0
            st = self.lib.hipModuleLaunchKernel(f, gx, gy, gz, bx, by, bz, 0, self.stream, None, cfg)
            assert st == 0
            assert self.lib.hipEventRecord(self.ev1, self.stream) == 0
            assert self.lib.hipEventSynchronize(self.ev1) == 0
            ms = ctypes.c_float(0.0)
            assert self.lib.hipEventElapsedTime(byref(ms), self.ev0, self.ev1) == 0
            times.append(float(ms.value))
        return times

    def close(self):
        self.lib.hipEventDestroy(self.ev0)
        self.lib.hipEventDestroy(self.ev1)
        self.lib.hipStreamDestroy(self.stream)
        self.lib.hipModuleUnload(self.mod)


# ---------------------------------------------------------------------------
# Minimal OpenCL ctypes driver
# ---------------------------------------------------------------------------
class OclRunner:
    def __init__(self, target_substr: str, build_opts: str):
        cl = ctypes.WinDLL("OpenCL.dll")
        self.cl = cl
        cl.clGetPlatformIDs.argtypes = [c_uint, c_void_p, POINTER(c_uint)]
        cl.clGetDeviceIDs.argtypes = [c_void_p, c_ulonglong, c_uint, c_void_p, POINTER(c_uint)]
        cl.clGetDeviceInfo.argtypes = [c_void_p, c_uint, c_size_t, c_void_p, POINTER(c_size_t)]
        cl.clCreateContext.argtypes = [c_void_p, c_uint, c_void_p, c_void_p, c_void_p, POINTER(c_int)]
        cl.clCreateContext.restype = c_void_p
        cl.clCreateCommandQueue.argtypes = [c_void_p, c_void_p, c_ulonglong, POINTER(c_int)]
        cl.clCreateCommandQueue.restype = c_void_p
        cl.clCreateProgramWithSource.argtypes = [c_void_p, c_uint, POINTER(c_char_p), POINTER(c_size_t), POINTER(c_int)]
        cl.clCreateProgramWithSource.restype = c_void_p
        cl.clBuildProgram.argtypes = [c_void_p, c_uint, c_void_p, c_char_p, c_void_p, c_void_p]
        cl.clGetProgramBuildInfo.argtypes = [c_void_p, c_void_p, c_uint, c_size_t, c_void_p, POINTER(c_size_t)]
        cl.clCreateKernel.argtypes = [c_void_p, c_char_p, POINTER(c_int)]
        cl.clCreateKernel.restype = c_void_p
        cl.clSetKernelArg.argtypes = [c_void_p, c_uint, c_size_t, c_void_p]
        cl.clCreateBuffer.argtypes = [c_void_p, c_ulonglong, c_size_t, c_void_p, POINTER(c_int)]
        cl.clCreateBuffer.restype = c_void_p
        cl.clEnqueueWriteBuffer.argtypes = [c_void_p, c_void_p, c_uint, c_size_t, c_size_t, c_void_p, c_uint, c_void_p, c_void_p]
        cl.clEnqueueReadBuffer.argtypes = [c_void_p, c_void_p, c_uint, c_size_t, c_size_t, c_void_p, c_uint, c_void_p, c_void_p]
        cl.clEnqueueNDRangeKernel.argtypes = [c_void_p, c_void_p, c_uint, c_void_p, POINTER(c_size_t), POINTER(c_size_t), c_uint, c_void_p, POINTER(c_void_p)]
        cl.clGetEventProfilingInfo.argtypes = [c_void_p, c_uint, c_size_t, c_void_p, POINTER(c_size_t)]
        cl.clFinish.argtypes = [c_void_p]
        cl.clWaitForEvents.argtypes = [c_uint, POINTER(c_void_p)]
        cl.clReleaseEvent.argtypes = [c_void_p]
        cl.clReleaseMemObject.argtypes = [c_void_p]
        cl.clReleaseKernel.argtypes = [c_void_p]
        cl.clReleaseProgram.argtypes = [c_void_p]
        cl.clReleaseCommandQueue.argtypes = [c_void_p]
        cl.clReleaseContext.argtypes = [c_void_p]

        np_ = c_uint(0)
        cl.clGetPlatformIDs(0, None, byref(np_))
        plats = (c_void_p * np_.value)()
        cl.clGetPlatformIDs(np_.value, plats, None)
        found = None
        for pi in range(np_.value):
            nd = c_uint(0)
            if cl.clGetDeviceIDs(plats[pi], 4, 0, None, byref(nd)) != 0:
                continue
            devs = (c_void_p * nd.value)()
            cl.clGetDeviceIDs(plats[pi], 4, nd.value, devs, None)
            for di in range(nd.value):
                sz = c_size_t(0)
                cl.clGetDeviceInfo(devs[di], 0x102b, 0, None, byref(sz))
                b = create_string_buffer(sz.value)
                cl.clGetDeviceInfo(devs[di], 0x102b, sz.value, b, None)
                nm = b.value.decode("utf-8", "replace")
                if target_substr in nm:
                    found = (devs[di], nm)
                    break
            if found:
                break
        if not found:
            raise RuntimeError(f"OpenCL device matching {target_substr!r} not found")
        self.dev, self.name = found
        rc = c_int(0)
        dev_arr = (c_void_p * 1)(self.dev)
        self.ctx = cl.clCreateContext(None, 1, dev_arr, None, None, byref(rc))
        assert rc.value == 0
        # CL_QUEUE_PROFILING_ENABLE = 2
        self.q = cl.clCreateCommandQueue(self.ctx, self.dev, 2, byref(rc))
        assert rc.value == 0
        src_b = OCL_SRC.encode("utf-8")
        src_p = c_char_p(src_b)
        src_l = c_size_t(len(src_b))
        self.prog = cl.clCreateProgramWithSource(self.ctx, 1, byref(src_p), byref(src_l), byref(rc))
        assert rc.value == 0
        rc_b = cl.clBuildProgram(self.prog, 1, dev_arr, build_opts.encode("utf-8"), None, None)
        if rc_b != 0:
            sz = c_size_t(0)
            cl.clGetProgramBuildInfo(self.prog, self.dev, 0x1183, 0, None, byref(sz))
            log = create_string_buffer(sz.value)
            cl.clGetProgramBuildInfo(self.prog, self.dev, 0x1183, sz.value, log, None)
            raise RuntimeError(f"OpenCL build failed ({rc_b}) on {self.name}:\n{log.value.decode('utf-8','replace')[:4000]}")
        self.kernels = {}

    def k(self, name):
        if name not in self.kernels:
            rc = c_int(0)
            kn = self.cl.clCreateKernel(self.prog, name.encode("utf-8"), byref(rc))
            assert rc.value == 0, f"clCreateKernel({name}) failed: {rc.value}"
            self.kernels[name] = kn
        return self.kernels[name]

    def buf_from(self, arr: np.ndarray):
        rc = c_int(0)
        m = self.cl.clCreateBuffer(self.ctx, 1, arr.nbytes, None, byref(rc))
        assert rc.value == 0
        assert self.cl.clEnqueueWriteBuffer(self.q, m, 1, 0, arr.nbytes, arr.ctypes.data_as(c_void_p), 0, None, None) == 0
        return m

    def buf_empty(self, nb: int):
        rc = c_int(0)
        m = self.cl.clCreateBuffer(self.ctx, 1, nb, None, byref(rc))
        assert rc.value == 0
        return m

    def d2h(self, mem, arr: np.ndarray):
        assert self.cl.clEnqueueReadBuffer(self.q, mem, 1, 0, arr.nbytes, arr.ctypes.data_as(c_void_p), 0, None, None) == 0

    def release_buf(self, mem):
        self.cl.clReleaseMemObject(mem)

    def _set_args(self, kn, args):
        for i, (kind, val) in enumerate(args):
            if kind == "mem":
                v = c_void_p(val)
                assert self.cl.clSetKernelArg(kn, i, ctypes.sizeof(v), byref(v)) == 0
            elif kind == "u32":
                v = c_uint(val)
                assert self.cl.clSetKernelArg(kn, i, ctypes.sizeof(v), byref(v)) == 0
            elif kind == "u64":
                v = c_ulonglong(val)
                assert self.cl.clSetKernelArg(kn, i, ctypes.sizeof(v), byref(v)) == 0

    def launch(self, name, gws, lws, args, warmup=2, iters=7):
        kn = self.k(name)
        self._set_args(kn, args)
        g = (c_size_t * len(gws))(*gws)
        l = (c_size_t * len(lws))(*lws)
        for _ in range(warmup):
            st = self.cl.clEnqueueNDRangeKernel(self.q, kn, len(gws), None, g, l, 0, None, None)
            assert st == 0, f"OCL launch {name} failed: {st}"
        assert self.cl.clFinish(self.q) == 0
        times = []
        for _ in range(iters):
            ev = c_void_p()
            st = self.cl.clEnqueueNDRangeKernel(self.q, kn, len(gws), None, g, l, 0, None, byref(ev))
            assert st == 0
            assert self.cl.clWaitForEvents(1, byref(ev)) == 0
            t0 = c_ulonglong(0); t1 = c_ulonglong(0)
            self.cl.clGetEventProfilingInfo(ev, 0x1282, 8, byref(t0), None) # START
            self.cl.clGetEventProfilingInfo(ev, 0x1283, 8, byref(t1), None) # END
            self.cl.clReleaseEvent(ev)
            times.append(float(t1.value - t0.value) / 1e6)
        return times

    def launch_pair(self, name1, gws1, lws1, args1, name2, gws2, lws2, args2, warmup=2, iters=7, wall_iters=30):
        k1 = self.k(name1); k2 = self.k(name2)
        self._set_args(k1, args1); self._set_args(k2, args2)
        g1 = (c_size_t * len(gws1))(*gws1); l1 = (c_size_t * len(lws1))(*lws1)
        g2 = (c_size_t * len(gws2))(*gws2); l2 = (c_size_t * len(lws2))(*lws2)
        for _ in range(warmup):
            assert self.cl.clEnqueueNDRangeKernel(self.q, k1, len(gws1), None, g1, l1, 0, None, None) == 0
            assert self.cl.clEnqueueNDRangeKernel(self.q, k2, len(gws2), None, g2, l2, 0, None, None) == 0
        assert self.cl.clFinish(self.q) == 0
        ev_sum_times = []
        for _ in range(iters):
            e1 = c_void_p(); e2 = c_void_p()
            assert self.cl.clEnqueueNDRangeKernel(self.q, k1, len(gws1), None, g1, l1, 0, None, byref(e1)) == 0
            assert self.cl.clEnqueueNDRangeKernel(self.q, k2, len(gws2), None, g2, l2, 0, None, byref(e2)) == 0
            assert self.cl.clWaitForEvents(1, byref(e2)) == 0
            a0 = c_ulonglong(0); a1 = c_ulonglong(0); b0 = c_ulonglong(0); b1 = c_ulonglong(0)
            self.cl.clGetEventProfilingInfo(e1, 0x1282, 8, byref(a0), None)
            self.cl.clGetEventProfilingInfo(e1, 0x1283, 8, byref(a1), None)
            self.cl.clGetEventProfilingInfo(e2, 0x1282, 8, byref(b0), None)
            self.cl.clGetEventProfilingInfo(e2, 0x1283, 8, byref(b1), None)
            self.cl.clReleaseEvent(e1); self.cl.clReleaseEvent(e2)
            # Sum per-kernel durations (avoids AMD PAL cross-event timestamp anomaly).
            ev_sum_times.append(float((a1.value - a0.value) + (b1.value - b0.value)) / 1e6)
        t0 = time.perf_counter()
        for _ in range(wall_iters):
            assert self.cl.clEnqueueNDRangeKernel(self.q, k1, len(gws1), None, g1, l1, 0, None, None) == 0
            assert self.cl.clEnqueueNDRangeKernel(self.q, k2, len(gws2), None, g2, l2, 0, None, None) == 0
        assert self.cl.clFinish(self.q) == 0
        wall_ms = (time.perf_counter() - t0) * 1000.0 / wall_iters
        return ev_sum_times, wall_ms

    def close(self):
        for kn in self.kernels.values():
            self.cl.clReleaseKernel(kn)
        self.cl.clReleaseProgram(self.prog)
        self.cl.clReleaseCommandQueue(self.q)
        self.cl.clReleaseContext(self.ctx)


def main():
    before = check_gpu_safety("before")
    print(f"[SAFETY before] llama_alive={before['llama_alive']} ded={before['dedicated_mib']}", flush=True)
    if not before["llama_alive"]:
        raise RuntimeError("ABORT: llama-server.exe PID 11556 not running!")

    # 1. Compile HIP gfx1200 HSACO via COMGR v3.0 & audit spills
    comgr = ComgrCompiler()
    hsaco, audit = comgr.compile_hip(HIP_SRC)
    print(f"[COMGR v{comgr.version}] compiled gfx1200 HSACO ({len(hsaco)} bytes), scratch_inst_count={audit['scratch_inst_count']}", flush=True)
    for nm, kd in sorted(audit["kernels"].items()):
        print(f"  {nm}: {kd}", flush=True)
        assert kd["vgpr_spill_count"] == 0, f"SPILL in {nm}: {kd}"
        assert kd["sgpr_spill_count"] == 0, f"SGPR SPILL in {nm}: {kd}"
        assert kd["private_segment_fixed_size"] == 0, f"PRIVATE MEM in {nm}: {kd}"
    assert audit["scratch_inst_count"] == 0, f"SCRATCH INST FOUND: {audit['scratch_inst_count']}"

    hip = HipRunner(hsaco)
    ocl_amd = OclRunner("gfx1200", "-cl-std=CL2.0 -DIKC_HAVE_KHR_SUBGROUPS")
    ocl_b70 = OclRunner("Arc(TM) Pro B70", "-cl-std=CL1.2 -DIKC_HAVE_INTEL_SUBGROUPS")
    print(f"[BACKENDS] HIP={hip.runtime_version} | AMD_OCL={ocl_amd.name} | B70_OCL={ocl_b70.name}", flush=True)

    configs = [
        # (label, n_heads, kv_heads, hd, ctx_len, rows, pos)
        ("q30b_dec_1k",  32, 4, 128, 1024, 1,   1023),
        ("q30b_dec_2k",  32, 4, 128, 2048, 1,   2047),
        ("q30b_dec_4k",  32, 4, 128, 4096, 1,   4095),
        ("q30b_pp_1k",   32, 4, 128, 1024, 256, 768),
        ("q30b_pp_2k",   32, 4, 128, 2048, 256, 1792),
        ("q30b_pp_4k",   32, 4, 128, 4096, 256, 3840),
        ("q8b_dec_4k",   32, 8, 128, 4096, 1,   4095),
        ("q8b_pp_4k",    32, 8, 128, 4096, 256, 3840),
        ("q05b_pp_4k",   14, 2, 64,  4096, 256, 3840),
    ]

    results = []
    for label, nh, kvh, hd, ctx_len, rows, pos in configs:
        q_dim = nh * hd
        kv_dim = kvh * hd
        q_arr, pool_arr, k_u16, v_u16, k_total = make_kv_pool_and_q(nh, kvh, hd, ctx_len, rows, pos, seed=1337, is_fp16=0)
        ref_f64, srows = ref_gqa_fp64(q_arr, k_u16, v_u16, nh, kvh, hd, rows, pos, is_fp16=0)
        out_arr = np.zeros(rows * q_dim, dtype=np.float32)

        # ---- HIP gfx1200 ----
        dq, _ = hip.malloc_copy(q_arr)
        dkv, _ = hip.malloc_copy(pool_arr)
        dout = hip.malloc_empty(out_arr.nbytes)
        splits = 16 if rows == 1 else 1
        dpart = hip.malloc_empty(nh * splits * (hd + 2) * 4)

        hip_rec = {}
        t_leg = hip.launch(
            "legacy_tf_gqa", (1, rows * nh, 1), (64, 1, 1),
            [("Q", dq.value), ("Q", dkv.value), ("Q", dout.value),
             ("I", q_dim), ("I", hd), ("I", kvh), ("I", rows),
             ("Q", pos), ("I", 0), ("I", ctx_len), ("I", kv_dim),
             ("Q", 0), ("Q", k_total), ("I", 0)],
            warmup=1, iters=3,
        )
        hip.d2h(dout, out_arr)
        rl2, mabs = err_metrics(out_arr, ref_f64, rows, nh, hd, srows)
        hip_rec["legacy_ms"] = float(np.median(t_leg))
        hip_rec["legacy_rel_L2"] = rl2
        hip_rec["legacy_max_abs"] = mabs

        fk = "flash_gqa_hd64_bc32" if hd == 64 else "flash_gqa_hd128_bc16"
        t_fl = hip.launch(
            fk, ((rows + 3) // 4, nh, 1), (128, 1, 1),
            [("Q", dq.value), ("Q", dkv.value), ("Q", dout.value),
             ("I", q_dim), ("I", kvh), ("I", rows),
             ("Q", pos), ("I", 0), ("I", ctx_len), ("I", kv_dim),
             ("Q", 0), ("Q", k_total), ("I", 0)],
            warmup=2, iters=7,
        )
        hip.d2h(dout, out_arr)
        rl2, mabs = err_metrics(out_arr, ref_f64, rows, nh, hd, srows)
        hip_rec["flash_bc16_ms"] = float(np.median(t_fl))
        hip_rec["flash_bc16_rel_L2"] = rl2
        hip_rec["flash_bc16_max_abs"] = mabs
        hip_rec["flash_bc16_speedup"] = hip_rec["legacy_ms"] / hip_rec["flash_bc16_ms"]

        if hd == 128:
            t_fl32 = hip.launch(
                "flash_gqa_hd128_bc32", ((rows + 3) // 4, nh, 1), (128, 1, 1),
                [("Q", dq.value), ("Q", dkv.value), ("Q", dout.value),
                 ("I", q_dim), ("I", kvh), ("I", rows),
                 ("Q", pos), ("I", 0), ("I", ctx_len), ("I", kv_dim),
                 ("Q", 0), ("Q", k_total), ("I", 0)],
                warmup=2, iters=7,
            )
            hip.d2h(dout, out_arr)
            rl2, mabs = err_metrics(out_arr, ref_f64, rows, nh, hd, srows)
            hip_rec["flash_bc32_ms"] = float(np.median(t_fl32))
            hip_rec["flash_bc32_rel_L2"] = rl2
            hip_rec["flash_bc32_speedup"] = hip_rec["legacy_ms"] / hip_rec["flash_bc32_ms"]

        if rows == 1:
            sk = "flash_gqa_splitk_hd64" if hd == 64 else "flash_gqa_splitk_hd128"
            sk_args = [("Q", dq.value), ("Q", dkv.value), ("Q", dpart.value),
                       ("I", q_dim), ("I", kvh), ("I", splits),
                       ("Q", pos), ("I", 0), ("I", ctx_len), ("I", kv_dim),
                       ("Q", 0), ("Q", k_total), ("I", 0)]
            rd_args = [("Q", dpart.value), ("Q", dout.value), ("I", hd), ("I", nh), ("I", splits)]
            # Time back-to-back pair
            t_sk = []
            f1 = hip.fn(sk); f2 = hip.fn("flash_gqa_splitk_reduce")
            p1 = pack_hip_args(sk_args); b1 = create_string_buffer(p1, len(p1)); s1 = c_size_t(len(p1))
            c1 = (c_void_p * 5)(c_void_p(1), ctypes.cast(b1, c_void_p), c_void_p(2), ctypes.cast(ctypes.pointer(s1), c_void_p), c_void_p(3))
            p2 = pack_hip_args(rd_args); b2 = create_string_buffer(p2, len(p2)); s2 = c_size_t(len(p2))
            c2 = (c_void_p * 5)(c_void_p(1), ctypes.cast(b2, c_void_p), c_void_p(2), ctypes.cast(ctypes.pointer(s2), c_void_p), c_void_p(3))
            for _ in range(2):
                assert hip.lib.hipModuleLaunchKernel(f1, splits, nh, 1, 32, 1, 1, 0, hip.stream, None, c1) == 0
                assert hip.lib.hipModuleLaunchKernel(f2, nh, 1, 1, 128, 1, 1, 0, hip.stream, None, c2) == 0
            assert hip.lib.hipStreamSynchronize(hip.stream) == 0
            for _ in range(7):
                hip.lib.hipEventRecord(hip.ev0, hip.stream)
                hip.lib.hipModuleLaunchKernel(f1, splits, nh, 1, 32, 1, 1, 0, hip.stream, None, c1)
                hip.lib.hipModuleLaunchKernel(f2, nh, 1, 1, 128, 1, 1, 0, hip.stream, None, c2)
                hip.lib.hipEventRecord(hip.ev1, hip.stream)
                hip.lib.hipEventSynchronize(hip.ev1)
                ms = ctypes.c_float(0.0)
                hip.lib.hipEventElapsedTime(byref(ms), hip.ev0, hip.ev1)
                t_sk.append(float(ms.value))
            hip.d2h(dout, out_arr)
            rl2, mabs = err_metrics(out_arr, ref_f64, rows, nh, hd, srows)
            hip_rec["splitk16_ms"] = float(np.median(t_sk))
            hip_rec["splitk16_rel_L2"] = rl2
            hip_rec["splitk16_max_abs"] = mabs
            hip_rec["splitk16_speedup"] = hip_rec["legacy_ms"] / hip_rec["splitk16_ms"]

            if hd == 128 and nh % 4 == 0:
                fg = hip.fn("flash_gqa_splitk_g4_hd128")
                t_g4 = []
                for _ in range(2):
                    assert hip.lib.hipModuleLaunchKernel(fg, splits, nh // 4, 1, 128, 1, 1, 0, hip.stream, None, c1) == 0
                    assert hip.lib.hipModuleLaunchKernel(f2, nh, 1, 1, 128, 1, 1, 0, hip.stream, None, c2) == 0
                assert hip.lib.hipStreamSynchronize(hip.stream) == 0
                for _ in range(7):
                    hip.lib.hipEventRecord(hip.ev0, hip.stream)
                    hip.lib.hipModuleLaunchKernel(fg, splits, nh // 4, 1, 128, 1, 1, 0, hip.stream, None, c1)
                    hip.lib.hipModuleLaunchKernel(f2, nh, 1, 1, 128, 1, 1, 0, hip.stream, None, c2)
                    hip.lib.hipEventRecord(hip.ev1, hip.stream)
                    hip.lib.hipEventSynchronize(hip.ev1)
                    ms = ctypes.c_float(0.0)
                    hip.lib.hipEventElapsedTime(byref(ms), hip.ev0, hip.ev1)
                    t_g4.append(float(ms.value))
                hip.d2h(dout, out_arr)
                rl2, mabs = err_metrics(out_arr, ref_f64, rows, nh, hd, srows)
                hip_rec["splitk16_g4_ms"] = float(np.median(t_g4))
                hip_rec["splitk16_g4_rel_L2"] = rl2
                hip_rec["splitk16_g4_speedup"] = hip_rec["legacy_ms"] / hip_rec["splitk16_g4_ms"]
                # Also record 30-iter wall-clock pair time
                t0w = time.perf_counter()
                for _ in range(30):
                    hip.lib.hipModuleLaunchKernel(fg, splits, nh // 4, 1, 128, 1, 1, 0, hip.stream, None, c1)
                    hip.lib.hipModuleLaunchKernel(f2, nh, 1, 1, 128, 1, 1, 0, hip.stream, None, c2)
                hip.lib.hipStreamSynchronize(hip.stream)
                hip_rec["splitk16_g4_wall_ms"] = (time.perf_counter() - t0w) * 1000.0 / 30.0
                hip_rec["splitk16_g4_wall_speedup"] = hip_rec["legacy_ms"] / hip_rec["splitk16_g4_wall_ms"]

        hip.free(dpart); hip.free(dout); hip.free(dkv); hip.free(dq)

        # ---- OpenCL (AMD PAL 3661.0 & Intel Arc Pro B70 SG16) ----
        ocl_recs = {}
        for tag, r in [("amd_ocl", ocl_amd), ("b70_ocl", ocl_b70)]:
            mq = r.buf_from(q_arr)
            mkv = r.buf_from(pool_arr)
            mout = r.buf_empty(out_arr.nbytes)
            mpart = r.buf_empty(nh * splits * (hd + 2) * 4)
            rec = {}
            t_l = r.launch(
                "legacy_tf_gqa", (64, rows * nh), (64, 1),
                [("mem", mq), ("mem", mkv), ("mem", mout),
                 ("u32", q_dim), ("u32", hd), ("u32", kvh), ("u32", rows),
                 ("u64", pos), ("u32", 0), ("u32", ctx_len), ("u32", kv_dim),
                 ("u64", 0), ("u64", k_total), ("u32", 0)],
                warmup=1, iters=3,
            )
            r.d2h(mout, out_arr)
            rl2, mabs = err_metrics(out_arr, ref_f64, rows, nh, hd, srows)
            rec["legacy_ms"] = float(np.median(t_l))
            rec["legacy_rel_L2"] = rl2

            wg_sz = 64 if tag == "b70_ocl" else 128
            fk_o = "flash_gqa_hd64_bc32" if hd == 64 else "flash_gqa_hd128_bc16"
            t_f = r.launch(
                fk_o, (((rows + 3) // 4) * wg_sz, nh), (wg_sz, 1),
                [("mem", mq), ("mem", mkv), ("mem", mout),
                 ("u32", q_dim), ("u32", kvh), ("u32", rows),
                 ("u64", pos), ("u32", 0), ("u32", ctx_len), ("u32", kv_dim),
                 ("u64", 0), ("u64", k_total), ("u32", 0)],
                warmup=2, iters=7,
            )
            r.d2h(mout, out_arr)
            rl2, mabs = err_metrics(out_arr, ref_f64, rows, nh, hd, srows)
            rec["flash_ms"] = float(np.median(t_f))
            rec["flash_rel_L2"] = rl2
            rec["flash_max_abs"] = mabs
            rec["flash_speedup"] = rec["legacy_ms"] / rec["flash_ms"]

            if tag == "b70_ocl" and hd == 128:
                t_f32 = r.launch(
                    "flash_gqa_hd128_bc32", (((rows + 3) // 4) * wg_sz, nh), (wg_sz, 1),
                    [("mem", mq), ("mem", mkv), ("mem", mout),
                     ("u32", q_dim), ("u32", kvh), ("u32", rows),
                     ("u64", pos), ("u32", 0), ("u32", ctx_len), ("u32", kv_dim),
                     ("u64", 0), ("u64", k_total), ("u32", 0)],
                    warmup=2, iters=7,
                )
                r.d2h(mout, out_arr)
                rl2, mabs = err_metrics(out_arr, ref_f64, rows, nh, hd, srows)
                rec["flash_bc32_ms"] = float(np.median(t_f32))
                rec["flash_bc32_rel_L2"] = rl2
                rec["flash_bc32_speedup"] = rec["legacy_ms"] / rec["flash_bc32_ms"]

            if rows == 1:
                sk_o = "flash_gqa_splitk_hd64" if hd == 64 else "flash_gqa_splitk_hd128"
                sk_wg = 16 if tag == "b70_ocl" else 32
                t_s, t_s_wall = r.launch_pair(
                    sk_o, (splits * sk_wg, nh), (sk_wg, 1),
                    [("mem", mq), ("mem", mkv), ("mem", mpart),
                     ("u32", q_dim), ("u32", kvh), ("u32", splits),
                     ("u64", pos), ("u32", 0), ("u32", ctx_len), ("u32", kv_dim),
                     ("u64", 0), ("u64", k_total), ("u32", 0)],
                    "flash_gqa_splitk_reduce", (nh * hd,), (hd,),
                    [("mem", mpart), ("mem", mout), ("u32", hd), ("u32", nh), ("u32", splits)],
                    warmup=2, iters=7,
                )
                r.d2h(mout, out_arr)
                rl2, mabs = err_metrics(out_arr, ref_f64, rows, nh, hd, srows)
                rec["splitk16_ms"] = float(np.median(t_s))
                rec["splitk16_wall_ms"] = float(t_s_wall)
                rec["splitk16_rel_L2"] = rl2
                rec["splitk16_max_abs"] = mabs
                rec["splitk16_speedup"] = rec["legacy_ms"] / rec["splitk16_ms"]
                rec["splitk16_wall_speedup"] = rec["legacy_ms"] / rec["splitk16_wall_ms"]

            r.release_buf(mpart); r.release_buf(mout); r.release_buf(mkv); r.release_buf(mq)
            ocl_recs[tag] = rec

        print(
            f"[{label}] "
            f"HIP: leg={hip_rec['legacy_ms']:.3f}(e={hip_rec['legacy_rel_L2']:.1e}) fl={hip_rec['flash_bc16_ms']:.3f}({hip_rec['flash_bc16_speedup']:.2f}x,e={hip_rec['flash_bc16_rel_L2']:.1e})"
            + (f" bc32={hip_rec['flash_bc32_ms']:.3f}({hip_rec['flash_bc32_speedup']:.2f}x,e={hip_rec['flash_bc32_rel_L2']:.1e})" if "flash_bc32_ms" in hip_rec else "")
            + (f" sk16={hip_rec['splitk16_ms']:.3f}({hip_rec['splitk16_speedup']:.2f}x,e={hip_rec['splitk16_rel_L2']:.1e})" if "splitk16_ms" in hip_rec else "")
            + (f" g4={hip_rec['splitk16_g4_ms']:.3f}({hip_rec['splitk16_g4_speedup']:.2f}x,e={hip_rec['splitk16_g4_rel_L2']:.1e})" if "splitk16_g4_ms" in hip_rec else "")
            + f" | AMD_OCL2: leg={ocl_recs['amd_ocl']['legacy_ms']:.3f} fl={ocl_recs['amd_ocl']['flash_ms']:.3f}({ocl_recs['amd_ocl']['flash_speedup']:.2f}x,e={ocl_recs['amd_ocl']['flash_rel_L2']:.1e})"
            + (f" sk16={ocl_recs['amd_ocl']['splitk16_ms']:.3f}/w={ocl_recs['amd_ocl']['splitk16_wall_ms']:.3f}({ocl_recs['amd_ocl']['splitk16_wall_speedup']:.2f}x,e={ocl_recs['amd_ocl']['splitk16_rel_L2']:.1e})" if "splitk16_ms" in ocl_recs["amd_ocl"] else "")
            + f" | B70_OCL: leg={ocl_recs['b70_ocl']['legacy_ms']:.3f} fl={ocl_recs['b70_ocl']['flash_ms']:.3f}({ocl_recs['b70_ocl']['flash_speedup']:.2f}x,e={ocl_recs['b70_ocl']['flash_rel_L2']:.1e})"
            + (f" bc32={ocl_recs['b70_ocl']['flash_bc32_ms']:.3f}({ocl_recs['b70_ocl']['flash_bc32_speedup']:.2f}x,e={ocl_recs['b70_ocl']['flash_bc32_rel_L2']:.1e})" if "flash_bc32_ms" in ocl_recs["b70_ocl"] else "")
            + (f" sk16={ocl_recs['b70_ocl']['splitk16_ms']:.3f}/w={ocl_recs['b70_ocl']['splitk16_wall_ms']:.3f}({ocl_recs['b70_ocl']['splitk16_wall_speedup']:.2f}x,e={ocl_recs['b70_ocl']['splitk16_rel_L2']:.1e})" if "splitk16_ms" in ocl_recs["b70_ocl"] else ""),
            flush=True,
        )
        # Fail loudly if any kernel diverges from FP64 reference
        for key in ("legacy_rel_L2", "flash_bc16_rel_L2", "flash_bc32_rel_L2", "splitk16_rel_L2", "splitk16_g4_rel_L2"):
            if key in hip_rec and not (hip_rec[key] < 1e-4):
                raise RuntimeError(f"HIP numerical fail on {label} {key}={hip_rec[key]}")
        for tag in ("amd_ocl", "b70_ocl"):
            for key in ("legacy_rel_L2", "flash_rel_L2", "flash_bc32_rel_L2", "splitk16_rel_L2"):
                if key in ocl_recs[tag] and not (ocl_recs[tag][key] < 1e-4):
                    raise RuntimeError(f"{tag} numerical fail on {label} {key}={ocl_recs[tag][key]}")
        results.append({
            "label": label, "n_heads": nh, "kv_heads": kvh, "head_dim": hd,
            "ctx_len": ctx_len, "rows": rows, "pos": pos,
            "hip_gfx1200": hip_rec, "amd_ocl_gfx1200": ocl_recs["amd_ocl"], "b70_ocl_sg16": ocl_recs["b70_ocl"],
        })

    hip.close(); ocl_amd.close(); ocl_b70.close()
    after = check_gpu_safety("after")
    print(f"[SAFETY after] llama_alive={after['llama_alive']} ded={after['dedicated_mib']}", flush=True)
    assert after["llama_alive"] and after["llama_start"] == before["llama_start"]

    payload = {
        "comgr_version": comgr.version,
        "hip_runtime_version": hip.runtime_version,
        "hsaco_bytes": len(hsaco),
        "gfx1200_spill_audit": audit,
        "safety_before": before,
        "safety_after": after,
        "results": results,
    }
    OUT_JSON.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"WROTE {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
