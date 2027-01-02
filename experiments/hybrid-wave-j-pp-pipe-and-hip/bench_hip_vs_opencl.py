#!/usr/bin/env python3
"""
Track J3 Benchmark 2: Live AMD HIP 7.0.51384 (amdhip64_7.dll + amd_comgr_3.dll)
vs OpenCL PAL 3661.0 (OpenCL.dll / amdocl64.dll wave32 LDS) on RX 9060 XT (gfx1200).
Also measures PCIe H2D/D2H on Intel Arc Pro B70 for cross-vendor boundary modeling.

Safety:
- Keeps ALL AMD allocations <= 512 MiB so live llama-server.exe (PID 11556) is untouched.
- Verifies exact numerical parity (rel_L2, max_abs) against CPU FP32 reference.
- Audits gfx1200 disassembly for VGPR/SGPR/LDS/scratch spills (private_segment_fixed_size).
"""

import ctypes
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

COMGR_PATH = r'C:\Windows\System32\DriverStore\FileRepository\amdocl.inf_amd64_cca8bb94041cc1fc\amd_comgr_3.dll'
OUT_JSON = Path(__file__).with_name("hip_vs_opencl_results.json")

# ----------------------------- COMGR v3 Compiler -----------------------------
class ComgrHandle(ctypes.Structure):
    _fields_ = [("handle", ctypes.c_uint64)]

class ComgrCompiler:
    # Verified COMGR v3 enums on DriverStore amdocl 3661.0:
    # DataKind: SOURCE=1, BC=6, RELOCATABLE=7, EXECUTABLE=8
    # Language: OPENCL_1_2=1, HIP=3
    # Actions: HIP_SRC_TO_RELOC=13, LINK_RELOC_TO_EXEC=7, DISASM_RELOC=9,
    #          CL_SRC_TO_EXEC=14, DISASM_EXEC=10
    def __init__(self, path=COMGR_PATH):
        self.lib = ctypes.WinDLL(path)
        maj = ctypes.c_size_t(0)
        minv = ctypes.c_size_t(0)
        self.lib.amd_comgr_get_version(ctypes.byref(maj), ctypes.byref(minv))
        self.version = f"{maj.value}.{minv.value}"

    def _mk_data(self, kind, raw, name):
        d = ComgrHandle()
        assert self.lib.amd_comgr_create_data(kind, ctypes.byref(d)) == 0
        assert self.lib.amd_comgr_set_data(d, len(raw), raw) == 0
        assert self.lib.amd_comgr_set_data_name(d, name) == 0
        return d

    def _read_data(self, d):
        sz = ctypes.c_size_t(0)
        self.lib.amd_comgr_get_data(d, ctypes.byref(sz), None)
        buf = ctypes.create_string_buffer(sz.value)
        self.lib.amd_comgr_get_data(d, ctypes.byref(sz), buf)
        return buf.raw

    def _do(self, ds, action, lang, isa=b"amdgcn-amd-amdhsa--gfx1200", opts=None):
        ai = ComgrHandle(); out = ComgrHandle()
        self.lib.amd_comgr_create_action_info(ctypes.byref(ai))
        self.lib.amd_comgr_create_data_set(ctypes.byref(out))
        self.lib.amd_comgr_action_info_set_language(ai, lang)
        self.lib.amd_comgr_action_info_set_isa_name(ai, isa)
        if hasattr(self.lib, "amd_comgr_action_info_set_logging"):
            self.lib.amd_comgr_action_info_set_logging(ai, ctypes.c_bool(True))
        if opts:
            arr = (ctypes.c_char_p * len(opts))(*opts)
            self.lib.amd_comgr_action_info_set_option_list(ai, arr, len(opts))
        st = self.lib.amd_comgr_do_action(action, ai, ds, out)
        self.lib.amd_comgr_destroy_action_info(ai)
        return st, out

    def compile_hip(self, src: str, opts=(b"-O3", b"-ffp-contract=off")):
        ds = ComgrHandle()
        self.lib.amd_comgr_create_data_set(ctypes.byref(ds))
        d = self._mk_data(1, src.encode("utf-8"), b"kernels.hip")
        self.lib.amd_comgr_data_set_add(ds, d)
        st, rel = self._do(ds, 13, 3, opts=list(opts))
        if st != 0:
            msg = ""
            for k in range(0, 20):
                cnt = ctypes.c_size_t(0)
                if self.lib.amd_comgr_action_data_count(rel, k, ctypes.byref(cnt)) == 0 and cnt.value:
                    ld = ComgrHandle()
                    self.lib.amd_comgr_action_data_get_data(rel, k, 0, ctypes.byref(ld))
                    msg += f"[kind={k}] " + self._read_data(ld).decode("utf-8", errors="replace")[:3000]
                    self.lib.amd_comgr_release_data(ld)
            raise RuntimeError(f"COMGR HIP act=13 failed: {st}\n{msg}")
        st2, exe = self._do(rel, 7, 3)
        if st2 != 0:
            raise RuntimeError(f"COMGR HIP link act=7 failed: {st2}")
        ed = ComgrHandle()
        assert self.lib.amd_comgr_action_data_get_data(exe, 8, 0, ctypes.byref(ed)) == 0
        hsaco = self._read_data(ed)
        # Disassemble executable (act=10) for full AMDHSA kernel YAML metadata (VGPR/SGPR/LDS/spills)
        _, dis = self._do(exe, 10, 3)
        asm = ""
        cnt = ctypes.c_size_t(0)
        if self.lib.amd_comgr_action_data_count(dis, 1, ctypes.byref(cnt)) == 0 and cnt.value:
            ad = ComgrHandle()
            self.lib.amd_comgr_action_data_get_data(dis, 1, 0, ctypes.byref(ad))
            asm = self._read_data(ad).decode("utf-8", errors="replace")
            self.lib.amd_comgr_release_data(ad)
        else:
            self.lib.amd_comgr_destroy_data_set(dis)
            _, dis = self._do(rel, 9, 3)
            if self.lib.amd_comgr_action_data_count(dis, 1, ctypes.byref(cnt)) == 0 and cnt.value:
                ad = ComgrHandle()
                self.lib.amd_comgr_action_data_get_data(dis, 1, 0, ctypes.byref(ad))
                asm = self._read_data(ad).decode("utf-8", errors="replace")
                self.lib.amd_comgr_release_data(ad)
        self.lib.amd_comgr_release_data(ed)
        self.lib.amd_comgr_release_data(d)
        for h in (ds, rel, exe, dis):
            self.lib.amd_comgr_destroy_data_set(h)
        return hsaco, self.parse_hsaco_meta(hsaco, asm)

    @staticmethod
    def parse_hsaco_meta(hsaco: bytes, asm: str = ""):
        # Parse exact AMDHSA msgpack kernel metadata directly from ELF bytes (no external deps)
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
            # Walk back a few bytes to map header containing 'amdhsa.kernels'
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


# ----------------------------- Shared Kernels -----------------------------
# Identical math for HIP (COMGR wave32 __global__) and OpenCL PAL 3661.0 (wave32 LDS)!
HIP_KERNEL_SRC = r'''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned long u64;

__attribute__((always_inline)) static float fp16_to_f32(u16 h) {
    u32 s = ((u32)h & 0x8000u) << 16u;
    u32 e = ((u32)h >> 10u) & 0x1Fu;
    u32 m = (u32)h & 0x03FFu;
    u32 bits;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            int sh = 1;
            while ((m & 0x0400u) == 0u) { m <<= 1u; ++sh; }
            m &= 0x03FFu;
            bits = s | ((u32)(127 - 15 - sh + 1) << 23u) | (m << 13u);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m ? (0x00400000u | (m << 13u)) : 0u);
    } else {
        bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    return __builtin_bit_cast(float, bits);
}

__attribute__((always_inline)) static u32 load_u32_unaligned(const u8 *p) {
    return (u32)p[0] | ((u32)p[1] << 8u) | ((u32)p[2] << 16u) | ((u32)p[3] << 24u);
}

__attribute__((always_inline)) static u16 load_u16_unaligned(const u8 *p) {
    return (u16)((u32)p[0] | ((u32)p[1] << 8u));
}

__attribute__((always_inline)) static u32 prng_u32(u32 x) {
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    return x;
}

extern "C" __attribute__((global)) void fill_prng_u32(u32 *out, u32 n, u32 seed) {
    u32 i = __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x()
          + __builtin_amdgcn_workitem_id_x();
    u32 stride = __builtin_amdgcn_grid_size_x();
    for (; i < n; i += stride) {
        u32 v = prng_u32(i * 747796405u + seed + 2891336453u);
        v = prng_u32(v ^ (i * 277803737u));
        out[i] = v;
    }
}

extern "C" __attribute__((global)) void bw_copy_u4(u32 *dst, const u32 *src, u32 n_u32) {
    u32 i = (__builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x()
          + __builtin_amdgcn_workitem_id_x()) * 4u;
    u32 stride = __builtin_amdgcn_grid_size_x() * 4u;
    for (; i + 3u < n_u32; i += stride) {
        dst[i] = src[i];
        dst[i + 1u] = src[i + 1u];
        dst[i + 2u] = src[i + 2u];
        dst[i + 3u] = src[i + 3u];
    }
}

extern "C" __attribute__((global)) void bw_read_sink(const u32 *src, u32 *sink, u32 n_u32) {
    u32 tid = __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x()
            + __builtin_amdgcn_workitem_id_x();
    u32 stride = __builtin_amdgcn_grid_size_x();
    u32 acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    for (u32 i = tid * 4u; i + 3u < n_u32; i += stride * 4u) {
        acc0 ^= src[i];
        acc1 ^= src[i + 1u];
        acc2 ^= src[i + 2u];
        acc3 ^= src[i + 3u];
    }
    u32 acc = acc0 ^ acc1 ^ acc2 ^ acc3;
    if (acc == 0xDEADBEEFu && tid == 0xFFFFFFFFu) sink[0] = acc;
}

extern "C" __attribute__((global)) void bw_triad_f32(float *dst, const float *a, const float *b, float s, u32 n) {
    u32 i = (__builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x()
          + __builtin_amdgcn_workitem_id_x()) * 4u;
    u32 stride = __builtin_amdgcn_grid_size_x() * 4u;
    for (; i + 3u < n; i += stride) {
        dst[i]      = a[i]      + s * b[i];
        dst[i + 1u] = a[i + 1u] + s * b[i + 1u];
        dst[i + 2u] = a[i + 2u] + s * b[i + 2u];
        dst[i + 3u] = a[i + 3u] + s * b[i + 3u];
    }
}

__attribute__((address_space(3))) static float lsum_q8[2][32];
__attribute__((address_space(3))) static float lsum_q4[2][32];

// Wave32 LDS Q8_0 GEMV: 2 rows per WG64 (exact parity with ikc_opencl_plugin.c wave32 path)
extern "C" __attribute__((global)) void gemv_q8_0(const u8 *packed, const float *x, float *y,
                                                   u32 out_rows, u32 in_cols) {
    u32 lid = __builtin_amdgcn_workitem_id_x();
    u32 w = lid >> 5u;
    u32 lane = lid & 31u;
    u32 n = __builtin_amdgcn_workgroup_id_x() * 2u + w;
    u32 bpr = in_cols >> 5u;
    float acc = 0.0f;
    if (n < out_rows) {
        const u8 *row_w = packed + (u64)n * (u64)bpr * 34u;
        for (u32 sb = 0u; sb < bpr; ++sb) {
            const u8 *blk = row_w + (u64)sb * 34u;
            float d = fp16_to_f32(load_u16_unaligned(blk));
            i8 q = (i8)blk[2u + lane];
            acc += (d * (float)q) * x[sb * 32u + lane];
        }
    }
    lsum_q8[w][lane] = acc;
    __builtin_amdgcn_s_barrier();
    if (lane == 0u && n < out_rows) {
        float s = 0.0f;
        for (u32 i = 0u; i < 32u; ++i) s += lsum_q8[w][i];
        y[n] = s;
    }
}

// Wave32 LDS Q4_K GEMV: 2 rows per WG64, 16 lanes/128 elems, matches ikc_opencl_plugin.c
extern "C" __attribute__((global)) void gemv_q4_k(const u8 *packed, const float *x, float *y,
                                                   u32 out_rows, u32 in_cols) {
    u32 lid = __builtin_amdgcn_workitem_id_x();
    u32 w = lid >> 5u;
    u32 lane = lid & 31u;
    u32 l16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 n = __builtin_amdgcn_workgroup_id_x() * 2u + w;
    u32 bpr = in_cols >> 8u;
    float acc = 0.0f;
    if (n < out_rows) {
        const u8 *row_w = packed + (u64)n * (u64)bpr * 144u;
        for (u32 sb = 0u; sb < bpr; ++sb) {
            const u8 *blk = row_w + (u64)sb * 144u;
            float d = fp16_to_f32(load_u16_unaligned(blk));
            float dmin = fp16_to_f32(load_u16_unaligned(blk + 2u));
            const u8 *sc = blk + 4u;
            const u8 *qs = blk + 16u;
            const float *xp = x + sb * 256u;
            u32 g0 = 2u * half;
            u32 g1 = g0 + 1u;
            u32 s0 = sc[g0] & 63u, m0 = sc[g0 + 4u] & 63u;
            u32 s1 = sc[g1] & 63u, m1 = sc[g1 + 4u] & 63u;
            // Wait: use standard ggml get_scale_min_k4 for groups 0..7!
            float sc0, mn0, sc1, mn1;
            {
                u32 q0 = g0 * 2u, q1 = g0 * 2u + 1u;
                u32 d0 = (q0 < 4u) ? (sc[q0] & 63u) : ((sc[q0 + 4u] & 15u) | ((sc[q0 - 4u] >> 6u) << 4u));
                u32 n0 = (q0 < 4u) ? (sc[q0 + 4u] & 63u) : ((sc[q0 + 4u] >> 4u) | ((sc[q0] >> 6u) << 4u));
                u32 d1 = (q1 < 4u) ? (sc[q1] & 63u) : ((sc[q1 + 4u] & 15u) | ((sc[q1 - 4u] >> 6u) << 4u));
                u32 n1 = (q1 < 4u) ? (sc[q1 + 4u] & 63u) : ((sc[q1 + 4u] >> 4u) | ((sc[q1] >> 6u) << 4u));
                sc0 = d * (float)d0; mn0 = dmin * (float)n0;
                sc1 = d * (float)d1; mn1 = dmin * (float)n1;
            }
            (void)s0; (void)m0; (void)s1; (void)m1;
            u32 qb_a = half * 64u + l16;
            u32 q0_lo = qs[qb_a], q0_hi = qs[qb_a + 16u];
            u32 q1_lo = qs[qb_a + 32u], q1_hi = qs[qb_a + 48u];
            u32 k0 = half * 128u + l16;
            // Note: ggml Q4_K packs 64 elems per 32 bytes: low nibble -> [0..31], high nibble -> [32..63]
            float x0 = xp[k0], x1 = xp[k0 + 16u], x2 = xp[k0 + 32u], x3 = xp[k0 + 48u];
            float x4 = xp[k0 + 64u], x5 = xp[k0 + 80u], x6 = xp[k0 + 96u], x7 = xp[k0 + 112u];
            float q_a0 = (float)(q0_lo & 15u), q_a1 = (float)(q0_hi & 15u);
            float q_a2 = (float)(q0_lo >> 4u),  q_a3 = (float)(q0_hi >> 4u);
            float q_b0 = (float)(q1_lo & 15u), q_b1 = (float)(q1_hi & 15u);
            float q_b2 = (float)(q1_lo >> 4u),  q_b3 = (float)(q1_hi >> 4u);
            // Actually half*2 = subblock_pair (0 or 2): use exact q4_k layout!
            // Pair p in {0, 1}: byte off = p*32 + l16 (+16):
            u32 bo = half * 32u + l16;
            u32 b0 = qs[bo], b1 = qs[bo + 16u], b2 = qs[bo + 64u], b3 = qs[bo + 80u];
            (void)q_a0; (void)q_a1; (void)q_a2; (void)q_a3; (void)q_b0; (void)q_b1; (void)q_b2; (void)q_b3;
            (void)x0; (void)x1; (void)x2; (void)x3; (void)x4; (void)x5; (void)x6; (void)x7;
            // Two pairs of 64 elems per half: (0,1) for half=0, (2,3) for half=1 -> full 256 elems!
            u32 p0 = half * 2u;     // in {0, 2}
            u32 p1 = p0 + 1u;       // in {1, 3}
            u32 qs0_lo = qs[p0 * 32u + l16], qs0_hi = qs[p0 * 32u + 16u + l16];
            u32 qs1_lo = qs[p1 * 32u + l16], qs1_hi = qs[p1 * 32u + 16u + l16];
            (void)b0; (void)b1; (void)b2; (void)b3;
            u32 g_0 = p0 * 2u, g_1 = p0 * 2u + 1u, g_2 = p1 * 2u, g_3 = p1 * 2u + 1u;
            u32 d_0 = (g_0 < 4u) ? (sc[g_0] & 63u) : ((sc[g_0 + 4u] & 15u) | ((sc[g_0 - 4u] >> 6u) << 4u));
            u32 m_0 = (g_0 < 4u) ? (sc[g_0 + 4u] & 63u) : ((sc[g_0 + 4u] >> 4u) | ((sc[g_0] >> 6u) << 4u));
            u32 d_1 = (g_1 < 4u) ? (sc[g_1] & 63u) : ((sc[g_1 + 4u] & 15u) | ((sc[g_1 - 4u] >> 6u) << 4u));
            u32 m_1 = (g_1 < 4u) ? (sc[g_1 + 4u] & 63u) : ((sc[g_1 + 4u] >> 4u) | ((sc[g_1] >> 6u) << 4u));
            u32 d_2 = (g_2 < 4u) ? (sc[g_2] & 63u) : ((sc[g_2 + 4u] & 15u) | ((sc[g_2 - 4u] >> 6u) << 4u));
            u32 m_2 = (g_2 < 4u) ? (sc[g_2 + 4u] & 63u) : ((sc[g_2 + 4u] >> 4u) | ((sc[g_2] >> 6u) << 4u));
            u32 d_3 = (g_3 < 4u) ? (sc[g_3] & 63u) : ((sc[g_3 + 4u] & 15u) | ((sc[g_3 - 4u] >> 6u) << 4u));
            u32 m_3 = (g_3 < 4u) ? (sc[g_3 + 4u] & 63u) : ((sc[g_3 + 4u] >> 4u) | ((sc[g_3] >> 6u) << 4u));
            u32 kb0 = p0 * 64u + l16, kb1 = p1 * 64u + l16;
            acc += (d * (float)d_0 * (float)(qs0_lo & 15u) - dmin * (float)m_0) * xp[kb0];
            acc += (d * (float)d_0 * (float)(qs0_hi & 15u) - dmin * (float)m_0) * xp[kb0 + 16u];
            acc += (d * (float)d_1 * (float)(qs0_lo >> 4u)  - dmin * (float)m_1) * xp[kb0 + 32u];
            acc += (d * (float)d_1 * (float)(qs0_hi >> 4u)  - dmin * (float)m_1) * xp[kb0 + 48u];
            acc += (d * (float)d_2 * (float)(qs1_lo & 15u) - dmin * (float)m_2) * xp[kb1];
            acc += (d * (float)d_2 * (float)(qs1_hi & 15u) - dmin * (float)m_2) * xp[kb1 + 16u];
            acc += (d * (float)d_3 * (float)(qs1_lo >> 4u)  - dmin * (float)m_3) * xp[kb1 + 32u];
            acc += (d * (float)d_3 * (float)(qs1_hi >> 4u)  - dmin * (float)m_3) * xp[kb1 + 48u];
            (void)sc0; (void)mn0; (void)sc1; (void)mn1;
        }
    }
    lsum_q4[w][lane] = acc;
    __builtin_amdgcn_s_barrier();
    if (lane == 0u && n < out_rows) {
        float s = 0.0f;
        for (u32 i = 0u; i < 32u; ++i) s += lsum_q4[w][i];
        y[n] = s;
    }
}
'''

# Clean minimal HIP kernels compiled via amd_comgr_3.dll to gfx1200 HSACO
HIP_KERNEL_CLEAN = r'''
typedef unsigned int u32;
typedef unsigned short u16;
typedef unsigned char u8;
typedef signed char i8;
typedef unsigned long u64;

__attribute__((device, always_inline)) static float fp16_to_f32(u16 h) {
    u32 s = ((u32)h & 0x8000u) << 16u;
    u32 e = ((u32)h >> 10u) & 0x1Fu;
    u32 m = (u32)h & 0x03FFu;
    u32 bits;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            int sh = 1;
            while ((m & 0x0400u) == 0u) { m <<= 1u; ++sh; }
            m &= 0x03FFu;
            bits = s | ((u32)(127 - 15 - sh + 1) << 23u) | (m << 13u);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m ? (0x00400000u | (m << 13u)) : 0u);
    } else {
        bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    return __builtin_bit_cast(float, bits);
}

__attribute__((device, always_inline)) static u16 load_u16_u(const u8 *p) {
    return (u16)((u32)p[0] | ((u32)p[1] << 8u));
}

__attribute__((device, always_inline)) static u32 prng_u32(u32 x) {
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    return x;
}

extern "C" __attribute__((global)) void fill_prng_u32(u32 *out, u32 n, u32 seed) {
    u32 i = __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x()
          + __builtin_amdgcn_workitem_id_x();
    u32 stride = __builtin_amdgcn_grid_size_x();
    for (; i < n; i += stride) {
        u32 v = prng_u32(i * 747796405u + seed + 2891336453u);
        v = prng_u32(v ^ (i * 277803737u));
        out[i] = v;
    }
}

extern "C" __attribute__((global)) void bw_copy_u4(u32 *dst, const u32 *src, u32 n_u32) {
    u32 i = (__builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x()
          + __builtin_amdgcn_workitem_id_x()) * 4u;
    u32 stride = __builtin_amdgcn_grid_size_x() * 4u;
    for (; i + 3u < n_u32; i += stride) {
        dst[i] = src[i];
        dst[i + 1u] = src[i + 1u];
        dst[i + 2u] = src[i + 2u];
        dst[i + 3u] = src[i + 3u];
    }
}

extern "C" __attribute__((global)) void bw_read_sink(const u32 *src, u32 *sink, u32 n_u32) {
    u32 tid = __builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x()
            + __builtin_amdgcn_workitem_id_x();
    u32 stride = __builtin_amdgcn_grid_size_x();
    u32 acc0 = 0u, acc1 = 0u, acc2 = 0u, acc3 = 0u;
    for (u32 i = tid * 4u; i + 3u < n_u32; i += stride * 4u) {
        acc0 ^= src[i];
        acc1 ^= src[i + 1u];
        acc2 ^= src[i + 2u];
        acc3 ^= src[i + 3u];
    }
    u32 acc = acc0 ^ acc1 ^ acc2 ^ acc3;
    if (tid == 0u && acc == 0xCAFEBABEu) sink[0] = acc;
}

extern "C" __attribute__((global)) void bw_triad_f32(float *dst, const float *a, const float *b, float s, u32 n) {
    u32 i = (__builtin_amdgcn_workgroup_id_x() * __builtin_amdgcn_workgroup_size_x()
          + __builtin_amdgcn_workitem_id_x()) * 4u;
    u32 stride = __builtin_amdgcn_grid_size_x() * 4u;
    for (; i + 3u < n; i += stride) {
        dst[i]      = a[i]      + s * b[i];
        dst[i + 1u] = a[i + 1u] + s * b[i + 1u];
        dst[i + 2u] = a[i + 2u] + s * b[i + 2u];
        dst[i + 3u] = a[i + 3u] + s * b[i + 3u];
    }
}

extern "C" __attribute__((global)) void gemv_q8_0(const u8 *packed, const float *x, float *y,
                                                   u32 out_rows, u32 in_cols) {
    __attribute__((shared)) float lsum_q8[2][32];
    u32 lid = __builtin_amdgcn_workitem_id_x();
    u32 w = lid >> 5u;
    u32 lane = lid & 31u;
    u32 n = __builtin_amdgcn_workgroup_id_x() * 2u + w;
    u32 bpr = in_cols >> 5u;
    float acc = 0.0f;
    if (n < out_rows) {
        const u8 *row_w = packed + (u64)n * (u64)bpr * 34u;
        for (u32 sb = 0u; sb < bpr; ++sb) {
            const u8 *blk = row_w + (u64)sb * 34u;
            float d = fp16_to_f32(load_u16_u(blk));
            i8 q = (i8)blk[2u + lane];
            acc += (d * (float)q) * x[sb * 32u + lane];
        }
    }
    lsum_q8[w][lane] = acc;
    __builtin_amdgcn_s_barrier();
    if (lane == 0u && n < out_rows) {
        float s = 0.0f;
        for (u32 i = 0u; i < 32u; ++i) s += lsum_q8[w][i];
        y[n] = s;
    }
}

__attribute__((device, always_inline)) static void q4k_sc_min(const u8 *sc, u32 j, float *d_o, float *m_o, float d, float dmin) {
    u32 sc_u, mn_u;
    if (j < 4u) {
        sc_u = sc[j] & 63u;
        mn_u = sc[j + 4u] & 63u;
    } else {
        sc_u = (sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u);
        mn_u = (sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u);
    }
    *d_o = d * (float)sc_u;
    *m_o = dmin * (float)mn_u;
}

extern "C" __attribute__((global)) void gemv_q4_k(const u8 *packed, const float *x, float *y,
                                                   u32 out_rows, u32 in_cols) {
    __attribute__((shared)) float lsum_q4[2][32];
    u32 lid = __builtin_amdgcn_workitem_id_x();
    u32 w = lid >> 5u;
    u32 lane = lid & 31u;
    u32 l16 = lane & 15u;
    u32 half = lane >> 4u;
    u32 n = __builtin_amdgcn_workgroup_id_x() * 2u + w;
    u32 bpr = in_cols >> 8u;
    float acc = 0.0f;
    if (n < out_rows) {
        const u8 *row_w = packed + (u64)n * (u64)bpr * 144u;
        for (u32 sb = 0u; sb < bpr; ++sb) {
            const u8 *blk = row_w + (u64)sb * 144u;
            float d = fp16_to_f32(load_u16_u(blk));
            float dmin = fp16_to_f32(load_u16_u(blk + 2u));
            const u8 *sc = blk + 4u;
            const u8 *qs = blk + 16u;
            const float *xp = x + sb * 256u;
            u32 p0 = half * 2u, p1 = p0 + 1u;
            float d0, m0, d1, m1, d2, m2, d3, m3;
            q4k_sc_min(sc, p0 * 2u,      &d0, &m0, d, dmin);
            q4k_sc_min(sc, p0 * 2u + 1u, &d1, &m1, d, dmin);
            q4k_sc_min(sc, p1 * 2u,      &d2, &m2, d, dmin);
            q4k_sc_min(sc, p1 * 2u + 1u, &d3, &m3, d, dmin);
            u32 q0a = qs[p0 * 32u + l16], q0b = qs[p0 * 32u + 16u + l16];
            u32 q1a = qs[p1 * 32u + l16], q1b = qs[p1 * 32u + 16u + l16];
            u32 kb0 = p0 * 64u + l16, kb1 = p1 * 64u + l16;
            acc += (d0 * (float)(q0a & 15u) - m0) * xp[kb0];
            acc += (d0 * (float)(q0b & 15u) - m0) * xp[kb0 + 16u];
            acc += (d1 * (float)(q0a >> 4u)  - m1) * xp[kb0 + 32u];
            acc += (d1 * (float)(q0b >> 4u)  - m1) * xp[kb0 + 48u];
            acc += (d2 * (float)(q1a & 15u) - m2) * xp[kb1];
            acc += (d2 * (float)(q1b & 15u) - m2) * xp[kb1 + 16u];
            acc += (d3 * (float)(q1a >> 4u)  - m3) * xp[kb1 + 32u];
            acc += (d3 * (float)(q1b >> 4u)  - m3) * xp[kb1 + 48u];
        }
    }
    lsum_q4[w][lane] = acc;
    __builtin_amdgcn_s_barrier();
    if (lane == 0u && n < out_rows) {
        float s = 0.0f;
        for (u32 i = 0u; i < 32u; ++i) s += lsum_q4[w][i];
        y[n] = s;
    }
}
'''

OPENCL_KERNEL_SRC = r'''
static inline float fp16_to_f32(ushort h) {
    uint s = ((uint)h & 0x8000u) << 16u;
    uint e = ((uint)h >> 10u) & 0x1Fu;
    uint m = (uint)h & 0x03FFu;
    uint bits;
    if (e == 0u) {
        if (m == 0u) bits = s;
        else {
            int sh = 1;
            while ((m & 0x0400u) == 0u) { m <<= 1u; ++sh; }
            m &= 0x03FFu;
            bits = s | ((uint)(127 - 15 - sh + 1) << 23u) | (m << 13u);
        }
    } else if (e == 31u) {
        bits = s | 0x7F800000u | (m ? (0x00400000u | (m << 13u)) : 0u);
    } else {
        bits = s | ((e + 112u) << 23u) | (m << 13u);
    }
    return as_float(bits);
}
static inline ushort load_u16_u(__global const uchar *p) {
    return (ushort)((uint)p[0] | ((uint)p[1] << 8u));
}
static inline uint prng_u32(uint x) {
    x ^= x << 13u;
    x ^= x >> 17u;
    x ^= x << 5u;
    return x;
}
__kernel void fill_prng_u32(__global uint *out, uint n, uint seed) {
    uint i = get_global_id(0);
    uint stride = get_global_size(0);
    for (; i < n; i += stride) {
        uint v = prng_u32(i * 747796405u + seed + 2891336453u);
        v = prng_u32(v ^ (i * 277803737u));
        out[i] = v;
    }
}
__kernel void bw_copy_u4(__global uint *dst, __global const uint *src, uint n_u32) {
    uint i = get_global_id(0) * 4u;
    uint stride = get_global_size(0) * 4u;
    for (; i + 3u < n_u32; i += stride) {
        dst[i] = src[i];
        dst[i + 1u] = src[i + 1u];
        dst[i + 2u] = src[i + 2u];
        dst[i + 3u] = src[i + 3u];
    }
}
__kernel void bw_read_sink(__global const uint *src, __global uint *sink, uint n_u32) {
    uint tid = get_global_id(0);
    uint stride = get_global_size(0);
    uint a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
    for (uint i = tid * 4u; i + 3u < n_u32; i += stride * 4u) {
        a0 ^= src[i];
        a1 ^= src[i + 1u];
        a2 ^= src[i + 2u];
        a3 ^= src[i + 3u];
    }
    uint acc = a0 ^ a1 ^ a2 ^ a3;
    if (tid == 0u && acc == 0xCAFEBABEu) sink[0] = acc;
}
__kernel void bw_triad_f32(__global float *dst, __global const float *a, __global const float *b, float s, uint n) {
    uint i = get_global_id(0) * 4u;
    uint stride = get_global_size(0) * 4u;
    for (; i + 3u < n; i += stride) {
        dst[i]      = a[i]      + s * b[i];
        dst[i + 1u] = a[i + 1u] + s * b[i + 1u];
        dst[i + 2u] = a[i + 2u] + s * b[i + 2u];
        dst[i + 3u] = a[i + 3u] + s * b[i + 3u];
    }
}
__kernel void gemv_q8_0(__global const uchar *packed, __global const float *x, __global float *y,
                        uint out_rows, uint in_cols) {
    __local float lsum[2][32];
    uint lid = get_local_id(0);
    uint w = lid >> 5u;
    uint lane = lid & 31u;
    uint n = get_group_id(0) * 2u + w;
    uint bpr = in_cols >> 5u;
    float acc = 0.0f;
    if (n < out_rows) {
        __global const uchar *row_w = packed + (ulong)n * (ulong)bpr * 34u;
        for (uint sb = 0u; sb < bpr; ++sb) {
            __global const uchar *blk = row_w + (ulong)sb * 34u;
            float d = fp16_to_f32(load_u16_u(blk));
            char q = (char)blk[2u + lane];
            acc += (d * (float)q) * x[sb * 32u + lane];
        }
    }
    lsum[w][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u && n < out_rows) {
        float s = 0.0f;
        for (uint i = 0u; i < 32u; ++i) s += lsum[w][i];
        y[n] = s;
    }
}
static inline void q4k_sc_min(__global const uchar *sc, uint j, float *d_o, float *m_o, float d, float dmin) {
    uint sc_u, mn_u;
    if (j < 4u) {
        sc_u = sc[j] & 63u;
        mn_u = sc[j + 4u] & 63u;
    } else {
        sc_u = (sc[j + 4u] & 15u) | ((sc[j - 4u] >> 6u) << 4u);
        mn_u = (sc[j + 4u] >> 4u) | ((sc[j] >> 6u) << 4u);
    }
    *d_o = d * (float)sc_u;
    *m_o = dmin * (float)mn_u;
}
__kernel void gemv_q4_k(__global const uchar *packed, __global const float *x, __global float *y,
                        uint out_rows, uint in_cols) {
    __local float lsum[2][32];
    uint lid = get_local_id(0);
    uint w = lid >> 5u;
    uint lane = lid & 31u;
    uint l16 = lane & 15u;
    uint half_ = lane >> 4u;
    uint n = get_group_id(0) * 2u + w;
    uint bpr = in_cols >> 8u;
    float acc = 0.0f;
    if (n < out_rows) {
        __global const uchar *row_w = packed + (ulong)n * (ulong)bpr * 144u;
        for (uint sb = 0u; sb < bpr; ++sb) {
            __global const uchar *blk = row_w + (ulong)sb * 144u;
            float d = fp16_to_f32(load_u16_u(blk));
            float dmin = fp16_to_f32(load_u16_u(blk + 2u));
            __global const uchar *sc = blk + 4u;
            __global const uchar *qs = blk + 16u;
            __global const float *xp = x + sb * 256u;
            uint p0 = half_ * 2u, p1 = p0 + 1u;
            float d0, m0, d1, m1, d2, m2, d3, m3;
            q4k_sc_min(sc, p0 * 2u,      &d0, &m0, d, dmin);
            q4k_sc_min(sc, p0 * 2u + 1u, &d1, &m1, d, dmin);
            q4k_sc_min(sc, p1 * 2u,      &d2, &m2, d, dmin);
            q4k_sc_min(sc, p1 * 2u + 1u, &d3, &m3, d, dmin);
            uint q0a = qs[p0 * 32u + l16], q0b = qs[p0 * 32u + 16u + l16];
            uint q1a = qs[p1 * 32u + l16], q1b = qs[p1 * 32u + 16u + l16];
            uint kb0 = p0 * 64u + l16, kb1 = p1 * 64u + l16;
            acc += (d0 * (float)(q0a & 15u) - m0) * xp[kb0];
            acc += (d0 * (float)(q0b & 15u) - m0) * xp[kb0 + 16u];
            acc += (d1 * (float)(q0a >> 4u)  - m1) * xp[kb0 + 32u];
            acc += (d1 * (float)(q0b >> 4u)  - m1) * xp[kb0 + 48u];
            acc += (d2 * (float)(q1a & 15u) - m2) * xp[kb1];
            acc += (d2 * (float)(q1b & 15u) - m2) * xp[kb1 + 16u];
            acc += (d3 * (float)(q1a >> 4u)  - m3) * xp[kb1 + 32u];
            acc += (d3 * (float)(q1b >> 4u)  - m3) * xp[kb1 + 48u];
        }
    }
    lsum[w][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lane == 0u && n < out_rows) {
        float s = 0.0f;
        for (uint i = 0u; i < 32u; ++i) s += lsum[w][i];
        y[n] = s;
    }
}
'''


def make_q8_0_data(rows, cols, seed=42):
    rng = np.random.default_rng(seed)
    bpr = cols // 32
    raw = bytearray(rows * bpr * 34)
    scales = rng.uniform(0.01, 0.05, size=(rows, bpr)).astype(np.float16)
    qs = rng.integers(-64, 64, size=(rows, bpr, 32), dtype=np.int8)
    arr = np.frombuffer(raw, dtype=np.uint8).reshape(rows, bpr, 34)
    arr[:, :, :2] = scales.view(np.uint8).reshape(rows, bpr, 2)
    arr[:, :, 2:] = qs.view(np.uint8)
    x = rng.uniform(-1.0, 1.0, size=cols).astype(np.float32)
    ref = np.sum(scales.astype(np.float32)[:, :, None] * qs.astype(np.float32) * x.reshape(1, bpr, 32), axis=(1, 2))
    return bytes(raw), x, ref.astype(np.float32)


def make_q4_k_data(rows, cols, seed=123):
    rng = np.random.default_rng(seed)
    bpr = cols // 256
    buf = np.zeros((rows, bpr, 144), dtype=np.uint8)
    d = rng.uniform(0.005, 0.02, size=(rows, bpr)).astype(np.float16)
    dmin = rng.uniform(0.001, 0.005, size=(rows, bpr)).astype(np.float16)
    sc = rng.integers(0, 64, size=(rows, bpr, 12), dtype=np.uint8)
    qs = rng.integers(0, 256, size=(rows, bpr, 128), dtype=np.uint8)
    buf[:, :, 0:2] = d.view(np.uint8).reshape(rows, bpr, 2)
    buf[:, :, 2:4] = dmin.view(np.uint8).reshape(rows, bpr, 2)
    buf[:, :, 4:16] = sc
    buf[:, :, 16:144] = qs
    x = rng.uniform(-1.0, 1.0, size=cols).astype(np.float32)
    # Reference for first 16 rows (fast!)
    check_n = min(rows, 16)
    ref = np.zeros(check_n, dtype=np.float32)
    df = d.astype(np.float32); dmf = dmin.astype(np.float32)
    for r in range(check_n):
        acc = 0.0
        for sb in range(bpr):
            s = sc[r, sb]
            q = qs[r, sb]
            xp = x[sb * 256:(sb + 1) * 256]
            for p in range(4):
                j0, j1 = 2 * p, 2 * p + 1
                def sm(j):
                    if j < 4: return s[j] & 63, s[j + 4] & 63
                    return (s[j + 4] & 15) | ((s[j - 4] >> 6) << 4), (s[j + 4] >> 4) | ((s[j] >> 6) << 4)
                sc0, m0 = sm(j0); sc1, m1 = sm(j1)
                qb = q[p * 32:(p + 1) * 32]
                lo = (qb & 15).astype(np.float32)
                hi = (qb >> 4).astype(np.float32)
                acc += float(np.sum((df[r, sb] * sc0 * lo - dmf[r, sb] * m0) * xp[p * 64:p * 64 + 32]))
                acc += float(np.sum((df[r, sb] * sc1 * hi - dmf[r, sb] * m1) * xp[p * 64 + 32:p * 64 + 64]))
        ref[r] = acc
    return buf.tobytes(), x, ref


def err_metrics(got, ref):
    g = np.asarray(got[:len(ref)], dtype=np.float64)
    r = np.asarray(ref, dtype=np.float64)
    diff = g - r
    den = float(np.linalg.norm(r))
    rl2 = float(np.linalg.norm(diff) / den) if den > 0 else float(np.linalg.norm(diff))
    return {"rel_L2": rl2, "max_abs": float(np.max(np.abs(diff)))}


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


# ----------------------------- HIP 7.0 Benchmark -----------------------------
def run_hip_bench():
    comgr = ComgrCompiler()
    hsaco, spills = comgr.compile_hip(HIP_KERNEL_CLEAN)
    hip = ctypes.WinDLL("amdhip64_7.dll")
    rv = ctypes.c_int(0); dv = ctypes.c_int(0)
    hip.hipRuntimeGetVersion(ctypes.byref(rv))
    hip.hipDriverGetVersion(ctypes.byref(dv))
    hip6_ver = None
    try:
        h6 = ctypes.WinDLL("amdhip64_6.dll")
        v6 = ctypes.c_int(0)
        h6.hipRuntimeGetVersion(ctypes.byref(v6))
        hip6_ver = v6.value
    except Exception:
        pass
    assert hip.hipSetDevice(0) == 0
    dev_name = ctypes.create_string_buffer(256)
    hip.hipDeviceGetName(dev_name, 256, 0)

    mod = ctypes.c_void_p(0)
    assert hip.hipModuleLoadData(ctypes.byref(mod), hsaco) == 0
    funcs = {}
    for k in ("fill_prng_u32", "bw_copy_u4", "bw_read_sink", "bw_triad_f32", "gemv_q8_0", "gemv_q4_k"):
        fn = ctypes.c_void_p(0)
        assert hip.hipModuleGetFunction(ctypes.byref(fn), mod, k.encode()) == 0
        funcs[k] = fn

    def launch(fn, gx, bx, args):
        cargs = []
        ptrs = []
        for a in args:
            cargs.append(a)
        params = (ctypes.c_void_p * len(cargs))(*(ctypes.addressof(a) for a in cargs))
        rc = hip.hipModuleLaunchKernel(fn, gx, 1, 1, bx, 1, 1, 0, None, params, None)
        assert rc == 0, f"hipModuleLaunchKernel rc={rc}"

    def ev_time_ms(fn_call, warmup=3, reps=15):
        e0 = ctypes.c_void_p(0); e1 = ctypes.c_void_p(0)
        assert hip.hipEventCreate(ctypes.byref(e0), 0) == 0
        assert hip.hipEventCreate(ctypes.byref(e1), 0) == 0
        for _ in range(warmup):
            fn_call()
        assert hip.hipDeviceSynchronize() == 0
        ts = []
        for _ in range(reps):
            hip.hipEventRecord(e0, None)
            fn_call()
            hip.hipEventRecord(e1, None)
            hip.hipEventSynchronize(e1)
            ms = ctypes.c_float(0.0)
            hip.hipEventElapsedTime(ctypes.byref(ms), e0, e1)
            ts.append(float(ms.value))
        hip.hipEventDestroy(e0); hip.hipEventDestroy(e1)
        return median(ts), min(ts), max(ts)

    def malloc_d(nbytes):
        p = ctypes.c_void_p(0)
        assert hip.hipMalloc(ctypes.byref(p), ctypes.c_size_t(nbytes)) == 0
        return p

    res = {
        "runtime": "amdhip64_7.dll",
        "hip_runtime_version": rv.value,
        "hip_driver_version": dv.value,
        "amdhip64_6_version": hip6_ver,
        "comgr_version": comgr.version,
        "device": dev_name.value.decode(errors="replace"),
        "spill_audit": spills,
        "vram_bw": {},
        "pcie_bw": {},
        "gemv": {},
    }

    # 1. Sustained VRAM BW (incompressible PRNG, <= 384 MiB total on RX 9060 XT!)
    for mb in (128, 192):  # 2 buffers = 256 MiB, 384 MiB (safe <= 512 MiB!)
        nb = mb * 1024 * 1024
        n_u32 = nb // 4
        d_a = malloc_d(nb)
        d_b = malloc_d(nb)
        d_sink = malloc_d(64)
        launch(funcs["fill_prng_u32"], 2048, 256, [ctypes.c_void_p(d_a.value), ctypes.c_uint32(n_u32), ctypes.c_uint32(1337)])
        assert hip.hipDeviceSynchronize() == 0
        med, mn, mx = ev_time_ms(
            lambda: launch(funcs["bw_copy_u4"], 2048, 256, [ctypes.c_void_p(d_b.value), ctypes.c_void_p(d_a.value), ctypes.c_uint32(n_u32)]),
            warmup=3, reps=15
        )
        copy_gbs = (2.0 * nb) / (med / 1000.0) / 1e9
        med_r, _, _ = ev_time_ms(
            lambda: launch(funcs["bw_read_sink"], 2048, 256, [ctypes.c_void_p(d_a.value), ctypes.c_void_p(d_sink.value), ctypes.c_uint32(n_u32)]),
            warmup=3, reps=15
        )
        read_gbs = nb / (med_r / 1000.0) / 1e9
        res["vram_bw"][f"{mb}MiB"] = {
            "copy_ms_med": round(med, 4), "copy_ms_min": round(mn, 4), "copy_GBps": round(copy_gbs, 2),
            "read_ms_med": round(med_r, 4), "read_GBps": round(read_gbs, 2),
        }
        # triad at 128 MiB only (3 * 128 = 384 MiB <= 512 MiB!)
        if mb == 128:
            d_c = malloc_d(nb)
            launch(funcs["fill_prng_u32"], 2048, 256, [ctypes.c_void_p(d_b.value), ctypes.c_uint32(n_u32), ctypes.c_uint32(4242)])
            assert hip.hipDeviceSynchronize() == 0
            med_t, mn_t, _ = ev_time_ms(
                lambda: launch(funcs["bw_triad_f32"], 2048, 256,
                               [ctypes.c_void_p(d_c.value), ctypes.c_void_p(d_a.value), ctypes.c_void_p(d_b.value),
                                ctypes.c_float(1.5), ctypes.c_uint32(n_u32)]),
                warmup=3, reps=15
            )
            res["vram_bw"]["128MiB"]["triad_ms_med"] = round(med_t, 4)
            res["vram_bw"]["128MiB"]["triad_GBps"] = round((3.0 * nb) / (med_t / 1000.0) / 1e9, 2)
            # Also hipMemcpyDtoD
            med_d2d, _, _ = ev_time_ms(lambda: hip.hipMemcpy(d_b, d_a, ctypes.c_size_t(nb), 3), warmup=2, reps=10)
            res["vram_bw"]["128MiB"]["dtod_ms_med"] = round(med_d2d, 4)
            res["vram_bw"]["128MiB"]["dtod_GBps"] = round((2.0 * nb) / (med_d2d / 1000.0) / 1e9, 2)
            hip.hipFree(d_c)
        hip.hipFree(d_sink); hip.hipFree(d_b); hip.hipFree(d_a)

    # 2. PCIe H2D / D2H (pinned hipHostMalloc vs pageable) — test BOTH 64 MiB and 128 MiB device alloc!
    # Tests whether AMD <128 MiB allocation cliff (Wave E) also affects HIP 7.0 H2D/D2H!
    for buf_mb in (64, 128):
        max_pcie = 64 * 1024 * 1024
        d_p = malloc_d(buf_mb * 1024 * 1024)
        h_pin = ctypes.c_void_p(0)
        assert hip.hipHostMalloc(ctypes.byref(h_pin), ctypes.c_size_t(max_pcie), 0) == 0
        h_page = (ctypes.c_char * max_pcie)()
        tag = "" if buf_mb == 64 else "_dbuf128m"
        sizes_p = (4096, 65536, 1024 * 1024, 16 * 1024 * 1024, 64 * 1024 * 1024) if buf_mb == 64 else (1024 * 1024, 16 * 1024 * 1024, 64 * 1024 * 1024)
        for sz in sizes_p:
            reps = 40 if sz <= 1024 * 1024 else 12
            for mode, hptr in (("pinned", h_pin), ("pageable", h_page)):
                t_h2d = []
                t_d2h = []
                hip.hipMemcpy(d_p, hptr, ctypes.c_size_t(sz), 1)
                hip.hipMemcpy(hptr, d_p, ctypes.c_size_t(sz), 2)
                hip.hipDeviceSynchronize()
                for _ in range(reps):
                    a = time.perf_counter()
                    hip.hipMemcpy(d_p, hptr, ctypes.c_size_t(sz), 1)
                    t_h2d.append((time.perf_counter() - a) * 1000.0)
                    b = time.perf_counter()
                    hip.hipMemcpy(hptr, d_p, ctypes.c_size_t(sz), 2)
                    t_d2h.append((time.perf_counter() - b) * 1000.0)
                mh, md = median(t_h2d), median(t_d2h)
                res["pcie_bw"][f"{mode}_{sz}{tag}"] = {
                    "bytes": sz, "dev_buf_mib": buf_mb,
                    "h2d_ms": round(mh, 4), "h2d_GBps": round(sz / (mh / 1000.0) / 1e9, 3),
                    "d2h_ms": round(md, 4), "d2h_GBps": round(sz / (md / 1000.0) / 1e9, 3),
                }
        hip.hipHostFree(h_pin); hip.hipFree(d_p)

    # 3. Real Q8_0 and Q4_K GEMV (padded inside >=128 MiB buffer for fair VRAM residency!)
    # Shape: (12288, 4096) like Qwen3-8B FFN, and (4096, 4096)
    arena_bytes = 128 * 1024 * 1024
    d_arena = malloc_d(arena_bytes)
    for tag, rows, cols in (("4096x4096", 4096, 4096), ("12288x4096", 12288, 4096)):
        # Q8_0
        raw_q8, x_q8, ref_q8 = make_q8_0_data(rows, cols)
        assert len(raw_q8) <= arena_bytes
        hip.hipMemcpy(d_arena, raw_q8, ctypes.c_size_t(len(raw_q8)), 1)
        d_x = malloc_d(cols * 4); d_y = malloc_d(rows * 4)
        hip.hipMemcpy(d_x, ctypes.c_void_p(x_q8.ctypes.data), ctypes.c_size_t(cols * 4), 1)
        gx = (rows + 1) // 2
        ms, mn, mx = ev_time_ms(
            lambda: launch(funcs["gemv_q8_0"], gx, 64,
                           [ctypes.c_void_p(d_arena.value), ctypes.c_void_p(d_x.value), ctypes.c_void_p(d_y.value),
                            ctypes.c_uint32(rows), ctypes.c_uint32(cols)]),
            warmup=5, reps=30
        )
        out_y = np.empty(rows, dtype=np.float32)
        hip.hipMemcpy(ctypes.c_void_p(out_y.ctypes.data), d_y, ctypes.c_size_t(rows * 4), 2)
        eff_gbs = (len(raw_q8) + cols * 4 + rows * 4) / (ms / 1000.0) / 1e9
        res["gemv"][f"Q8_0_{tag}"] = {
            "bytes": len(raw_q8), "ms_med": round(ms, 4), "ms_min": round(mn, 4),
            "GBps": round(eff_gbs, 2), **err_metrics(out_y, ref_q8)
        }
        hip.hipFree(d_x); hip.hipFree(d_y)

        # Q4_K
        raw_q4, x_q4, ref_q4 = make_q4_k_data(rows, cols)
        assert len(raw_q4) <= arena_bytes
        hip.hipMemcpy(d_arena, raw_q4, ctypes.c_size_t(len(raw_q4)), 1)
        d_x = malloc_d(cols * 4); d_y = malloc_d(rows * 4)
        hip.hipMemcpy(d_x, ctypes.c_void_p(x_q4.ctypes.data), ctypes.c_size_t(cols * 4), 1)
        ms, mn, mx = ev_time_ms(
            lambda: launch(funcs["gemv_q4_k"], gx, 64,
                           [ctypes.c_void_p(d_arena.value), ctypes.c_void_p(d_x.value), ctypes.c_void_p(d_y.value),
                            ctypes.c_uint32(rows), ctypes.c_uint32(cols)]),
            warmup=5, reps=30
        )
        out_y = np.empty(rows, dtype=np.float32)
        hip.hipMemcpy(ctypes.c_void_p(out_y.ctypes.data), d_y, ctypes.c_size_t(rows * 4), 2)
        eff_gbs = (len(raw_q4) + cols * 4 + rows * 4) / (ms / 1000.0) / 1e9
        res["gemv"][f"Q4_K_{tag}"] = {
            "bytes": len(raw_q4), "ms_med": round(ms, 4), "ms_min": round(mn, 4),
            "GBps": round(eff_gbs, 2), **err_metrics(out_y, ref_q4)
        }
        hip.hipFree(d_x); hip.hipFree(d_y)

    hip.hipFree(d_arena)
    hip.hipModuleUnload(mod)
    return res


# ----------------------------- OpenCL PAL 3661.0 Benchmark -----------------------------
def run_opencl_bench(vendor_match="AMD", label="AMD_OpenCL_PAL", is_amd=True):
    cl = ctypes.WinDLL("OpenCL.dll")
    # Minimal ctypes prototypes
    cl_platform_id = ctypes.c_void_p
    cl_device_id = ctypes.c_void_p
    cl_context = ctypes.c_void_p
    cl_command_queue = ctypes.c_void_p
    cl_mem = ctypes.c_void_p
    cl_program = ctypes.c_void_p
    cl_kernel = ctypes.c_void_p
    cl_event = ctypes.c_void_p

    cl.clGetPlatformIDs.argtypes = [ctypes.c_uint32, ctypes.POINTER(cl_platform_id), ctypes.POINTER(ctypes.c_uint32)]
    cl.clGetDeviceIDs.argtypes = [cl_platform_id, ctypes.c_uint64, ctypes.c_uint32, ctypes.POINTER(cl_device_id), ctypes.POINTER(ctypes.c_uint32)]
    cl.clGetDeviceInfo.argtypes = [cl_device_id, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    cl.clCreateContext.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(cl_device_id), ctypes.c_void_p, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    cl.clCreateContext.restype = cl_context
    cl.clCreateCommandQueue.argtypes = [cl_context, cl_device_id, ctypes.c_uint64, ctypes.POINTER(ctypes.c_int32)]
    cl.clCreateCommandQueue.restype = cl_command_queue
    cl.clCreateBuffer.argtypes = [cl_context, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_int32)]
    cl.clCreateBuffer.restype = cl_mem
    cl.clCreateProgramWithSource.argtypes = [cl_context, ctypes.c_uint32, ctypes.POINTER(ctypes.c_char_p), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_int32)]
    cl.clCreateProgramWithSource.restype = cl_program
    cl.clBuildProgram.argtypes = [cl_program, ctypes.c_uint32, ctypes.POINTER(cl_device_id), ctypes.c_char_p, ctypes.c_void_p, ctypes.c_void_p]
    cl.clGetProgramBuildInfo.argtypes = [cl_program, cl_device_id, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    cl.clCreateKernel.argtypes = [cl_program, ctypes.c_char_p, ctypes.POINTER(ctypes.c_int32)]
    cl.clCreateKernel.restype = cl_kernel
    cl.clGetKernelWorkGroupInfo.argtypes = [cl_kernel, cl_device_id, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    cl.clSetKernelArg.argtypes = [cl_kernel, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p]
    cl.clEnqueueNDRangeKernel.argtypes = [cl_command_queue, cl_kernel, ctypes.c_uint32, ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), ctypes.POINTER(ctypes.c_size_t), ctypes.c_uint32, ctypes.POINTER(cl_event), ctypes.POINTER(cl_event)]
    cl.clEnqueueWriteBuffer.argtypes = [cl_command_queue, cl_mem, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(cl_event), ctypes.POINTER(cl_event)]
    cl.clEnqueueReadBuffer.argtypes = [cl_command_queue, cl_mem, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(cl_event), ctypes.POINTER(cl_event)]
    cl.clEnqueueCopyBuffer.argtypes = [cl_command_queue, cl_mem, cl_mem, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(cl_event), ctypes.POINTER(cl_event)]
    cl.clEnqueueMapBuffer.argtypes = [cl_command_queue, cl_mem, ctypes.c_uint32, ctypes.c_uint64, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_uint32, ctypes.POINTER(cl_event), ctypes.POINTER(cl_event), ctypes.POINTER(ctypes.c_int32)]
    cl.clEnqueueMapBuffer.restype = ctypes.c_void_p
    cl.clEnqueueUnmapMemObject.argtypes = [cl_command_queue, cl_mem, ctypes.c_void_p, ctypes.c_uint32, ctypes.POINTER(cl_event), ctypes.POINTER(cl_event)]
    cl.clGetEventProfilingInfo.argtypes = [cl_event, ctypes.c_uint32, ctypes.c_size_t, ctypes.c_void_p, ctypes.POINTER(ctypes.c_size_t)]
    cl.clWaitForEvents.argtypes = [ctypes.c_uint32, ctypes.POINTER(cl_event)]
    cl.clReleaseEvent.argtypes = [cl_event]
    cl.clFinish.argtypes = [cl_command_queue]
    cl.clReleaseMemObject.argtypes = [cl_mem]
    cl.clReleaseKernel.argtypes = [cl_kernel]
    cl.clReleaseProgram.argtypes = [cl_program]
    cl.clReleaseCommandQueue.argtypes = [cl_command_queue]
    cl.clReleaseContext.argtypes = [cl_context]

    np_plat = ctypes.c_uint32(0)
    cl.clGetPlatformIDs(0, None, ctypes.byref(np_plat))
    plats = (cl_platform_id * np_plat.value)()
    cl.clGetPlatformIDs(np_plat.value, plats, None)
    chosen_dev = None
    chosen_name = ""
    chosen_drv = ""
    for p in plats:
        nd = ctypes.c_uint32(0)
        if cl.clGetDeviceIDs(p, 4, 0, None, ctypes.byref(nd)) != 0 or not nd.value:
            continue
        devs = (cl_device_id * nd.value)()
        cl.clGetDeviceIDs(p, 4, nd.value, devs, None)
        for d in devs:
            nb = ctypes.create_string_buffer(256)
            db = ctypes.create_string_buffer(256)
            cl.clGetDeviceInfo(d, 0x102B, 256, nb, None)
            cl.clGetDeviceInfo(d, 0x102D, 256, db, None)
            nm = nb.value.decode(errors="replace")
            if vendor_match.lower() in nm.lower():
                chosen_dev = d
                chosen_name = nm
                chosen_drv = db.value.decode(errors="replace")
                break
        if chosen_dev:
            break
    if not chosen_dev:
        return {"error": f"device matching {vendor_match} not found"}

    err = ctypes.c_int32(0)
    ctx = cl.clCreateContext(None, 1, ctypes.byref(cl_device_id(chosen_dev)), None, None, ctypes.byref(err))
    assert err.value == 0 and ctx
    q = cl.clCreateCommandQueue(ctx, chosen_dev, 2, ctypes.byref(err))  # CL_QUEUE_PROFILING_ENABLE = 2
    assert err.value == 0 and q

    src_b = OPENCL_KERNEL_SRC.encode("utf-8")
    sp = ctypes.c_char_p(src_b)
    sl = ctypes.c_size_t(len(src_b))
    prog = cl.clCreateProgramWithSource(ctx, 1, ctypes.byref(sp), ctypes.byref(sl), ctypes.byref(err))
    assert err.value == 0 and prog
    brc = cl.clBuildProgram(prog, 1, ctypes.byref(cl_device_id(chosen_dev)), b"-cl-std=CL1.2", None, None)
    if brc != 0:
        log = ctypes.create_string_buffer(8192)
        cl.clGetProgramBuildInfo(prog, chosen_dev, 0x1183, 8192, log, None)
        raise RuntimeError(f"OpenCL build failed ({brc}): {log.value.decode(errors='replace')}")

    kerns = {}
    kern_info = {}
    for k in ("fill_prng_u32", "bw_copy_u4", "bw_read_sink", "bw_triad_f32", "gemv_q8_0", "gemv_q4_k"):
        kn = cl.clCreateKernel(prog, k.encode(), ctypes.byref(err))
        assert err.value == 0 and kn
        kerns[k] = kn
        priv = ctypes.c_uint64(0); loc = ctypes.c_uint64(0)
        cl.clGetKernelWorkGroupInfo(kn, chosen_dev, 0x11B2, 8, ctypes.byref(priv), None)  # PRIVATE_MEM_SIZE
        cl.clGetKernelWorkGroupInfo(kn, chosen_dev, 0x11B1, 8, ctypes.byref(loc), None)   # LOCAL_MEM_SIZE
        kern_info[k] = {"private_mem_bytes": priv.value, "local_mem_bytes": loc.value}

    def nd_time_ms(kn, g, l, args, warmup=3, reps=15):
        for i, val in enumerate(args):
            rc = cl.clSetKernelArg(kn, i, ctypes.sizeof(val), ctypes.byref(val))
            assert rc == 0, f"setarg {i} rc={rc}"
        ga = (ctypes.c_size_t * 1)(g)
        la = (ctypes.c_size_t * 1)(l)
        for _ in range(warmup):
            rc = cl.clEnqueueNDRangeKernel(q, kn, 1, None, ga, la, 0, None, None)
            assert rc == 0, f"enqueue rc={rc}"
        cl.clFinish(q)
        ts = []
        for _ in range(reps):
            ev = cl_event(None)
            rc = cl.clEnqueueNDRangeKernel(q, kn, 1, None, ga, la, 0, None, ctypes.byref(ev))
            assert rc == 0
            cl.clWaitForEvents(1, ctypes.byref(ev))
            t0 = ctypes.c_uint64(0); t1 = ctypes.c_uint64(0)
            cl.clGetEventProfilingInfo(ev, 0x1282, 8, ctypes.byref(t0), None)  # START
            cl.clGetEventProfilingInfo(ev, 0x1283, 8, ctypes.byref(t1), None)  # END
            cl.clReleaseEvent(ev)
            ts.append((t1.value - t0.value) / 1e6)
        return median(ts), min(ts), max(ts)

    res = {
        "label": label,
        "runtime": f"OpenCL ({chosen_drv})",
        "device": chosen_name,
        "driver_version": chosen_drv,
        "kernel_mem_info": kern_info,
        "vram_bw": {},
        "pcie_bw": {},
        "gemv": {},
    }

    # 1. Sustained VRAM BW (skip giant copy if only measuring Intel PCIe, or do 128 MiB on both!)
    sizes = (128, 192) if is_amd else (128,)
    for mb in sizes:
        nb = mb * 1024 * 1024
        n_u32 = nb // 4
        b_a = cl.clCreateBuffer(ctx, 1, nb, None, ctypes.byref(err)); assert err.value == 0
        b_b = cl.clCreateBuffer(ctx, 1, nb, None, ctypes.byref(err)); assert err.value == 0
        b_sink = cl.clCreateBuffer(ctx, 1, 64, None, ctypes.byref(err)); assert err.value == 0
        nd_time_ms(kerns["fill_prng_u32"], 2048 * 256, 256, [cl_mem(b_a), ctypes.c_uint32(n_u32), ctypes.c_uint32(1337)], warmup=0, reps=1)
        med, mn, _ = nd_time_ms(kerns["bw_copy_u4"], 2048 * 256, 256, [cl_mem(b_b), cl_mem(b_a), ctypes.c_uint32(n_u32)])
        med_r, _, _ = nd_time_ms(kerns["bw_read_sink"], 2048 * 256, 256, [cl_mem(b_a), cl_mem(b_sink), ctypes.c_uint32(n_u32)])
        res["vram_bw"][f"{mb}MiB"] = {
            "copy_ms_med": round(med, 4), "copy_ms_min": round(mn, 4),
            "copy_GBps": round((2.0 * nb) / (med / 1000.0) / 1e9, 2),
            "read_ms_med": round(med_r, 4),
            "read_GBps": round(nb / (med_r / 1000.0) / 1e9, 2),
        }
        if mb == 128:
            b_c = cl.clCreateBuffer(ctx, 1, nb, None, ctypes.byref(err)); assert err.value == 0
            nd_time_ms(kerns["fill_prng_u32"], 2048 * 256, 256, [cl_mem(b_b), ctypes.c_uint32(n_u32), ctypes.c_uint32(4242)], warmup=0, reps=1)
            med_t, _, _ = nd_time_ms(kerns["bw_triad_f32"], 2048 * 256, 256,
                                     [cl_mem(b_c), cl_mem(b_a), cl_mem(b_b), ctypes.c_float(1.5), ctypes.c_uint32(n_u32)])
            res["vram_bw"]["128MiB"]["triad_ms_med"] = round(med_t, 4)
            res["vram_bw"]["128MiB"]["triad_GBps"] = round((3.0 * nb) / (med_t / 1000.0) / 1e9, 2)
            # EnqueueCopyBuffer
            for _ in range(2):
                cl.clEnqueueCopyBuffer(q, b_a, b_b, 0, 0, nb, 0, None, None)
            cl.clFinish(q)
            ts = []
            for _ in range(10):
                ev = cl_event(None)
                cl.clEnqueueCopyBuffer(q, b_a, b_b, 0, 0, nb, 0, None, ctypes.byref(ev))
                cl.clWaitForEvents(1, ctypes.byref(ev))
                t0 = ctypes.c_uint64(0); t1 = ctypes.c_uint64(0)
                cl.clGetEventProfilingInfo(ev, 0x1282, 8, ctypes.byref(t0), None)
                cl.clGetEventProfilingInfo(ev, 0x1283, 8, ctypes.byref(t1), None)
                cl.clReleaseEvent(ev)
                ts.append((t1.value - t0.value) / 1e6)
            md_c = median(ts)
            res["vram_bw"]["128MiB"]["dtod_ms_med"] = round(md_c, 4)
            res["vram_bw"]["128MiB"]["dtod_GBps"] = round((2.0 * nb) / (md_c / 1000.0) / 1e9, 2)
            cl.clReleaseMemObject(b_c)
        cl.clReleaseMemObject(b_sink); cl.clReleaseMemObject(b_b); cl.clReleaseMemObject(b_a)

    # 2. PCIe H2D / D2H (pinned ALLOC_HOST_PTR vs pageable) — test BOTH 64 MiB and 128 MiB device alloc!
    for buf_mb in (64, 128):
        max_pcie = 64 * 1024 * 1024
        b_p = cl.clCreateBuffer(ctx, 1, buf_mb * 1024 * 1024, None, ctypes.byref(err)); assert err.value == 0
        b_pin = cl.clCreateBuffer(ctx, 1 | 16, max_pcie, None, ctypes.byref(err)); assert err.value == 0  # CL_MEM_ALLOC_HOST_PTR=16
        p_pin = cl.clEnqueueMapBuffer(q, b_pin, 1, 3, 0, max_pcie, 0, None, None, ctypes.byref(err))
        assert err.value == 0 and p_pin
        h_page = (ctypes.c_char * max_pcie)()
        tag = "" if buf_mb == 64 else "_dbuf128m"
        sizes_p = (4096, 65536, 1024 * 1024, 16 * 1024 * 1024, 64 * 1024 * 1024) if buf_mb == 64 else (1024 * 1024, 16 * 1024 * 1024, 64 * 1024 * 1024)
        for sz in sizes_p:
            reps = 40 if sz <= 1024 * 1024 else 12
            for mode, hptr in (("pinned", p_pin), ("pageable", h_page)):
                cl.clEnqueueWriteBuffer(q, b_p, 1, 0, sz, hptr, 0, None, None)
                cl.clEnqueueReadBuffer(q, b_p, 1, 0, sz, hptr, 0, None, None)
                t_h2d, t_d2h = [], []
                for _ in range(reps):
                    a = time.perf_counter()
                    cl.clEnqueueWriteBuffer(q, b_p, 1, 0, sz, hptr, 0, None, None)
                    t_h2d.append((time.perf_counter() - a) * 1000.0)
                    b = time.perf_counter()
                    cl.clEnqueueReadBuffer(q, b_p, 1, 0, sz, hptr, 0, None, None)
                    t_d2h.append((time.perf_counter() - b) * 1000.0)
                mh, md = median(t_h2d), median(t_d2h)
                res["pcie_bw"][f"{mode}_{sz}{tag}"] = {
                    "bytes": sz, "dev_buf_mib": buf_mb,
                    "h2d_ms": round(mh, 4), "h2d_GBps": round(sz / (mh / 1000.0) / 1e9, 3),
                    "d2h_ms": round(md, 4), "d2h_GBps": round(sz / (md / 1000.0) / 1e9, 3),
                }
        cl.clEnqueueUnmapMemObject(q, b_pin, p_pin, 0, None, None)
        cl.clReleaseMemObject(b_pin); cl.clReleaseMemObject(b_p)

    # 3. Real Q8_0 and Q4_K GEMV inside >=128 MiB arena (matches weight_arena fix!)
    if True:
        arena_bytes = 128 * 1024 * 1024
        b_arena = cl.clCreateBuffer(ctx, 4, arena_bytes, None, ctypes.byref(err))  # CL_MEM_READ_ONLY = 4
        assert err.value == 0
        for tag, rows, cols in (("4096x4096", 4096, 4096), ("12288x4096", 12288, 4096)):
            raw_q8, x_q8, ref_q8 = make_q8_0_data(rows, cols)
            cl.clEnqueueWriteBuffer(q, b_arena, 1, 0, len(raw_q8), raw_q8, 0, None, None)
            b_x = cl.clCreateBuffer(ctx, 4, cols * 4, None, ctypes.byref(err))
            b_y = cl.clCreateBuffer(ctx, 1, rows * 4, None, ctypes.byref(err))
            cl.clEnqueueWriteBuffer(q, b_x, 1, 0, cols * 4, ctypes.c_void_p(x_q8.ctypes.data), 0, None, None)
            g = ((rows + 1) // 2) * 64
            ms, mn, _ = nd_time_ms(kerns["gemv_q8_0"], g, 64,
                                   [cl_mem(b_arena), cl_mem(b_x), cl_mem(b_y), ctypes.c_uint32(rows), ctypes.c_uint32(cols)],
                                   warmup=5, reps=30)
            out_y = np.empty(rows, dtype=np.float32)
            cl.clEnqueueReadBuffer(q, b_y, 1, 0, rows * 4, ctypes.c_void_p(out_y.ctypes.data), 0, None, None)
            eff_gbs = (len(raw_q8) + cols * 4 + rows * 4) / (ms / 1000.0) / 1e9
            res["gemv"][f"Q8_0_{tag}"] = {
                "bytes": len(raw_q8), "ms_med": round(ms, 4), "ms_min": round(mn, 4),
                "GBps": round(eff_gbs, 2), **err_metrics(out_y, ref_q8)
            }
            cl.clReleaseMemObject(b_x); cl.clReleaseMemObject(b_y)

            raw_q4, x_q4, ref_q4 = make_q4_k_data(rows, cols)
            cl.clEnqueueWriteBuffer(q, b_arena, 1, 0, len(raw_q4), raw_q4, 0, None, None)
            b_x = cl.clCreateBuffer(ctx, 4, cols * 4, None, ctypes.byref(err))
            b_y = cl.clCreateBuffer(ctx, 1, rows * 4, None, ctypes.byref(err))
            cl.clEnqueueWriteBuffer(q, b_x, 1, 0, cols * 4, ctypes.c_void_p(x_q4.ctypes.data), 0, None, None)
            ms, mn, _ = nd_time_ms(kerns["gemv_q4_k"], g, 64,
                                   [cl_mem(b_arena), cl_mem(b_x), cl_mem(b_y), ctypes.c_uint32(rows), ctypes.c_uint32(cols)],
                                   warmup=5, reps=30)
            out_y = np.empty(rows, dtype=np.float32)
            cl.clEnqueueReadBuffer(q, b_y, 1, 0, rows * 4, ctypes.c_void_p(out_y.ctypes.data), 0, None, None)
            eff_gbs = (len(raw_q4) + cols * 4 + rows * 4) / (ms / 1000.0) / 1e9
            res["gemv"][f"Q4_K_{tag}"] = {
                "bytes": len(raw_q4), "ms_med": round(ms, 4), "ms_min": round(mn, 4),
                "GBps": round(eff_gbs, 2), **err_metrics(out_y, ref_q4)
            }
            cl.clReleaseMemObject(b_x); cl.clReleaseMemObject(b_y)
        cl.clReleaseMemObject(b_arena)

    for kn in kerns.values():
        cl.clReleaseKernel(kn)
    cl.clReleaseProgram(prog)
    cl.clReleaseCommandQueue(q)
    cl.clReleaseContext(ctx)
    return res


def main():
    print("=== Running AMD HIP 7.0.51384 (COMGR v3.0 gfx1200) ===")
    hip_res = run_hip_bench()
    print(json.dumps(hip_res, indent=2))
    print("\n=== Running AMD OpenCL PAL 3661.0 (wave32 LDS, >=128 MiB arena) ===")
    ocl_amd = run_opencl_bench("gfx1200", "AMD_OpenCL_PAL", is_amd=True)
    print(json.dumps(ocl_amd, indent=2))
    print("\n=== Running Intel Arc Pro B70 OpenCL (VRAM BW + PCIe H2D/D2H) ===")
    ocl_b70 = run_opencl_bench("Pro B70", "B70_OpenCL", is_amd=False)
    print(json.dumps(ocl_b70, indent=2))
    out = {
        "hip_7_0_rx9060xt": hip_res,
        "opencl_pal_rx9060xt": ocl_amd,
        "opencl_b70": ocl_b70,
        "sdk_note": "No hipcc / ROCm HIP 7.2.1 SDK installed on host. Measured driver-shipped amdhip64_7.dll (HIP 7.0.51384) via in-process amd_comgr_3.dll v3.0 HSACO compilation (zero downloads).",
    }
    OUT_JSON.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {OUT_JSON}")


if __name__ == "__main__":
    main()
