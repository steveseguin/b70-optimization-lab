#!/usr/bin/env python3
"""CPU check of the first DFlash-2 proposal block, using the exact target inputs.

Requires NumPy, gguf-py and libggml-base. The library only unpacks Q4_K.
The input snapshot is produced by the standalone muse_glimmer_dflash.cpp.
"""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np
from gguf import GGUFReader


def snapshot(path):
    with path.open("rb") as f:
        def read(dtype, *shape):
            return np.fromfile(f, dtype, int(np.prod(shape))).reshape(shape)
        n, anchor, k = map(int, read("<i4", 3))
        if not (0 < n <= 256 and 0 <= anchor < 202048 and k == 7):
            raise ValueError("unexpected first block dimensions")
        taps = read("<f4", n, 33280)
        hidden = read("<f4", k, 6656)
        gates = read("<f4", k, 256)
        candidates = read([("logit", "<f4"), ("id", "<u4")], k, 16)
        selected = read("<i4", k)
        if f.read(1):
            raise ValueError("trailing bytes in snapshot")
        return taps, anchor, hidden, gates, candidates, selected


def bf16(values):
    return (values.view("<u2").astype("<u4") << 16).view("<f4")


def rms(x, weight):
    return x / np.sqrt(np.mean(x.astype(np.float64) ** 2, axis=-1, keepdims=True) + 1.e-5).astype("f4") * weight


def rope(x, start):
    # NeoX pairs the first half of each head with the second half.
    phase = np.arange(start, start + len(x))[:, None, None] / (500000. ** (np.arange(64) / 64.))
    c, s = np.cos(phase), np.sin(phase)
    a, b = np.split(x, 2, axis=-1)
    return np.concatenate([a * c - b * s, b * c + a * s], axis=-1).astype("f4")


def conv(x, base, dyn, side):
    w = base[side] + np.repeat(dyn[:, side], 16, axis=2)
    y = x * w[:, 0]
    y[1:] += x[:-1] * w[1:, 1]
    return y


def rel_max(a, b):
    return float(np.max(np.linalg.norm(a - b, axis=-1) / np.linalg.norm(b, axis=-1)))


def run(target, draft, lib, filename):
    taps, anchor, hidden, gates, candidates, selected = snapshot(filename)
    unpack = lib.dequantize_row_q4_K
    unpack.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
    unpack.restype = None

    def dequant(tensor, first, end):
        w = np.empty((end - first, int(tensor.shape[0])), dtype="f4")
        if tensor.tensor_type.name != "Q4_K" or not tensor.data.flags.c_contiguous or w.size % 256:
            raise ValueError(tensor.name)
        unpack(tensor.data[first:end].ctypes.data, w.ctypes.data, w.size)
        return w

    def project(key, x, table=draft):
        t = table[key + ".weight"]
        if int(t.shape[0]) != x.shape[-1]:
            raise ValueError(key)
        if t.tensor_type.name == "BF16":
            return x @ bf16(t.data).T
        y = np.empty((len(x), int(t.shape[1])), dtype="f4")
        for first in range(0, y.shape[1], 1024):
            end = min(first + 1024, y.shape[1])
            y[:, first:end] = x @ dequant(t, first, end).T
        return y

    def weight(key):
        return draft[key + ".weight"].data

    n, B = len(taps), 8
    enc = rms(project("fc", taps), weight("enc.output_norm"))
    table = target["token_embd.weight"]
    x = np.vstack([dequant(table, t, t + 1) for t in [anchor] + [201818] * (B - 1)])
    for layer in range(5):
        p = f"blk.{layer}."
        for sub in ("attn", "ffn"):
            a = rms(x, weight(p + sub + "_norm"))
            dyn = project(p + sub + "_conv_proj", a).reshape(B, 2, 2, 416)
            base = draft[p + sub + "_conv_base"].data
            u = conv(a, base, dyn, 0)
            if sub == "attn":
                q = rope(rms(project(p + "attn_q", u).reshape(B, 32, 128), weight(p + "attn_q_norm")), n)
                context_and_block = np.vstack([enc, u])
                k = project(p + "attn_k", context_and_block).reshape(n + B, 8, 128)
                k = rope(rms(k, weight(p + "attn_k_norm")), 0)
                v = project(p + "attn_v", context_and_block).reshape(n + B, 8, 128)
                # Only committed context uses FP16. Every row sees every position of the new block.
                k[:n] = k[:n].astype("f2")
                v[:n] = v[:n].astype("f2")
                scores = np.einsum("bhd,thd->bht", q.astype("f8"), k.repeat(4, axis=1)) / np.sqrt(128.)
                prob = np.exp(scores - scores.max(axis=-1, keepdims=True))
                prob /= prob.sum(axis=-1, keepdims=True)
                attn = np.einsum("bht,thd->bhd", prob, v.repeat(4, axis=1)).reshape(B, -1)
                update = project(p + "attn_output", attn.astype("f4"))
            else:
                z = project(p + "ffn_gate", u)
                z = (z / (1 + np.exp(-z.astype("f8")))).astype("f4")
                update = project(p + "ffn_down", z * project(p + "ffn_up", u))
            x = x + conv(update, base, dyn, 1)
    h = rms(x[1:], weight("output_norm"))
    g = project("selector_hidden", h)
    logits = project("output", h, target)
    order = np.argsort(-logits, axis=1, kind="stable")[:, :16]
    matches, same_sets = [], []
    prev = anchor
    for i, ids in enumerate(order):
        a = bf16(weight("selector_predecessor")[prev])
        b = bf16(weight("selector_successor")[ids])
        scores = logits[i, ids] + b @ (g[i] * a)
        prev = int(ids[np.argmax(scores)])
        matches.append(prev == int(selected[i]))
        same_sets.append(len(set(map(int, ids)) & set(map(int, candidates["id"][i]))))
    report = dict(n=n, relative_l2_hidden=rel_max(hidden, h), relative_l2_gate=rel_max(gates, g),
                  top16_common=same_sets, choices_match=matches, positions=len(order))
    if not all(np.isfinite(t).all() for t in (taps, h, hidden, g, gates, logits, candidates["logit"])):
        raise RuntimeError("Non-finite proposal data")
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--draft", type=Path, required=True)
    p.add_argument("--ggml-base", type=Path, required=True)
    p.add_argument("snapshot", nargs="+", type=Path)
    args = p.parse_args()
    model = {t.name: t for t in GGUFReader(args.model).tensors if t.name in ("token_embd.weight", "output.weight")}
    draft = {t.name: t for t in GGUFReader(args.draft).tensors}
    lib = ctypes.CDLL(str(args.ggml_base))
    for path in args.snapshot:
        result = run(model, draft, lib, path)
        print(json.dumps({path.stem: result}, allow_nan=False), flush=True)
        if not all(result["choices_match"]) or max(result["relative_l2_hidden"], result["relative_l2_gate"]) > .01:
            raise SystemExit("Check proposal rounding and layer math")
