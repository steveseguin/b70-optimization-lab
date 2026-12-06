import torch, time
from vllm_xpu_kernels.fused_moe_interface import XpuFusedMoe
d = torch.device("xpu", 0); E, H, I, K, L = 256, 2048, 256, 8, 8
def f8(*s): return (torch.randn(*s, device=d) * 0.5).to(torch.float8_e4m3fn).contiguous()
for recipe in ("block", "tensor"):
    layers = []
    for _ in range(L):
        if recipe == "block":
            s13 = torch.rand(E, 2 * I // 128, H // 128, device=d) * 0.01 + 0.001; s2 = torch.rand(E, H // 128, I // 128, device=d) * 0.01 + 0.001
        else:
            s13 = torch.rand(E, device=d) * 0.01 + 0.001; s2 = torch.rand(E, device=d) * 0.01 + 0.001
        m = XpuFusedMoe(f8(E, 2 * I, H), s13, None, f8(E, H, I), s2, None, K, "silu", E)
        m.prepack_weights(); layers.append(m)
    for M in (1, 3, 8, 12, 16):
        x = torch.randn(M, H, device=d, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(E, device=d)[:K] for _ in range(M)]).to(torch.int32)
        w = torch.softmax(torch.randn(M, K, device=d), -1).float(); out = torch.empty_like(x)
        try:
            for l in layers: l.apply(out, x, w, ids)
            torch.xpu.synchronize(); it = 50; t = time.perf_counter()
            for _ in range(it):
                for l in layers: l.apply(out, x, w, ids)
            torch.xpu.synchronize(); us = (time.perf_counter() - t) / it / L * 1e6
            print(f"stock {recipe:6s} M={M:2d} uniq={ids.unique().numel():3d} {us:7.1f} us/layer (routed only, eager launches) finite={bool(torch.isfinite(out).all())}", flush=True)
        except Exception as e:
            print(f"stock {recipe} M={M} ERR {repr(e)[:200]}", flush=True)
    del layers; torch.xpu.empty_cache()
