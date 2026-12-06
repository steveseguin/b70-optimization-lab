import torch, time
from vllm_xpu_kernels.moe_shared_fused_interface import XpuFusedMoeWithSharedExpert, supports
d = torch.device("xpu", 0); E, H, I, K, L = 256, 2048, 256, 8, 8
print("supports", supports(torch.bfloat16, torch.float8_e4m3fn, K, H, I, device=d))
def f8(*s): return (torch.randn(*s, device=d) * 0.5).to(torch.float8_e4m3fn).contiguous()
layers = []
for _ in range(L):
    layers.append(XpuFusedMoeWithSharedExpert(f8(E, H, 2 * I), torch.rand(E, device=d) * 0.01 + 0.001, f8(E, I, H), torch.rand(E, device=d) * 0.01 + 0.001,
        f8(H, 2 * I), torch.tensor(0.005, device=d), f8(I, H), torch.tensor(0.005, device=d), torch.randn(H, device=d, dtype=torch.bfloat16) * 0.01, K))
for tile in (0, 8, 16):
    for M in (1, 3, 8, 12, 16):
        for l in layers: l.tile_m = tile
        x = torch.randn(M, H, device=d, dtype=torch.bfloat16)
        ids = torch.stack([torch.randperm(E, device=d)[:K] for _ in range(M)]).to(torch.int32)
        w = torch.softmax(torch.randn(M, K, device=d), -1).float()
        out = torch.empty_like(x)
        for l in layers: l.forward(out, x, w, ids)
        torch.xpu.synchronize(); it = 50; t = time.perf_counter()
        for _ in range(it):
            for l in layers: l.forward(out, x, w, ids)
        torch.xpu.synchronize(); us = (time.perf_counter() - t) / it / L * 1e6
        uniq = ids.unique().numel(); mb = uniq * (H * 2 * I + I * H) / 1e6 + (H * 2 * I + I * H) / 1e6
        print(f"tile={tile:2d} M={M:2d} uniq_experts={uniq:3d} {us:7.1f} us/layer  {mb/us*1e-3*1e3:6.0f} GB/s  finite={bool(torch.isfinite(out).all())}", flush=True)
