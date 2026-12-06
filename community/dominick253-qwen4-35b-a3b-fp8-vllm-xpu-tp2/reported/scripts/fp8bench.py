import torch, time
import vllm_xpu_kernels._xpu_C  # registers ops
d = "xpu"; R = 12  # rotate distinct weights to defeat L2
def bench(fs, it=100):
    for f in fs: f()
    torch.xpu.synchronize(); t = time.perf_counter()
    for _ in range(it):
        for f in fs: f()
    torch.xpu.synchronize(); return (time.perf_counter() - t) / it / len(fs)
shapes = [("gdn_qkvz/2", 6144, 2048), ("gdn_out/2", 2048, 2048), ("attn_qkv/2", 4928, 2048), ("hc_down", 272, 8192),
          ("hc_up", 8192, 256), ("lm_head/2", 124160, 2048), ("shared_gu/2", 512, 2048)]
for name, n, k in shapes:
    rr = 2 if n > 100000 else R
    wb = [torch.randn(n, k, dtype=torch.bfloat16, device=d) for _ in range(rr)]
    wq = [];
    for w in wb:
        s = (w.abs().amax(dim=1, keepdim=True).float() / 448.0).clamp(min=1e-8)
        q = (w.float() / s).to(torch.float8_e4m3fn)
        wq.append((q.t(), s.view(1, -1).contiguous()))   # [K,N] view, per-channel scale
    for m in (2, 8):
        x = torch.randn(m, k, dtype=torch.bfloat16, device=d)
        tb = bench([lambda w=w: torch.nn.functional.linear(x, w) for w in wb])
        try:
            tq = bench([lambda q=q, s=s: torch.ops._xpu_C.fp8_gemm_w8a16(x, q, s, None) for q, s in wq])
            ref = torch.nn.functional.linear(x, wb[0]); out = torch.ops._xpu_C.fp8_gemm_w8a16(x, wq[0][0], wq[0][1], None)
            err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
            fq = f"fp8 {tq*1e6:7.1f}us {n*k/tq/1e9:5.0f}GB/s relerr {err:.4f}"
        except Exception as e:
            fq = f"fp8 ERR {repr(e)[:160]}"
        print(f"{name:12s} M={m} bf16 {tb*1e6:7.1f}us {n*k*2/tb/1e9:5.0f}GB/s | {fq}", flush=True)
    del wb, wq; torch.xpu.empty_cache()
