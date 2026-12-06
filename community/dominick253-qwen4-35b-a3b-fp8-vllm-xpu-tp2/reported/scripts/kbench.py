import torch, time
d = "xpu"
def bench(f, it=200):
    for _ in range(10): f()
    torch.xpu.synchronize(); t = time.perf_counter()
    for _ in range(it): f()
    torch.xpu.synchronize(); return (time.perf_counter() - t) / it
a = torch.empty(1 << 30, dtype=torch.uint8, device=d); b = torch.empty_like(a)
t = bench(lambda: b.copy_(a), 50); print(f"copy 1GiB: {2*(1<<30)/t/1e9:.0f} GB/s (r+w)", flush=True)
del a, b
for (n, k) in [(8192, 2048), (4096, 2048), (2048, 4096), (124160, 2048), (256, 8192), (8192, 256), (512, 2048)]:
    w = torch.randn(n, k, dtype=torch.bfloat16, device=d)
    for m in (2, 8):
        x = torch.randn(m, k, dtype=torch.bfloat16, device=d)
        t = bench(lambda: torch.mm(x, w.t()))
        print(f"mm bf16 M={m} N={n} K={k}: {t*1e6:7.1f}us {n*k*2/t/1e9:6.0f} GB/s", flush=True)
for mod in ("vllm_xpu_kernels._C", "vllm_xpu_kernels._xpu_C", "vllm_xpu_kernels._moe_C"):
    try: __import__(mod)
    except Exception as e: print(mod, "import err", e)
for ns in ("_C", "_xpu_C", "_moe_C"):
    try: print(ns, sorted(o for o in dir(getattr(torch.ops, ns)) if not o.startswith("_")))
    except Exception as e: print(ns, e)
