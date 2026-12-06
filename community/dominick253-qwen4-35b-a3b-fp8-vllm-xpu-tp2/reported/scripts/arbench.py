#!/usr/bin/env python3
"""2-rank xccl all-reduce latency microbench (+ host-RAM mirroring check).
env ISO=1 -> each rank sees only its own card (ZE_AFFINITY_MASK=rank). Usage: python3 arbench.py"""
import os, sys, time
import torch.multiprocessing as mp

def meminfo():
    for l in open("/proc/meminfo"):
        if l.startswith("MemAvailable"): return int(l.split()[1]) / 1048576

def worker(rank, ws, port, q):
    iso = os.environ.get("ISO", "1") == "1"
    if iso: os.environ["ZE_AFFINITY_MASK"] = str(rank)
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(ws), LOCAL_RANK=str(rank))
    import torch, torch.distributed as dist
    dev = torch.device("xpu", 0 if iso else rank); torch.xpu.set_device(dev)
    dist.init_process_group("xccl", rank=rank, world_size=ws)
    res = {}
    m0 = meminfo(); big = torch.empty(4 << 30, dtype=torch.uint8, device=dev); big.fill_(1); torch.xpu.synchronize(); time.sleep(1)
    res["memavail_drop_GiB_per_4GiB"] = round(m0 - meminfo(), 2); del big; torch.xpu.empty_cache()
    for n in (2 * 2048, 8 * 2048, 64 * 2048):
        x = torch.ones(n, dtype=torch.bfloat16, device=dev)
        for _ in range(20): dist.all_reduce(x)
        torch.xpu.synchronize(); dist.barrier()
        it = 500; t = time.perf_counter()
        for _ in range(it): dist.all_reduce(x)
        torch.xpu.synchronize(); res[f"eager_us_{n*2//1024}KiB"] = round((time.perf_counter() - t) / it * 1e6, 1)
    # graph: 88 all-reduces in one XPU graph (one decode step's worth)
    try:
        x = torch.ones(2 * 2048, dtype=torch.bfloat16, device=dev)
        g = torch.xpu.XPUGraph(); s = torch.xpu.Stream()
        with torch.xpu.stream(s):
            for _ in range(3): dist.all_reduce(x)
        torch.xpu.synchronize()
        with torch.xpu.graph(g):
            for _ in range(88): dist.all_reduce(x)
        for _ in range(5): g.replay()
        torch.xpu.synchronize(); dist.barrier(); it = 50; t = time.perf_counter()
        for _ in range(it): g.replay()
        torch.xpu.synchronize(); res["graph_us_per_ar_8KiB"] = round((time.perf_counter() - t) / it / 88 * 1e6, 1)
    except Exception as e:
        res["graph_err"] = repr(e)[:200]
    x = torch.full((4096,), float(rank + 1), dtype=torch.bfloat16, device=dev); dist.all_reduce(x)
    res["correct"] = bool((x == 3).all().item())
    q.put((rank, res)); dist.destroy_process_group()

if __name__ == "__main__":
    mp.set_start_method("spawn"); q = mp.Queue(); port = 29611
    ps = [mp.Process(target=worker, args=(r, 2, port, q)) for r in range(2)]
    [p.start() for p in ps]
    out = dict(q.get(timeout=600) for _ in ps); [p.join(30) for p in ps]
    print({"ISO": os.environ.get("ISO", "1"), **{f"r{r}": v for r, v in sorted(out.items())}})
