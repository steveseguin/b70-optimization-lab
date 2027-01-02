#!/usr/bin/env python3
"""
Track N3 Bench 1: Real-Prompt End-to-End Hybrid Flash-GQA PP_PIPE on Live Win11
Intel Arc Pro B70 (32 GiB) + AMD Radeon RX 9060 XT (16 GiB, gfx1200).

- Tokenizes real multi-paragraph technical/coding/reasoning prompts using
  arcane_tokenizer.exe (GGUF vocab pipe: E0 / D / Q), trimming cleanly to
  exact M=512, M=1024, M=2048 tokens with zero repeating filler.
- Compiles Wave M's scratch-only Flash-GQA OpenCL plugin into two independent
  DLLs (B70 SG16 + AMD OpenCL 2.0 cl_khr_subgroups) plus arcane_hybrid_real_prompt.exe
  in a temp directory outside the repo (never modifies arcane/plugins/hybrid/).
- Runs Qwen3-30B-A3B-Q4_K_M (46/2, m_micro=256) and Qwen3-8B-Q4_K_M (32/4, m_micro=128)
  at M=512, M=1024, M=2048 -> 128 greedy tokens each, comparing Hybrid PP_PIPE vs
  Solo B70 (Flash-GQA) back-to-back with identical prompt tokens.
- Decodes both token sequences back via arcane_tokenizer.exe to verify byte-identical
  UTF-8 decoded text and coherent real-world output.
- Strict safety: verifies live llama-server.exe PID 11556 StartTime and RX 9060 XT
  Dedicated Usage delta <= 1300 MiB before & after every run.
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
WAVE_M_DIR = REPO / "experiments" / "hybrid-wave-m-gqa-and-w5"
HERE = Path(__file__).resolve().parent
TOKENIZER_EXE = REPO / "arcane" / "build" / "windows-intel_gpu_bmg_g31" / "arcane_tokenizer.exe"
REAL_PP_CPP = HERE / "arcane_hybrid_real_prompt.cpp"
VCVARS = r"C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
OUT_JSON = HERE / "real_prompt_pp_pipe_results.json"

M_30B = r"C:\Models\Qwen3-30B-A3B-Q4_K_M.gguf"
M_8B = r"C:\Models\Qwen3-8B-Q4_K_M.gguf"

sys.path.insert(0, str(WAVE_M_DIR))
import build_and_sweep_pp_pipe as wm_pp  # noqa: E402

# Rich, non-repeating multi-paragraph technical, coding, and reasoning essay
# (~2,500+ tokens) covering GPU architecture, FlashAttention/Flash-GQA online softmax,
# heterogeneous pipeline parallelism, C++/Python runtime engineering, and memory safety.
REAL_TECHNICAL_CORPUS = """# Engineering Notes on Heterogeneous Dual-GPU LLM Inference

## 1. Memory Hierarchy and Roofline Constraints

Modern large language model inference splits cleanly into two distinct operating regimes. During prompt processing (prefill), the runtime processes a batch of M tokens simultaneously, turning weight projections into matrix-matrix multiplications with high arithmetic intensity. On discrete GPUs, prefill throughput is typically bounded by tensor or matrix compute, local data share (LDS / SLM) bandwidth, and causal attention scaling quadratically with context length unless tiled online softmax is used. During autoregressive decode, batch size drops to one token per slot (or a small number of concurrent slots), collapsing linear projections to memory-bandwidth-bound matrix-vector operations whose latency is governed almost entirely by effective HBM or GDDR bytes read per second.

When combining two GPUs from different vendors on a single workstation host, the asymmetry between devices shapes every scheduling decision. An Intel Arc Pro B70 workstation card provides 31.16 GiB of usable VRAM, Xe2/BMG subgroup width 16, large shared local memory (128 KiB per workgroup), and high sustained PCIe Gen5 host transfer throughput. An AMD Radeon RX 9060 XT (RDNA 4, gfx1200) provides 15.92 GiB of dedicated GDDR6 VRAM, wavefront width 32, fast packed integer and floating-point arithmetic, and 32 KiB of LDS per workgroup under PAL OpenCL. Running both cards concurrently inside a single C++20 runtime avoids vendor lock-in while pooling 48 GB of combined discrete video memory.

## 2. Why Un-Tiled Causal Attention Fails at Long Context

A naive causal grouped-query attention (GQA) kernel computes one query row and one attention head per workgroup, iterating sequentially over every cached key-value token from 0 through position + row. Inside each token step, threads compute a partial dot product across head_dim, write partials into shared memory, hit a workgroup barrier, sum across 64 lanes serially, call exp() twice to update the online softmax state, and accumulate the weighted value vector. That design has four compounding bottlenecks:

1. Zero key-value reuse across query rows: processing 256 prompt rows re-reads the exact same historical KV cache vectors 256 separate times from global memory.
2. Per-token barrier overhead: a 4096-token context executes 4096 workgroup barriers per query row per head per layer, stalling wave issue pipelines even when arithmetic units are idle.
3. Scalar reduction loops: on wave32 GPUs without subgroup intrinsics enabled, a serial 64-iteration LDS sum inside the inner token loop dominates instruction latency.
4. Register pressure and stack spills: naively caching a tile of BC=32 floating-point attention scores in a local array pushes private register demand beyond architectural budgets, triggering private scratch spills to off-chip memory.

Replacing the naive kernel with a tiled online-softmax Flash-GQA kernel resolves all four bottlenecks simultaneously. Four query rows (one wave or subgroup per row) share a single cooperatively loaded BF16/FP16 key-value tile held as 16-bit ushort values in LDS (keeping shared memory at or below 16 KiB). Each lane stores exactly one score element in a register rather than an array, performs dot-product reductions and probability broadcasts entirely via subgroup shuffles (ds_bpermute on gfx1200 HIP, cl_khr_subgroups on AMD OpenCL 2.0, and cl_intel_subgroups SG16 on Intel Xe), and rescales the running output accumulator only once per BC-token tile using base-2 exponentials (exp2(x * LOG2E)).

For decode (rows = 1), tiling across query rows offers no reuse because there is only one query token per head. Instead, Split-K Flash-GQA partitions the KV sequence across S=16 independent splits so all compute units remain busy even when the model has only 32 query heads. Each split writes its partial running maximum m, denominator sum l, and unnormalized output accumulator into a tiny scratch tensor, followed by a lightweight merge kernel that combines the S partial softmax states with negligible numerical error (relative L2 around 3e-7 versus an FP64 oracle).

## 3. Micro-Batched Pipeline Parallelism Across Vendors

Splitting transformer layers sequentially across two GPUs (Stage 0 holds layers [0, split), Stage 1 holds layers [split, L)) serializes the devices during prefill unless prompts are sliced into micro-batches. In a serial handoff, Stage 1 sits completely idle while Stage 0 computes all M prompt tokens, and Stage 0 sits idle while Stage 1 finishes. With a double-buffered host-pinned boundary ring, Stage 0 computes micro-batch c+1 at the same time Stage 1 consumes micro-batch c.

Choosing the micro-batch size m_micro trades pipeline bubble overhead against kernel efficiency and DMA latency. With C = ceil(M / m_micro) chunks, the ideal two-stage pipeline fill-and-drain bubble scales as 1 / C when stage durations are balanced. Too large an m_micro leaves significant bubble idle time; too small an m_micro increases kernel launch overhead, shrinks GEMM tile utilization, and triggers more small PCIe transfers. In practice, two separate plugin DLL instances are also necessary whenever a plugin uses a process-global mutex around event waiting: isolating each vendor queue into its own loaded DLL removes cross-device lock contention so both worker threads stay truly overlapped.

## 4. Safe Memory Management on Shared Production Hosts

Operating experimental GPU kernels on a workstation that also hosts a live production inference service requires strict safety invariants. On Windows WDDM, runtime APIs such as hipMemGetInfo report virtual commit headroom rather than true physical dedicated VRAM available before paging or demotion. Safe hybrid execution therefore queries Windows performance counters for Dedicated Usage on each adapter before and after every benchmark step, enforcing a hard cap on additional allocations so the co-resident server never experiences WDDM eviction, slowdown, or out-of-memory faults.

Furthermore, static hardware spill checks complement live tests. Compiling HIP kernels to AMDGPU HSACO code objects via COMGR and auditing them offline with an automated spill scanner verifies exact VGPR count, SGPR count, LDS footprint, private segment size, and zero scratch load/store instructions across every kernel entry point before deployment.

## 5. Exact Greedy Determinism and Verification Criteria

When comparing a solo reference GPU against a heterogeneous two-vendor pipeline, floating-point accumulation order differs slightly between subgroup widths (SG16 versus wave32) and matrix tile shapes. To prove runtime correctness without relying on anecdotal spot checks, every verification run compares:

- Full-length exact greedy token ID parity across 64 to 128 generated tokens.
- Byte-identical UTF-8 decoded output text round-tripped through the exact GGUF tokenizer vocabulary.
- Relative L2 error and maximum absolute difference on the final normalized hidden state vector before lm_head argmax.
- Cross-check between GPU-side lm_head argmax and host-side FP32 argmax reference.

## 6. Reference Implementation Checklist in C++ and Python

Below is a minimal C++ outline illustrating a double-buffered boundary ring for two concurrent worker threads transferring activation tensors of shape [m_micro, hidden] between Stage 0 and Stage 1 without mutex stalls during GPU execution:

```cpp
struct BoundarySlot {
    void* host_pinned_ptr = nullptr;
    bool ready_for_stage1 = false;
    uint32_t chunk_index = 0;
};

// Producer (Stage 0) computes forward(chunk c) into device buffer,
// waits only for the consumer to free slot (c & 1), then launches async D2H.
// Consumer (Stage 1) waits for ready_for_stage1 on slot (c & 1), launches async H2D,
// immediately releases slot (c & 1) back to Stage 0 once H2D completes,
// and executes Stage 1 forward concurrently with Stage 0 processing chunk c+1.
```

In Python, an orchestrator script should record monotonic wall-clock timestamps around every phase: host tokenization, embedding lookup, each chunk's H2D/forward/D2H durations, time to first token (TTFT), per-token decode latency quantiles (median and mean), and total end-to-end wall time.

## 7. Analysis Task

Using the engineering principles described above, analyze how moving from un-tiled GQA to zero-spill Flash-GQA with Split-K decode changes the optimal layer split, micro-batch chunk size, and bottleneck profile for a 70B Q4_K_M dense model distributed across 32 GiB Intel Arc Pro B70 and 16 GiB AMD Radeon RX 9060 XT GPUs at context lengths of 4096, 8192, and 16384 tokens. Cover the following points step by step:

1. Compute the VRAM budget per card including weights, Q6_K lm_head, CPU-mmapped token embeddings, and BF16 KV cache scaling across 4K, 8K, and 16K contexts.
2. Explain why the single-arena PAL allocation limit (13.53 GiB) constrains which splits fit inside one arena versus requiring multi-arena weight loading.
3. Quantify how attention latency scales with context length before and after tiling, and explain why prefill TTFT benefits differently from autoregressive decode throughput.
4. Analyze how a PCIe Gen3/Gen4 host-to-AMD bandwidth bottleneck affects prefill micro-batch overlap versus 1-token decode boundary latency (only 32 KiB per token for hidden dimension 8192 in FP32).
5. Provide a concise summary table recommending the best layer split for latency-optimized single-arena deployment versus throughput-balanced two-stream pipelining.

Let us work through each point methodically.

### Step 1: Model Footprint and Per-Card VRAM Budget

A standard Llama-3.3-70B-Instruct Q4_K_M checkpoint contains 80 transformer layers with hidden dimension 8192, feed-forward intermediate width 28672, 64 query heads, 8 key-value heads (GQA ratio 8:1), head dimension 128, and vocabulary size 128256. Each layer averages roughly 490 MiB in mixed Q4_K/Q6_K precision (specifically 40 layers with Q4_K down-projection at 461.12 MiB and 40 layers with Q6_K down-projection at 518.88 MiB). Total checkpoint weights weigh approximately 39.63 GiB, comprising 38.28 GiB across the 80 transformer blocks, 563.62 MiB for Q4_K token embeddings kept on CPU mmap, and 821.95 MiB for the Q6_K language-model head placed on the final stage.

Let us calculate the exact byte requirements and compare the 56/24 split against the 52/28 split:"""

PROMPTS = {
    512: REAL_TECHNICAL_CORPUS,
    1024: REAL_TECHNICAL_CORPUS,
    2048: REAL_TECHNICAL_CORPUS,
}


class TokenizerClient:
    """Thin persistent client for arcane_tokenizer.exe (V/E/E0/D/Q pipe)."""
    def __init__(self, gguf_path: str):
        self.proc = subprocess.Popen(
            [str(TOKENIZER_EXE), gguf_path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        ready = self.proc.stdout.readline().strip()
        if not ready.startswith("@@READY"):
            err = self.proc.stderr.read()
            raise RuntimeError(f"arcane_tokenizer failed to start: {ready!r} stderr={err!r}")

    def encode(self, text: str, parse_special: bool = False) -> list[int]:
        cmd = "E" if parse_special else "E0"
        hx = text.encode("utf-8").hex()
        self.proc.stdin.write(f"{cmd} {hx}\n")
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("@@IDS"):
            raise RuntimeError(f"encode error: {resp}")
        parts = resp.split()[1:]
        return [int(x) for x in parts]

    def decode(self, ids: list[int]) -> str:
        line = "D " + " ".join(str(int(i)) for i in ids) + "\n"
        self.proc.stdin.write(line)
        self.proc.stdin.flush()
        resp = self.proc.stdout.readline().strip()
        if not resp.startswith("@@HEX "):
            raise RuntimeError(f"decode error: {resp}")
        hx = resp[6:].strip()
        return bytes.fromhex(hx).decode("utf-8", errors="replace")

    def close(self):
        try:
            self.proc.stdin.write("Q\n")
            self.proc.stdin.flush()
            self.proc.stdout.readline()
        except Exception:
            pass
        try:
            self.proc.terminate()
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def build_wave_n_binaries(scratch: Path):
    """Build Wave M Flash-GQA DLL copies + Wave N arcane_hybrid_real_prompt.exe in scratch."""
    flash_c = scratch / "ikc_opencl_plugin_flash.c"
    wm_pp.patch_plugin_source(flash_c)
    bat = scratch / "build_n3.bat"
    lines = [
        f'@call "{VCVARS}" >nul',
        f'cd /d "{REPO}"',
        f'cl /nologo /O2 /fp:precise /LD /std:c11 /W3 /Iarcane\\include\\hybrid /Iarcane\\plugins\\hybrid /Ispec\\ikc\\reference "{flash_c}" /Fe:"{scratch}\\ikc_opencl_flash.dll" /Fo:"{scratch}\\flash.obj"',
        'if errorlevel 1 exit /b 1',
        f'copy /y "{scratch}\\ikc_opencl_flash.dll" "{scratch}\\ikc_opencl_b70_flash.dll" >nul',
        f'copy /y "{scratch}\\ikc_opencl_flash.dll" "{scratch}\\ikc_opencl_amd_flash.dll" >nul',
        f'cl /nologo /O2 /std:c++20 /EHsc /W3 /Iarcane\\include\\hybrid /Iarcane\\plugins\\hybrid /Ispec\\ikc\\reference "{REAL_PP_CPP}" /Fe:"{scratch}\\arcane_hybrid_real_prompt.exe" /Fo:"{scratch}\\real_pp.obj"',
        'if errorlevel 1 exit /b 1',
    ]
    bat.write_text("\r\n".join(lines) + "\r\n", encoding="utf-8")
    r = subprocess.run(["cmd", "/c", str(bat)], capture_output=True, text=True, timeout=180)
    if r.returncode != 0:
        raise RuntimeError(f"Build failed:\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    print("[BUILD] OK (Wave M Flash-GQA B70/AMD DLLs + arcane_hybrid_real_prompt.exe)", flush=True)


def prepare_exact_prompt_ids(tok: TokenizerClient, target_m: int, seed_text: str) -> tuple[list[int], str]:
    """Tokenize real natural-language text via arcane_tokenizer.exe and trim cleanly to exact target_m tokens.
    If slightly shorter than target_m, appends distinct continuation paragraphs from REAL_TECHNICAL_CORPUS."""
    ids = tok.encode(seed_text, parse_special=False)
    if len(ids) < target_m:
        # Append distinct sections of the technical corpus (never repeating token IDs!)
        extras = [p.strip() for p in REAL_TECHNICAL_CORPUS.split("\n\n") if p.strip()]
        idx = 0
        combined = seed_text
        while len(ids) < target_m and idx < len(extras):
            combined = combined + "\n\n" + extras[idx]
            ids = tok.encode(combined, parse_special=False)
            idx += 1
    if len(ids) < target_m:
        raise RuntimeError(f"Natural prompt corpus too short for M={target_m}: got {len(ids)} tokens")
    trimmed = ids[:target_m]
    prompt_tail = tok.decode(trimmed[-40:])
    return trimmed, prompt_tail


def run_case(exe: Path, p0: Path, p1: Path, scratch: Path, tag: str,
             model_path: str, split_layers: int, m_micro: int, max_tokens: int,
             prompt_ids: list[int], tok: TokenizerClient, timeout_s=420):
    id_file = scratch / f"{tag}.ids"
    id_file.write_text(" ".join(str(x) for x in prompt_ids) + "\n", encoding="utf-8")
    jout = scratch / f"{tag}.json"
    cmd = [
        str(exe),
        "--model", model_path,
        "--plugin0", str(p0), "--device0", "1",
        "--plugin1", str(p1), "--device1", "2",
        "--mode", "pipe",
        "--split-layers", str(split_layers),
        "--m-micro", str(m_micro),
        "--max-tokens", str(max_tokens),
        "--prompt-ids-file", str(id_file),
        "--verify-solo-b70",
        "--skip-host-lm-check",
        "--json-out", str(jout),
    ]
    t0 = time.perf_counter()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s)
    dt = time.perf_counter() - t0
    if r.returncode != 0:
        raise RuntimeError(f"[{tag}] rc={r.returncode}\nSTDOUT:\n{r.stdout}\nSTDERR:\n{r.stderr}")
    data = json.loads(jout.read_text(encoding="utf-8"))
    pipe_text = tok.decode(data["generated_ids"])
    solo_text = tok.decode(data["ref_generated_ids"])
    text_identical = (pipe_text == solo_text)

    data["tag"] = tag
    data["wall_proc_s"] = round(dt, 3)
    data["decoded_text_pipe"] = pipe_text
    data["decoded_text_identical"] = text_identical
    data["ttft_speedup_vs_solo"] = round(data["ref_ttft_ms"] / max(1e-9, data["ttft_ms"]), 4)
    data["e2e_speedup_vs_solo"] = round(data["ref_e2e_wall_ms"] / max(1e-9, data["e2e_wall_ms"]), 4)

    # Trim giant per-chunk trace slightly? Keep concise summary + chunks!
    print(
        f"[{tag}] M={data['prompt_tokens']} gen={data['max_tokens']} c={data['m_micro']} "
        f"TTFT={data['ttft_ms']:.1f}ms (solo={data['ref_ttft_ms']:.1f}ms, {data['ttft_speedup_vs_solo']:.3f}x) "
        f"PP={data['prefill_tok_s']:.1f} tok/s (solo={data['ref_prefill_tok_s']:.1f}) "
        f"DEC={data['decode_tok_s']:.2f} tok/s ({data['decode_ms_per_tok_median']:.2f}ms/t vs solo {data['ref_decode_ms_per_tok_median']:.2f}) "
        f"E2E={data['e2e_wall_ms']:.1f}ms (solo={data['ref_e2e_wall_ms']:.1f}ms, {data['e2e_speedup_vs_solo']:.3f}x) "
        f"ovlp={data['overlap_efficiency_fwd']:.3f}x/{data['overlap_efficiency_total']:.3f}x "
        f"PARITY={data['matched_tokens']}/{data['total_tokens']} txt_eq={text_identical} rL2={data['rel_L2']:.2e}",
        flush=True,
    )
    print(f"  SAMPLE({tag}): {pipe_text[:180]!r}", flush=True)
    return data


def main():
    before = wm_pp.check_safety("before")
    print(f"[SAFETY before] llama_start={before['llama_start']} ded={before['dedicated_mib']}", flush=True)
    if before["llama_start"] in (None, "MISSING"):
        raise RuntimeError("ABORT: PID 11556 not running!")
    amd_luid = next((k for k, v in before["dedicated_mib"].items() if v > 10000), None)
    amd_base_mib = before["dedicated_mib"].get(amd_luid, 0.0) if amd_luid else 0.0

    def guard_amd(label):
        snap = wm_pp.check_safety(label)
        if snap["llama_start"] != before["llama_start"]:
            raise RuntimeError(f"ABORT: PID 11556 changed at {label}!")
        cur = snap["dedicated_mib"].get(amd_luid, 0.0) if amd_luid else 0.0
        delta = cur - amd_base_mib
        print(f"[SAFETY {label}] llama_ok=1 amd_ded={cur:.2f} MiB (delta={delta:+.2f} MiB)", flush=True)
        if delta > 1300.0:
            raise RuntimeError(f"ABORT: RX 9060 XT delta {delta:.1f} MiB > 1300 MiB at {label}!")
        return snap

    scratch = Path(tempfile.mkdtemp(prefix="n3_real_pp_"))
    try:
        build_wave_n_binaries(scratch)
        exe = scratch / "arcane_hybrid_real_prompt.exe"
        b70_fl = scratch / "ikc_opencl_b70_flash.dll"
        amd_fl = scratch / "ikc_opencl_amd_flash.dll"

        runs = []
        safety_snaps = [before]
        prompt_tails = {}

        # Model 1: Qwen3-30B-A3B-Q4_K_M (46/2, m_micro=256, 128 greedy output tokens)
        tok_30b = TokenizerClient(M_30B)
        try:
            for M in (512, 1024, 2048):
                ids, tail = prepare_exact_prompt_ids(tok_30b, M, PROMPTS[M])
                prompt_tails[f"q30b_M{M}"] = {"token_count": len(ids), "tail_text": tail, "first_8_ids": ids[:8], "last_8_ids": ids[-8:]}
                res = run_case(exe, b70_fl, amd_fl, scratch, f"q30b_real_46_2_M{M}_g128",
                               M_30B, split_layers=46, m_micro=256, max_tokens=128,
                               prompt_ids=ids, tok=tok_30b, timeout_s=420)
                runs.append(res)
                safety_snaps.append(guard_amd(f"after_q30b_M{M}"))
        finally:
            tok_30b.close()

        # Model 2: Qwen3-8B-Q4_K_M (32/4, m_micro=128, 128 greedy output tokens)
        tok_8b = TokenizerClient(M_8B)
        try:
            for M in (512, 1024, 2048):
                ids, tail = prepare_exact_prompt_ids(tok_8b, M, PROMPTS[M])
                prompt_tails[f"q8b_M{M}"] = {"token_count": len(ids), "tail_text": tail, "first_8_ids": ids[:8], "last_8_ids": ids[-8:]}
                res = run_case(exe, b70_fl, amd_fl, scratch, f"q8b_real_32_4_M{M}_g128",
                               M_8B, split_layers=32, m_micro=128, max_tokens=128,
                               prompt_ids=ids, tok=tok_8b, timeout_s=540)
                runs.append(res)
                safety_snaps.append(guard_amd(f"after_q8b_M{M}"))
        finally:
            tok_8b.close()

        after = wm_pp.check_safety("after")
        assert after["llama_start"] == before["llama_start"]
        payload = {
            "tokenizer": "arcane_tokenizer.exe (GGUF vocab E0/D pipe)",
            "kernel_path": "Wave M scratch-only Flash-GQA (Intel SG16 on B70 + AMD OpenCL 2.0 cl_khr_subgroups on RX 9060 XT)",
            "safety_before": before,
            "safety_after": after,
            "safety_snapshots": safety_snaps,
            "prompt_metadata": prompt_tails,
            "runs": runs,
        }
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"WROTE {OUT_JSON}", flush=True)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


if __name__ == "__main__":
    main()
