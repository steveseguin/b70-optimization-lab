# Wave-H1A — Non-ECC Host-RAM Integrity, Unified `MemAvailable` Budget & Checksummed `PREWARM=ram` / Host-KV Sidecars (`64.9 GB/s` XXH64, `0-ULP` Exact, `.ze_info` `+0/+0/+0`, Dual Audit `0/0/0 PASS`, `TOTAL_NEW_GPU_FAULTS=0`)

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, Card 0 `0000:43:00.0`, `117.65 GiB` non-ECC DDR4 with `offline_blocks=[53, 54, 56, 57]` / `8192 MiB`)
- **Base / Binary SHA-256:** base `1975e5edd0` (Wave-NC8) · dual-installed `b70_engine` SHA-256 `ca09ddbb8bdb9788ac44c897ad07c58bfe633e8da0dcc2a45024fa83b7cc9715` (previous `bca3875959593276394987ba5a878125dc813f1fd1d5f716dac7837b861421a7`)
- **Result JSON:** [results/host-ram-integrity-wave-h1a.json](host-ram-integrity-wave-h1a.json)
- **Protected-File Isolation:** **zero edits** to `arcane/include/runtime/xe2_host_cache.hpp`, `arcane/include/runtime/hc_glue.hpp`, `arcane/src/models/deepseek41_*.hpp`, `mla_moe_tu.o`, or `arcane/include/kernels/**`. Incremental 3-TU build rebuilt only `qwen4_tu.o`, `muse_tu.o`, and `nemochonk_tu.o` (`.ze_info` `71/6423/19/17/42 new_or_changed=[]`).
- models: opus=trackB(ram_integrity.hpp+nemochonk/muse/qwen4+test_ram_integrity_cpu) kimi=trackA(host_ram.py+residency.py+test_host_ram_cpu)+r1-fix astra=trackB-r2-xhigh(0/1/5)+r3-xhigh(0/1/4)+r4-xhigh(0/0/2)+r5-xhigh(0/0/0 PASS) carbon=scout(810322e2)+trackA-r1(0/3/7)+trackA-r2(0/0/2 PASS)+trackB(0/0/7 PASS)
- playbook: updated(playbook/PATTERNS.md)

## What Landed

### Track A — Unified Host-RAM Budget & Sysfs Integrity Telemetry (`arcane/serve/`)
- **`arcane/serve/host_ram.py`** (pure stdlib, zero deps): `probe_host_ram_integrity()` (strict hex `block_size_bytes`, `"going-offline"` safe, strict `badram=`/`memmap=<size>$<start>` persistence grammar, EDAC controller count), `read_swap_usage_mib()` (ceiling MiB, strict `kB` / uint validation), and `compute_host_ram_plan()` (negative-input rejection, `swap_ok=False` clamps `recommended_host_cache_mib=0`, `MemAvailable` only).
- **`arcane/serve/residency.py`**: backwards-compatible `ModelSpec.{host_kv_cache_mib,prewarm_ram_mib}` + `effective_host_ram_mib()`, `BudgetConfig.{warm_ram_budget_mib,max_swap_growth_mib,ram_integrity_strict}`, enforces `warm_ram_budget_mib` in `_shortfall()`, fails fast on `swap_growth_exceeded` without evicting healthy idle models, single-read swap + locked lazy baseline + TTL-cached sysfs probe in `health_summary()`, isolated `spec_from_file_location` sibling import.
- **`arcane/serve/test_host_ram_cpu.py`**: 21 unit tests covering exact `steve-b70s` `0x80000000` + `memory{53,54,56,57}` offline fixture and all budget/strict/swap edge cases.

### Track B — Clean-Room Parallel XXH64 + Sidecar Host-KV Integrity (`ram_integrity.hpp` + 3 TUs)
- **`arcane/include/runtime/ram_integrity.hpp`** (pure host C++20, zero SYCL/`getenv`/`mmap`/global state):
  - Clean-room portable XXH64 + `hash_chunks_parallel()` + `SlabDigestTable` (consistency/overflow-safe `verify_slab` and `verify_all`, guaranteed `expected != actual`).
  - `HostKvChecksumSidecar` (zero edits to `xe2_host_cache.hpp`): full 9-field `HostCacheKey` + token sequence key, metadata XXH64 (`next_tok`, `df2_valid_from`, `df2_ring_lo`, `df2_ring_hi`, `payload_bytes`), `PreparedNode` preallocation + strictly `noexcept` `commit_node()` after `cache.insert()`, fail-closed missing-digest handling (miss when `strict=0`, throw when `strict=1`), and full cache+sidecar clear when `payload_bytes` itself is corrupted so `used_bytes_` accounting stays exact.
  - `probe_linux_offline_memory_blocks()`: strict trimmed sysfs scan, state allowlist incl. `"going-offline"`, overflow-safe MiB ceiling, strict `memmap=`/`badram=` grammar.
- **Graph wiring:** `nemochonk_graph.hpp` (`B70_NEMOCHONK_RAM_INTEGRITY=1`, `B70_NEMOCHONK_RAM_VERIFY_H2D=0` opt-in), `muse_glimmer_graph.hpp` (`B70_MUSE_RAM_INTEGRITY=1`), `qwen4_graph.hpp` (`B70_QWEN4_RAM_INTEGRITY=1` + `df2_ring_lo/hi` & per-slice copy bounds checks), shared `B70_RAM_INTEGRITY_STRICT=0`.

## Live Card-0 Verification (`TOTAL_NEW_GPU_FAULTS=0`)

### NemoChonk `PREWARM=ram` (`--mode lossless --kv f16 --spec 3`)
| Run | `RI` | `VH2D` | `GEN` | Hash / Verify (`ms`) | Decode (`ms` / `tok/s`) | Full-line SHA-256 | Swap Δ (`KiB`) | Faults |
|---|---:|---:|---:|---|---|---|---:|---:|
| `H1A_ri1_gen128` | `1` | `0` | `128` | **`737.8` (`64.9 GB/s`) / `743.0` (`64.5 GB/s`)** | **`1854.65` / `68.48`** | `46ccaa37…3e1f` | `+4` | `0` |
| `H1A_ri0_gen128` | `0` | `0` | `128` | — | **`1852.45` / `68.56`** (`-0.12%` delta) | `46ccaa37…3e1f` | `0` | `0` |
| `H1A_vh2d1_gen32` | `1` | `1` | `32` | `739.2` / `735.9` | `1724.40` / `17.98` (opt-in diag) | `c5ed0c68…a73` | `0` | `0` |

Startup telemetry matched live sysfs exactly: `offline_mem_blocks=4 (53,54,56,57) offline_mib=8192 cmdline_persist=0`.

### Muse `GSQ-RCO-IQ3_XXS` 2-Turn Warm Host-RAM KV Restore (`B70_HOST_CACHE_MB=2048`, `--mode lossless --kv f16`)
*Reported strictly as warm restore latency (never prefill speed).*

| Arm | `RI` | Turn 1 Cold (`ms`) | Turn 2 Warm Restore (`ms`) | `restored` | `16/16` Token SHA-256 | Swap Δ (`KiB`) | Faults |
|---|---:|---:|---:|---:|---|---:|---:|
| `muse_ri1` | `1` | `655.67` | **`10.96`** | `136` | `78108a0a5fc3…1075` (exact) | `0` | `0` |
| `muse_ri0` | `0` | `647.54` | **`10.07`** (`+0.90 ms` verify) | `136` | `78108a0a5fc3…1075` (exact) | `0` | `0` |

## Static, Unit Gates & Dual Audits
- Track A Python: **`160/160 OK`** (`16.709s`: `host_ram 21`, `residency 47`, `phase3b_wire 68`, `ecosystem_bridges 24`).
- Track B C++20: `test_ram_integrity_cpu` (ASan+UBSan) **`617/617 PASS`** (`27.7 GB/s` 16T under ASan) · `test_nemochonk_nc8_cpu` **`347/347 PASS`** · `test_nemochonk_ops_cpu` **`1,493,877/1,493,877 PASS`**.
- Gates: `env-check --no-allowlist` **`ok: true` (`66/0/0/0/0`)** · `analyze_arcane_tu_coupling.py` **`exit 0` (`0` violations)** · `.ze_info --baseline` **`71/6423/19/17/42 new_or_changed=[]`**.
- Dual read-only audits: **Carbon Pro Track A R2 `0/0/2 PASS`** (both P2s fixed) · **Carbon Pro Track B `0/0/7 PASS`** · **Codex Astra 6.3 `xhigh` R2 `0/1/5` → R3 `0/1/4` → R4 `0/0/2` → R5 `0/0/0 VERDICT: PASS`**.
