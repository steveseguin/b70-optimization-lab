# DeepSeek-V4.1 EP6 Host-Cache Restore + Speculative DSpark (`k=5`) Continuation Gate (`#641`)

- **Wave:** `b70-593-653-641-turind8`
- **Verdict:** **`PASS`** (exact 3-way `64`-token greedy ID parity across `cold_target_only == warm_cache_target_only == warm_cache_dspark_k5` in **both** `balanced` and `lossless` at **both** `P4096` and `P8192`, `all_warm_restored_exact=true`, `total_new_gpu_faults=0`)
- **Timestamp (UTC):** `2026-12-30T13:50:35Z`
- **Host:** `steve-TURIND8-2L2T` (`6x Intel Arc Pro B70 32 GiB`, `15 GiB` RAM)
- **Pinned Binary:** `b70_engine` SHA-256 `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero C++ rebuild)
- **Model:** `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS` (6 shards) + `engram-MXFP8.gguf_file` + `DeepSeek-V4.1-Flash-1214-DSpark.gguf` (`--spec 5`)
- **Config:** `--cards 0,1,2,3,4,5 --ctx 16384 --kv f16 --slots 1`, `B70_HOST_CACHE_MB=1024` (warm arms), `B70_DSV41_VRAM_LOG=1`, realistic prose tokenized to `16,161` tokens and sliced to exact `4096` & `8192`

## 3-Arm Comparison (`cold_target_only` vs `warm_cache_target_only` vs `warm_cache_dspark_k5`)

| Mode | Prompt | Arm | `restored / eval` | `restore_ms` | `pf_ms` (vs cold) | Decode tok/s (vs cold) | 64-tok SHA-256 | VRAM / `min_free` (GiB) |
|---|---|---|---:|---:|---:|---:|---|---|
| `balanced` | `P4096` | `cold_target_only` | `0` / `4096` | `0.0` | `2468.88` (`1.00x`) | `35.71` (`1.00x`) | `ae93ba0242b9` | `158.76` / `5.017` |
| `balanced` | `P4096` | `warm_cache_target_only` | `3584` / `512` | `15.6` | `265.39` (`9.30x`) | `36.23` (`1.01x`) | `ae93ba0242b9` | `158.76` / `5.017` |
| `balanced` | `P4096` | `warm_cache_dspark_k5` | `3584` / `512` | `14.37` | `267.88` (`9.22x`) | `131.08` (`3.67x`) | `ae93ba0242b9` | `167.74` / `2.125` |
| `balanced` | `P8192` | `cold_target_only` | `0` / `8192` | `0.0` | `2406.20` (`1.00x`) | `38.08` (`1.00x`) | `0c29bd316b9c` | `158.76` / `5.017` |
| `balanced` | `P8192` | `warm_cache_target_only` | `7680` / `512` | `12.44` | `265.00` (`9.08x`) | `37.46` (`0.98x`) | `0c29bd316b9c` | `158.76` / `5.017` |
| `balanced` | `P8192` | `warm_cache_dspark_k5` | `7680` / `512` | `10.6` | `265.70` (`9.06x`) | `134.42` (`3.53x`) | `0c29bd316b9c` | `167.74` / `2.125` |
| `lossless` | `P4096` | `cold_target_only` | `0` / `4096` | `0.0` | `7881.48` (`1.00x`) | `24.61` (`1.00x`) | `ae93ba0242b9` | `158.53` / `5.062` |
| `lossless` | `P4096` | `warm_cache_target_only` | `3584` / `512` | `7.84` | `1308.41` (`6.02x`) | `25.25` (`1.03x`) | `ae93ba0242b9` | `158.53` / `5.062` |
| `lossless` | `P4096` | `warm_cache_dspark_k5` | `3584` / `512` | `14.65` | `1336.77` (`5.90x`) | `51.49` (`2.09x`) | `ae93ba0242b9` | `166.95` / `2.757` |
| `lossless` | `P8192` | `cold_target_only` | `0` / `8192` | `0.0` | `12649.43` (`1.00x`) | `27.04` (`1.00x`) | `0c29bd316b9c` | `158.53` / `5.062` |
| `lossless` | `P8192` | `warm_cache_target_only` | `7680` / `512` | `5.76` | `1323.35` (`9.56x`) | `27.46` (`1.02x`) | `0c29bd316b9c` | `158.53` / `5.062` |
| `lossless` | `P8192` | `warm_cache_dspark_k5` | `7680` / `512` | `8.87` | `1339.81` (`9.44x`) | `68.32` (`2.53x`) | `0c29bd316b9c` | `166.95` / `2.757` |

Note: Across **all 6 arms** (both `balanced` AND `lossless`), `P4096` matched identically (`ae93ba0242b9`) and `P8192` matched identically (`0c29bd316b9c`). Full 64-token ID arrays and exact SHA-256 digests are in `deepseek41-641-cache-spec-turind8.json`.

## DSpark (`k=5`) Speculative Verification Stats (Combined `P4096 + P8192`)

- **`balanced`:** `26` verify steps, `117` drafted, `100` accepted (**`85.5%`**), **`4.85` tok/step**, `0` empty (`0` reject), draft `0.088s`, verify `0.875s`, inject `638` rows / `0.002s`.
- **`lossless`:** `27` verify steps, `107` drafted, `99` accepted (**`92.5%`**), **`4.67` tok/step**, `0` empty (`0` reject), draft `0.174s`, verify `1.999s`, inject `638` rows / `0.057s`.

## Fault Gate

- `journal_ok`: `true`, `journal_fault_count`: `0`, `stderr_fault_count`: `0`, `total_new_gpu_faults`: `0`, `dmesg_fault_delta`: `null` (`dmesg: read kernel buffer failed: Operation not permitted`)

