# Qwen4-35B-A3B with DFlash-2

Pass the **target** to `b70` and the local drafter directory to `--dflash DIR`.
Use `plan` to check the selection before you run, serve or switch models.

```sh
b70 plan ./Qwen4-35B-A3B-XeBit4 --dflash ./DBlaze-FT-Qwen4-35B-A3B --dflash-spec 7
b70 run qwen4 --dflash ./Qwen4-35B-A3B-Dflash2
```

| Workload | Recommended drafter |
| --- | --- |
| XeBit4, agents and tool calling | `nxtlvltech/DBlaze-FT-Qwen4-35B-A3B` |
| Non-agentic GGUF | `RadixArk/Qwen4-35B-A3B-Dflash2` |

The Wave-17X comparison reported DBlaze gains over RadixArk of **+13.1%**
on 1x B70 and **+24.4%** on 4x B70 with XeBit4, and **+38.7-96.2%**
on agentic workloads, with **100% 0-ULP parity**. The repository records
the [evaluation plan](../notes/2026-12-06-master-tracker-and-north-star.md)
but does not yet include the measurements.

For automatic selection, put the drafter beside the target or beside its GGUF
quant folder. The [CLI](../cli/README.md) looks for `DFlash2DraftModel` in
`config.json` and local `.safetensors` weights. It prefers DBlaze for
safetensors and other matches for GGUF. Within each group it sorts by name.
**Check the folder shown by `b70 plan`** when several models share a directory.
An unrelated DFlash-2 checkpoint can match. For a target under
`Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/`, pass `--dflash` explicitly if the drafter
sits beside `Qwen4-35B-A3B-GGUF/`. For agentic GGUF, select DBlaze explicitly.

DFlash-2 supports 1–8 slots. Set `--dflash-spec` to limit drafts per step
to 1–7. Use `--no-drafter` for plain decoding. Explicit MTP settings disable
automatic selection. See the [Arcane engine guide](../arcane/README.md) for
worker options.
