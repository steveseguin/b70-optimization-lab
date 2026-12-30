# Issue #751 Step 1 — Offline Metadata & Architecture Admission: `LLaVA-OneVision-2.5-4B-Instruct`

- **Date (UTC):** 2026-12-30
- **Model pinned revision:** `lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct` @ `48f1ffbb71b92c27bb5be92d91932fe69cc7cf11` (`Apache-2.0`)
- **Upstream code pin:** `EvolvingLMMs-Lab/LLaVA-OneVision-2.5` @ `63bf53d74b16199c431b77bc527ed2c2e7653f19` (`MIT`)
- **Scope / Safety:** Metadata-only offline inspection (`config.json`, `preprocessor_config.json`, `tokenizer_config.json`, `chat_template.jinja`, `model.safetensors.index.json`; ~78 KiB total). Zero model weight downloads, zero remote code execution.

## 1. Decision — **CONDITIONAL HOLD (Do Not Acquire 9.79 GiB BF16 Weights for 1× B70 Studio Yet)**

| Gate | Status | Finding |
|---|---|---|
| **Language trunk reuse (`qwen3_5_text`)** | **COMPATIBLE** | Exact architectural match to Arcane's native Qwen3.5-4B text trunk (`32` layers = `24` GDN `linear_attention` + `8` `full_attention` every 4th layer, `H=2560`, `FF=9216`, `16Q/4KV D=256`, `attn_output_gate=true`, GDN `16K/32V D=128` `conv_k=4` FP32 state, `vocab=248320`, `tie_word_embeddings=false`, interleaved M-RoPE `[11, 11, 10]` `partial_rotary_factor=0.25`, `rope_theta=1e7`). |
| **MTP speculation head** | **ABSENT IN WEIGHTS** | `config.json` declares `mtp_num_hidden_layers: 1`, **but `model.safetensors.index.json` contains `0` MTP tensors** (`724` total tensors: `427` LM + `297` visual). Speculative MTP cannot be used on this pin. |
| **Vision tower (`onevision_encoder`)** | **NEW PROJECTOR REQUIRED** | **Not drop-in compatible** with `arcane/src/models/qwen35_vision.hpp`: `24`-layer ViT (`H=1024`, `FF=4096`, `16` heads, `gelu`, `layer_norm_pre` + bias LayerNorms, `patch_size=16`, no DeepStack) with **`temporal_patch_size=1`** (vs Qwen3.5-VL `2`) and **`spatial_merge_size=3`** (`3×3=9` patches → `merger.mlp.0` `9216→2560`, vs Qwen3.5-VL `2×2=4`), plus CLIP RGB normalization (`mean=[0.48145, 0.45783, 0.40821]`, `std=[0.26863, 0.26130, 0.27578]`, `default_to_square=true`). |
| **Codec / Streaming protocol** | **CUSTOM PREPROCESSOR** | `preprocessor_config.json["codec"]` specifies `strategy="adaptive_pwindow"`, `target_canvas=64`, `num_sampled_frames=512`, `patch=16`, `block_size=3`, `max_pixels=313600`, `canvas_format="png"`. `chat_template.jinja` adds `streaming=True` default system prompt (`"You are a real-time streaming video assistant."`) and per-frame `"<T.T seconds>"` prefixes immediately before `<|vision_start|><|image_pad|><|vision_end|>`. Special IDs: `eos=248044`, `vision_start=248053`, `vision_end=248054`, `image=248056`, `video=248057`. |
| **1× 32 GiB B70 Studio Co-Residency** | **FAILS IN BF16 WITH 3-MODEL STUDIO** | BF16 checkpoint weights alone = `10,506,179,584 B` (`9.785 GiB` / `10,019 MiB`). With FP16 KV (`32,768 B/tok/slot` → `512 MiB` @ 16K / `1,024 MiB` @ 32K) + 24-layer FP32 GDN state + ViT workspace (~`0.8–1.0 GiB`), total footprint is **`~11.4–12.0 GiB`** (16K–32K). On a `32,656 MiB` B70 (`1,536 MiB` hard reserve + margin), Muse (`14,336 MiB`) + Qwen3-4B translator (`8,192 MiB`) leave only **`8,592 MiB`**, so BF16 LLaVA-OV-2.5 cannot co-reside in the 3-model Studio layout without evicting the translator or quantizing the LM trunk (`Q4_K_M` ~`2.8 GiB` + FP16 `onevision_encoder` ~`0.9 GiB` ≈ `~4.5 GiB` total). |

## 2. Exact Architecture & Tensor Comparison vs Arcane Native Vision Paths

| Dimension | `LLaVA-OneVision-2.5-4B` (`48f1ffbb71`) | Arcane Native `Qwen3.5-4B` Vision (`qwen35_vision.hpp`) | Arcane Native `Gemma-4` / `LFM2-VL` (`gemma4_vision.hpp` / `lfm3_vision.hpp`) |
|---|---|---|---|
| **Weight format** | 3× BF16 safetensors (`10.51 GB`, `724` tensors) | GGUF (`Q4_K_M` `~2.8 GiB`) + F16 mmproj | GGUF (`Q8_0`/`Q4_K_M`) + F16/Q8 mmproj (already on disk) |
| **LM trunk** | `qwen3_5_text` 32L (`24` GDN + `8` Full Attn), `H=2560`, `FF=9216`, `16Q/4KV D=256` | Same `qwen35` native Xe2/Xe-LPG trunk | Native `gemma4` / `lfm2` Xe2/Xe-LPG trunks |
| **M-RoPE** | Interleaved `[11, 11, 10]`, `partial_rotary_factor=0.25`, `theta=1e7` | Native `MropePlanner` + `mrope_axis(i, 11, 11, 10, 0, true)` (`qwen35_vision.hpp:1035`) | 1D/native per-arch RoPE |
| **Vision encoder** | `onevision_encoder` 24L ViT (`H=1024`, `FF=4096`, `16` heads, GELU, `layernorm_pre`, `patch=16`, `temporal_patch=1`, `spatial_merge=3`) | Qwen3-VL ViT (`temporal_patch=2`, `spatial_merge=2`, `[0.5, 0.5, 0.5]` norm) | SigLIP / Gemma-4 ViT (live-verified on Xe2 & Xe-LPG today) |
| **Vision tensor prefix** | `model.visual.{embeddings.patch_embedding, layernorm_pre, encoder.layers.0..23, merger.{ln_q, mlp.0, mlp.2}}` (`297` tensors) | GGUF `v.*` mmproj tensors | GGUF `v.*` mmproj tensors |
| **DeepStack** | None (`0` tensors) | None (explicitly guarded) | None |
| **Streaming protocol** | `adaptive_pwindow` codec canvas (`target_canvas=64`, `max_pixels=313600`) + `"<T.T seconds>"` timestamps + `streaming=True` system prompt | Native `V` frame-burst / `I` image wire protocol in `universal_server.py` | Native `I` image wire protocol in `universal_server.py` |
| **MTP weights present** | **No (`0` tensors)** despite `mtp_num_hidden_layers=1` in config | Optional where shipped | N/A |

## 3. Live Local Vision E2E Verification in Arcane Studio (Shipped Today — Wave E)

During Wave E, we also wired first-class `vision_path` support directly into Studio residency (`arcane/serve/residency.py` `ModelSpec.vision_path`, `models_list()` `vision` + `input_modalities`, `health_summary()` `capabilities.vision`) and `arcane/serve/universal_server.py` (`_studio_engine_options`, `_studio_spawn_fn`, `_studio_get`, `_studio_show`), plus native Studio multi-model vision discovery in `arcane-desktop` (`src/ArcaneServer.cs`).

**Live hardware verification on AI-5090 (Windows 11, Intel Core Ultra 7 265K + Xe-LPG):**
- **Stack:** Real `universal_server.py --studio-config` + real `arcane.exe` (`Xe-LPG`) + real `LFM2-VL-1.6B-Q8_0.gguf` + `mmproj-LFM2-VL-1.6B-F16.gguf` (`ctx=4096`, `kv=f16`, `mode=lossless`, Bearer auth + `https://socialstream.ninja` CORS/PNA).
- **Cold Studio startup + pinned vision load:** `4,451.74 ms`.
- **Discovery:** `/health` reported `studio: true`, `capabilities.vision: true`, `models["lfm2-vl-1.6b"].vision: true`; `/v1/models` reported `input_modalities: ["text", "image"]`.
- **Deterministic greedy (`temperature=0`) multimodal turns (`224×224` PPM `image_url`, routed by `model: "vision"`):**
  - Red image → `"Red"` (`86` prompt tokens); text follow-up without re-sending image → `"Red"` (`1,011.78 ms`).
  - Blue image → `"Blue"` (`86` prompt tokens); text follow-up without re-sending image → `"Blue"` (`1,000.18 ms`).
- **Cleanup:** `0` leaked `arcane-img-*` staging files, `0` orphan `arcane.exe` processes.

## 4. Recommended Next Path for North Star #2 (Local Vision)

1. **Immediate (Shipped & Live-Verified Today — Wave E):** Use Arcane's already-working native vision stack (`universal_server.py` `--studio-config` `vision_path` / `--vision` + `image_url` / `video_url` + `--vision-helper`) with existing local GGUF+mmproj models (`LFM2-VL-1.6B`, `Qwen3.5-4B` vision, `Gemma-4` vision, `Muse-Vision`) so Studio and Arcane Desktop have working low-latency local screen/webcam vision immediately without waiting on a new ViT port.
2. **Future Admission Trigger for `LLaVA-OneVision-2.5-4B` (only if codec streaming is prioritized):**
   - Convert `model.language_model.*` (`qwen3_5_text`) to `Q4_K_M`/`Q8_0` GGUF and `model.visual.*` (`onevision_encoder`) to a `temporal_patch_size=1, spatial_merge_size=3` GGUF mmproj (keeping total Studio co-residency footprint `<= 5 GiB` so Muse + Translator + Vision all fit on 1× B70).
   - Add a clean-room `onevision_encoder` path (`layernorm_pre`, CLIP norm, `3×3` merger, `temporal_patch=1`) plus an optional host-side `adaptive_pwindow` frame selector feeding Arcane's existing `MropePlanner` (`[11, 11, 10]`).
