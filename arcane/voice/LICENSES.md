# Arcane Voice — Model Weights, Lexicon & Licensing Manifest

All Arcane Voice runtime code (`arcane/voice/`) is clean-room C++20 with **zero third-party runtime dependencies** (stdlib + POSIX + optional runtime-dispatched AVX2/FMA/F16C intrinsics only; zero `openvino`, `onnxruntime`, `soundfile`, `numpy`, `torch`, `spacy`, `ffmpeg`, `espeak-ng`, `whisper.cpp`, `sherpa-onnx`, zero `mmap`, zero AVX-512).

All downloaded weights live strictly outside git under `/mnt/raid-models/models/voice/`.

| Component | Upstream Source | Format | SPDX License | Commercial Use | SHA-256 |
|---|---|---|---|---|---|
| **CMUdict** (`cmudict.dict`) | `https://github.com/cmusphinx/cmudict` (`master`, 135,166 entries) | Plain text | `BSD-2-Clause` | Unrestricted (**retain CMU copyright notice and conditions in all copies/redistributions**) | `81917843c7f44ce2b094ac63873c2c7a4cf802040792c455ba3ca406891c3d22` |
| **Kokoro-82M** (`kokoro-v1_0.safetensors`, 312 MiB) | `https://huggingface.co/rsxdalv/Kokoro-82M-safetensors` (conversion of `hexgrad/Kokoro-82M`) | SafeTensors (`548` pure `F32` tensors) | `Apache-2.0` | Unrestricted | `a58fd93e954f4d2db08f4ae37cfbcaa2cd66d6ec1921ba59c3578d7817ef8580` |
| **Kokoro `config.json`** (2.4 KiB) | `https://huggingface.co/hexgrad/Kokoro-82M/blob/main/config.json` (`rsxdalv/Kokoro-82M-safetensors/config.json`) | JSON (`vocab`, `plbert`, `istftnet`) | `Apache-2.0` | Unrestricted | `5abb01e2403b072bf03d04fde160443e209d7a0dad49a423be15196b9b43c17f` |
| **Kokoro Voice `af_heart`** (511 KiB) | `rsxdalv/Kokoro-82M-safetensors` → `voices/af_heart.safetensors` | SafeTensors (`F32 [510, 1, 256]`) | `Apache-2.0` | Unrestricted | `7d1c78f468c8f8541ce593bbce223889f8f87e00bfdd705bf4b8e5f2b6382963` |
| **Kokoro Voice `af_bella`** (511 KiB) | `rsxdalv/Kokoro-82M-safetensors` → `voices/af_bella.safetensors` | SafeTensors (`F32 [510, 1, 256]`) | `Apache-2.0` | Unrestricted | `f7dc8d4b6b2310c66d6cd9ac1c95953f9637a7599d24c365f3bb4893e9414e80` |
| **Kokoro Voice `am_adam`** (511 KiB) | `rsxdalv/Kokoro-82M-safetensors` → `voices/am_adam.safetensors` | SafeTensors (`F32 [510, 1, 256]`) | `Apache-2.0` | Unrestricted | `8149e218e5998b0def88510245ed9e9e9ef0e43f1891c790a3b01b4e0aec6f76` |
| **Silero VAD v6.3** (`silero_vad_16k.safetensors`, 1.2 MiB) | `https://github.com/snakers4/silero-vad/blob/v6.3/src/silero_vad/data/silero_vad_16k.safetensors` | SafeTensors (`15` pure `F32` tensors) | `MIT` | Unrestricted (retain MIT copyright/permission notice below) | `64cf7fecff23d5f1c4053940a94290b21959efae78b32b6e535f69758591797d` |
| **Whisper Tiny EN** (`model.safetensors`, 145 MiB) | `https://huggingface.co/openai/whisper-tiny.en` | SafeTensors (official HF release) | `Apache-2.0` | Unrestricted | `db59695928ded6043adaef491a53ef4e12da9611184d77c53baa691a60b958ad` |

### Exact checkpoint identity notes
- **Silero VAD v6.3:** the staged `silero_vad_16k.safetensors` has Git blob SHA-1 **`060928077315b47a43d9793aafc5f31b31a46a33`**, matching official `snakers4/silero-vad` tag **`v6.3`** (`src/silero_vad/data/silero_vad_16k.safetensors`) byte-for-byte. It is **not** the older v5 checkpoint. The C++ forward pass in `vad_silero.hpp` implements official v6.3 `tinygrad_model.py` (16 kHz, 512-sample window, 64-sample context, STFT k=256/s=128, 4 conv layers, single LSTMCell, final 1x1 conv + sigmoid). The on-disk directory name `silero-vad-v5/` and C++ class name `SileroV5Runner` (with `using SileroVadRunner = SileroV5Runner;` alias) are retained for path/API compatibility only. Upstream model code and weights license file: `silero-vad-v5/LICENSE` (SHA-256 `2e63e9a38b6e8fc0c7bc37ce174caca1862870856c6daf5697cfb785e925520b`).
- **CMUdict notice requirement:** BSD-2-Clause requires both the source and binary forms of `cmudict.dict` (and redistributions of the converted lexicon) to reproduce the copyright notice, conditions, and disclaimer below (also shipped at `cmudict/LICENSE`, SHA-256 `bd4ce8e44170a5f9f481310ca85c51de3c4f851a65e679b40e603b143bd3542a`). Commercial redistribution or packaging that ships CMUdict or derived phoneme tables must include this notice.
- **Kokoro:** upstream weights/code are Apache-2.0 (`hexgrad/Kokoro-82M`); the local Apache-2.0 text is retained at `kokoro-82m/LICENSE` (SHA-256 `0d542e0c8804e39aa7f37eb00da5a762149dc682d7829451287e11b938e94594`).

## Required third-party notices

### Silero VAD v6.3 — MIT License

```text
MIT License

Copyright (c) 2020-present Silero Team

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### CMUdict — BSD-2-Clause License

```text
Copyright (C) 1993-2015 Carnegie Mellon University. All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.
   The contents of this file are deemed to be source code.

2. Redistributions in binary form must reproduce the above copyright
   notice, this list of conditions and the following disclaimer in
   the documentation and/or other materials provided with the
   distribution.

This work was supported in part by funding from the Defense Advanced
Research Projects Agency, the Office of Naval Research and the National
Science Foundation of the United States of America, and by member
companies of the Carnegie Mellon Sphinx Speech Consortium. We acknowledge
the contributions of many volunteers to the expansion and improvement of
this dictionary.

THIS SOFTWARE IS PROVIDED BY CARNEGIE MELLON UNIVERSITY ``AS IS'' AND
ANY EXPRESSED OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO,
THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR
PURPOSE ARE DISCLAIMED.  IN NO EVENT SHALL CARNEGIE MELLON UNIVERSITY
NOR ITS EMPLOYEES BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
```

## Explicitly Excluded Models / Dependencies
- **`espeak-ng`** (GPLv3) — replaced by clean-room C++20 `arcane/voice/g2p_en.hpp` + BSD-2-Clause CMUdict.
- **Legacy non-streaming non-English Moonshine** (`Moonshine Community License`, `<$1M` annual revenue cap & registration) — excluded.
- **`onnxruntime`, `openvino`, `torch`, `numpy`, `soundfile`, `spacy`, `ffmpeg`, `whisper.cpp`, `sherpa-onnx`** — excluded.
