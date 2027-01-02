# Source Registry

Created: 2026-06-20

Use this as the source list for future digging. Keep sources here even when a
lead is later rejected, but mark the status and reason.

## B70, Arc and XPU repository directory

Last checked 2026-12-27. Start with the table for the problem you are working on. Each entry links to the people who publish the code, patches, recipes or measurements. Hardware and precision vary across projects. For results reproduced by this lab, see the evidence level in the [community contribution index](../../community/README.md). The [November project survey](../../notes/2026-11-25-ideas-from-recent-b70-repos.md), [December 6 project survey](../../notes/2026-12-06-repo-survey-and-wave8h-ideas.md), [December 14 competitor radar](../../notes/2026-12-14-competitor-and-community-radar.md), and [December 20 third-party delta radar](../../notes/2026-12-20-third-party-repo-optimization-radar.md) record individual ideas and which ones the lab subsequently tried.

[vLLM on Intel](#vllm-on-intel-gpus) · [llama.cpp and native engines](#llamacpp-speculative-decoding-and-model-specific-engines) · [Quantization, offload and video](#quantization-expert-offload-and-video) · [Benchmarks and recipes](#benchmarks-recipes-and-build-notes) · [Upstream kernels and runtimes](#upstream-kernels-runtimes-and-tools)

### vLLM on Intel GPUs

| What to look for | Repositories |
| --- | --- |
| Intel’s Arc serving stack. The `vllm/` directory contains model recipes, patches, custom ESIMD kernels, tests and container builds. For the upstream implementation, follow the XPU installation and dependency notes. | [Intel LLM Scaler for vLLM](https://github.com/intel/llm-scaler/tree/main/vllm) · [Upstream vLLM XPU](https://github.com/vllm-project/vllm/blob/main/docs/getting_started/installation/gpu.xpu.inc.md) |
| GPU implementations of attention, MoE, quantized linear layers and recurrent kernels. The lab’s fork audit identifies specific changes, such as Jason Boukheir’s GDN metadata work; recent upstream PRs (#749/#750/#764) cover SYCL HiSparse/indexer ops and Xe2 sink flash-attention. | [vLLM XPU kernels](https://github.com/vllm-project/vllm-xpu-kernels) · [jasonboukheir’s fork](https://github.com/jasonboukheir/vllm-xpu-kernels) · [dated fork audit](fork-audit-2026-06-20.md) |
| B70 serving patches. Arcitech carries GGUF SYCL, INT4 MoE and speculative decoding. Crazydart tracks multi-Arc changes against upstream. MikkoP88 documents dual-B70 graph replay and hybrid KV caching. | [arcitech-psp/vllm-xpu-arc](https://github.com/arcitech-psp/vllm-xpu-arc) · [crazydart/vllm-b70](https://github.com/crazydart/vllm-b70) · [MikkoP88/vllm-arc](https://github.com/MikkoP88/vllm-arc) |
| Speculative decoding and Qwen deployment. Look for model packs and tuning notes, sparse attention, and single-card GPTQ/MTP recipes. | [wu1ff/B70-LLM-Controller](https://github.com/wu1ff/B70-LLM-Controller) · [NoobBandi/Qwen3.8-QSA-vLLM-XPU](https://github.com/NoobBandi/Qwen3.8-QSA-vLLM-XPU) · [MikeCaldera’s Qwen vLLM recipe](https://github.com/MikeCaldera/intel-arc-pro-b70-qwen38-vllm) · [riceharvest/b70-qwen38-cookbook](https://github.com/riceharvest/b70-qwen38-cookbook) |
| Multi-card deployment and tensor parallelism. Sources cover four-card Qwen serving, dual-card MTP, driver and Triton integration, and a two-B65 comparison. | [chriswagner-ai’s multi-GPU guide](https://github.com/chriswagner-ai/intel-arc-b70-vllm-multi-gpu) · [Lumnus/b70-flash-next](https://github.com/Lumnus/b70-flash-next) · [RagingNoper/qwen36-b70](https://github.com/RagingNoper/qwen36-b70) · [rmacy/qwen36-b70-mtp2](https://github.com/rmacy/qwen36-b70-mtp2) · [ageladek’s B65 notes](https://github.com/ageladek/intel-arc-pro-b65-vllm-upgrade-journey) |
| Further implementation and packaging comparisons. INT8 and MoE patches, a W4G32/MTP2 validation setup, Intel’s archived container build history, and a Lunar Lake Arc 140V port. | [devan-carlin’s Arc vLLM patches](https://github.com/devan-carlin/arc-b70-vllm-optimized) · [thomas-hiddenpeak/intel-xpu-vllm](https://github.com/thomas-hiddenpeak/intel-xpu-vllm) · [Intel vLLM container history](https://github.com/intel/ai-containers/blob/main/vllm/xpu.md) · [alpha2beta/vllm.xpu](https://github.com/alpha2beta/vllm.xpu) |

Additional vLLM builds cover Nix packaging, a two-card text and image stack, and a French-language B70 guide with throughput and correctness checks. [jasonboukheir/vllm-xpu-nix](https://github.com/jasonboukheir/vllm-xpu-nix) · [bklinkradt/arc-b70-llm-stack](https://github.com/bklinkradt/arc-b70-llm-stack) · [Mirrdhyn/b70-vllm-xpu](https://github.com/Mirrdhyn/b70-vllm-xpu)

### llama.cpp, speculative decoding and model-specific engines

| What to look for | Repositories |
| --- | --- |
| GGUF and SYCL. Upstream documents supported build options. mndodd’s fork carries Intel-specific Q8 work. ljedrz’s fork contains the long-prompt key split and the Q8 row-tail change from issue #87. | [llama.cpp SYCL](https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md) · [mndodd/llama.cpp](https://github.com/mndodd/llama.cpp/tree/intel-sycl-optimization) · [ljedrz/llama.cpp](https://github.com/ljedrz/llama.cpp) · [pinned #87 review and proposed tests](../../community/ljedrz-inkling2-sycl/STATUS.md) |
| B70 patch series and kernels. Look for expert caching and attention masks in arcint, prompt snapshots in otaliptus’s patch series, and documented cherry-picks in Hal9000AIML’s collection. | [marfrit/arcint](https://github.com/marfrit/arcint) · [otaliptus/b70-llm-notes](https://github.com/otaliptus/b70-llm-notes) · [Hal9000AIML’s GPU fixes](https://github.com/Hal9000AIML/arc-pro-b70-ubuntu-gpu-speedup-bugfixes) |
| Inkling and DSpark. Compare native SYCL attention and expert offload, an ArcAngel variant, and a suffix-lookup drafter. | [itstxl/arcangel](https://github.com/itstxl/arcangel) · [Furthen64/arcangel_fayt](https://github.com/Furthen64/arcangel_fayt) · [arcitech-psp/inkling-arc](https://github.com/arcitech-psp/inkling-arc) |
| Inkling in vLLM. Compare B70 serving, native SYCL/EXL3, and dndnglmw’s two-B65 port with TP2 and native NVFP4/MXFP8 experts. | [mgaruccio/vllm-inkling2-xpu](https://github.com/mgaruccio/vllm-inkling2-xpu) · [Danmoreng’s Inkling port](https://github.com/Danmoreng/intel-b70-inkling2-mini-vllm) · [dndnglmw/inkling2-xpu](https://github.com/dndnglmw/inkling2-xpu) |
| Native engines. MachX has model-specific SYCL/XMX and multi-card paths. c0ven (`PR #265–#277` Dec 14: chunked FP16 XMX WY Qwen4 GDN prefill + 0-spill SLM-Q Qwen4 attention), inferzero, and SergiioB’s xe-serve (plus `gee456/xe-serve-xe3` tracking Xe3, and `v0.15.0-rc.4` Dec 14 with DeepSeek-V4.1-Flash, XMX BF16 indexer/attention, `XeBit4.2`, and `0 B` spill AOT checks) use Level Zero + OpenCL C directly (no SYCL). Xenithium (now with Arc Pro B50 and client-disconnect media cancellation) and its Qwen4/B70 fork b-line (`v1.0.0`) use SYCL + recorded command-buffer graphs + DFlash-2/DDTree. TensorFold (Zig + OpenCL C/Level Zero XPU) and its active B70 PR forks (tolewis, supernovae) target B70 Qwen4 ("Flash Next"). GRIMOIRE targets B70 and LarcXe targets hybrid MoE on Arc. | [SergiioB/xe-serve](https://github.com/SergiioB/xe-serve) · [gee456/xe-serve-xe3](https://github.com/gee456/xe-serve-xe3) · [ashhart/TensorFold](https://github.com/ashhart/TensorFold) · [tolewis/TensorFold](https://github.com/tolewis/TensorFold) · [supernovae/TensorFold](https://github.com/supernovae/TensorFold) · [Niluthon/Xenithium](https://github.com/Niluthon/Xenithium) · [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line) · [Red-Weasel/machx-inference-engine](https://github.com/Red-Weasel/machx-inference-engine) · [avra-m3/c0ven](https://github.com/avra-m3/c0ven) · [doopeworld/GRIMOIRE](https://github.com/doopeworld/GRIMOIRE) · [lact-lab/LarcXe](https://github.com/lact-lab/LarcXe) · [rizagp/inferzero](https://github.com/rizagp/inferzero) |
| Strata family and alternate serving stacks. Check the backend for each kernel or measurement. The upstream engine includes multiple backends, XeStrata has separate ports, and the Windows port documents B70 operation. | [Niko1221/Strata](https://github.com/Niko1221/Strata) · [MistVVK/XeStrata](https://github.com/MistVVK/XeStrata) · [rakutuki/XeStrata-win-Arc](https://github.com/rakutuki/XeStrata-win-Arc) · [labscommunity/cascadia](https://github.com/labscommunity/cascadia) |
| Other model-specific examples. DeepSeek with host RAM on B70, experimental 8× B70 TP8 + dual-EPYC host-RAM expert streaming on DeepSeek-V4.1-Flash-1214 (`UD-Q4_K_XL` / `MXFP4` with score-adaptive `5 → 3` DSpark verify narrowing `gate88.hpp`, Level Zero BCS copy engine `bcs115.inc`, and MXFP4 FP16 hi/lo residual DPAS `dpas42.hpp`), sparse MoE reorder in llama.cpp, and ternary SYCL/XMX on B580. | [dingyiyuan/poorseek](https://github.com/dingyiyuan/poorseek) · [gh14rekt/deepseek-v41-b70-epyc](https://github.com/gh14rekt/deepseek-v41-b70-epyc) · [newjordan/NexN2-B70-Turbo](https://github.com/newjordan/NexN2-B70-Turbo) · [Torchit1/llama.cpp](https://github.com/Torchit1/llama.cpp) |

For Strata branch archaeology, the lab has also examined Intel-oriented forks. Start with the branch diff for the model of interest. [hotschmoe/Strata](https://github.com/hotschmoe/Strata) · [maxfridbe/Strata_B70](https://github.com/maxfridbe/Strata_B70) · [avra-m3/strata-intel](https://github.com/avra-m3/strata-intel) · [akapug/XeStrata](https://github.com/akapug/XeStrata)

### Quantization, expert offload and video

| What to look for | Repositories |
| --- | --- |
| EXL3 and expert tiers. Trellis integrates with vLLM and SGLang. Compare its archived exl3xpu predecessor, the mixed-bit extension, and routed experts staged from NVMe on B70. | [sybil-solutions/trellis-serve](https://github.com/sybil-solutions/trellis-serve) · [sybil-solutions/exl3xpu](https://github.com/sybil-solutions/exl3xpu) · [SergiioB/exl3xpu-mixedk](https://github.com/SergiioB/exl3xpu-mixedk) · [Qwen Flash-Next offload](https://github.com/sybil-solutions/qwen38-flash-next-b70-offload) · [horvay’s GLM offload](https://github.com/horvay/b70-glm53-flash) |
| Weight and KV formats. Intel AutoRound produces weight quantizations. `b70-soft-mxfp4` implements 128-GRF `0 B`-spill software OCP `MXFP4`/`MXFP8` on B70 (`.st.uc` weight streaming at 97% GDDR6 peak, 16-channel striped MXFP4 + FP16 subnormal `E2M1` unpack, single-rounded FP32 `inv_sqrt`, and 3-tier `510 GB` DeepSeek-V4.1-Flash offload). XeFP4 has an OpenCL/XMX execution path. TurboQuant-XPU changes KV precision. Compare accuracy and memory at the same context depth. | [intel/auto-round](https://github.com/intel/auto-round) · [WaterBongo/b70-soft-mxfp4](https://github.com/WaterBongo/b70-soft-mxfp4) · [kinoqdev/XeFP4](https://github.com/kinoqdev/XeFP4) · [bryanvine/turboquant-xpu](https://github.com/bryanvine/turboquant-xpu) |
| Image, video and audio. Compare MiniMax H3 device placement, ComfyUI XPU kernels and pinned memory, and native Intel implementations. | [PMZFX/minimax-h3-intel-xpu](https://github.com/PMZFX/minimax-h3-intel-xpu) · [SergiioB’s video cookbook](https://github.com/SergiioB/intel-arc-pro-b70-videogen-cookbook) · [igerry/comfyui-b70-xpu](https://github.com/igerry/comfyui-b70-xpu) · [horvay/b70](https://github.com/horvay/b70) · [maxfridbe/nextsycl](https://github.com/maxfridbe/nextsycl) |

The Qwen Flash-Next offload snapshot above and horvay’s earlier multi-model offload collection are archived. Both retain model layouts and experiments useful for comparing VRAM, RAM and NVMe placement. [horvay/b70-inference](https://github.com/horvay/b70-inference)

### Benchmarks, recipes and build notes

| What to look for | Repositories |
| --- | --- |
| **bosd’s TRX50 lab.** Dual-B70 SYCL/Vulkan comparisons, wall-power tokens per joule, and B60/B70 placement. PMZFX maintains a separate corpus covering LLMs, video and dual-GPU scaling. | [bosd/trx50-arc-b70-benchmarks](https://github.com/bosd/trx50-arc-b70-benchmarks) · [bosd’s field reports in this lab](../../community/field-reports/bosd/trx50-2xb70/README.md) · [PMZFX/intel-arc-pro-b70-benchmarks](https://github.com/PMZFX/intel-arc-pro-b70-benchmarks) |
| Cookbooks, benchmark harnesses and tuning logs. Find commands and model identities in the original repos. For SergiioB’s GPTQ work, the lab’s intake records the local quality outcome. | [SergiioB’s inference cookbook](https://github.com/SergiioB/intel-arc-pro-b70-inference-cookbook) · [lab review](../../community/sergiiob-qwen38-27b-vllm-xpu/STATUS.md) · [dominick253/b70-benchmark-lab](https://github.com/dominick253/b70-benchmark-lab) · [Furthen64/b70-lab](https://github.com/Furthen64/b70-lab) · [joshdev-de’s Qwen comparisons](https://github.com/joshdev-de/qwen38-arc-pro-b70) |
| Serving harnesses and working configurations. Flash-Next llama.cpp, the archived Qwen Docker repo formerly under 0xSero, Muse Glimmer with DFlash, and host-level inference research. | [bbeartheancient/flashnext-harness](https://github.com/bbeartheancient/flashnext-harness) · [sybil-solutions/qwen38-b70](https://github.com/sybil-solutions/qwen38-b70) · [mgaruccio/muse-glimmer-b70](https://github.com/mgaruccio/muse-glimmer-b70) · [mgaruccio/b70-inference](https://github.com/mgaruccio/b70-inference) |
| Deployment and multi-GPU experiments. B70 toolboxes and SYCL builds, Ubuntu/WSL2 setup, Ollama’s model-reload path on Xe, dual-card TP, and transfer measurements. | [kyuz0’s B70 toolboxes](https://github.com/kyuz0/intel-b70-ai-toolboxes) · [snailium’s llama.cpp build](https://github.com/snailium/llama.cpp-sycl-intel-b70) · [Hal9000AIML Ubuntu](https://github.com/Hal9000AIML/arc-pro-b70-inference-setup-ubuntu-server) · [Hal9000AIML Windows](https://github.com/Hal9000AIML/arc-pro-b70-inference-setup-windows) · [Dkirk25/ollama-intel-sycl](https://github.com/Dkirk25/ollama-intel-sycl) · [TSUMUGI-XE/b70-dual-tp2](https://github.com/TSUMUGI-XE/b70-dual-tp2) · [akapug/homelab-atlas](https://github.com/akapug/homelab-atlas) |
| More projects, technique libraries and benchmark tools. `lxe/inference-optimization` is a searchable 824-technique CC0 corpus (with read-only JSON API) covering GDN, MoE, speculative decoding, quantization, attention, KV cache, and serving (including failed leads and conditions). Riceharvest maintains an independent B70 directory and benchmark harness. Edagher92-coder publishes Vulkan tuning and evaluations across Arc models. Supernovae maintains Intel Arc inference and training labs covering Qwen4, TensorFold, Tessera, and vLLM on B70. | [lxe/inference-optimization](https://github.com/lxe/inference-optimization) ([web/API](https://inference-optimization.lxe.co/)) · [riceharvest/awesome-b70](https://github.com/riceharvest/awesome-b70) · [riceharvest/b70-bench](https://github.com/riceharvest/b70-bench) · [edagher92-coder/arc-llm-lab](https://github.com/edagher92-coder/arc-llm-lab) · [supernovae/intel-arc-inference-lab](https://github.com/supernovae/intel-arc-inference-lab) · [supernovae/intel-arc-training-lab](https://github.com/supernovae/intel-arc-training-lab) |

For builds and measurement setup, see the bundled B70 SYCL/Vulkan binaries, read-only driver and PCIe checks, USB4 eGPU setup, and B50/B70 inference and power logs. [riceharvest/b70-llama-builds](https://github.com/riceharvest/b70-llama-builds) · [riceharvest/b70-doctor](https://github.com/riceharvest/b70-doctor) · [jeffgrover/b70-setup](https://github.com/jeffgrover/b70-setup) · [lygsam75-buddy/intel-arc-local-ai](https://github.com/lygsam75-buddy/intel-arc-local-ai)

### Upstream kernels, runtimes and tools

| What to look for | Repositories |
| --- | --- |
| XPU operator implementations, graph compilation and inference. OpenVINO’s Intel GPU plugin and GenAI pipeline are useful comparisons. IPEX and IPEX-LLM are archived sources for older Arc recipes. | [PyTorch](https://github.com/pytorch/pytorch) · [Intel torch-xpu-ops](https://github.com/intel/torch-xpu-ops) · [OpenVINO](https://github.com/openvinotoolkit/openvino) · [OpenVINO GenAI](https://github.com/openvinotoolkit/openvino.genai) · [IPEX](https://github.com/intel/intel-extension-for-pytorch) · [IPEX-LLM](https://github.com/intel/ipex-llm) |
| Matrix engines and kernel generation. Compare Triton lowering, SYCL matrix templates, and the primitive implementations used by higher-level frameworks. | [Intel XPU Triton backend](https://github.com/intel/intel-xpu-backend-for-triton) · [Intel SYCL-TLA](https://github.com/intel/sycl-tla) · [oneDNN](https://github.com/uxlfoundation/oneDNN) · [Intel LLVM/SYCL](https://github.com/intel/llvm) |
| GPU runtime, compiler and collectives. Follow these when queue submission, generated code, allocation, peer copies or multi-GPU synchronization dominate the profile. | [Intel Compute Runtime](https://github.com/intel/compute-runtime) · [Intel Graphics Compiler](https://github.com/intel/intel-graphics-compiler) · [oneCCL](https://github.com/uxlfoundation/oneCCL) · [Unified Runtime](https://github.com/oneapi-src/unified-runtime) |

For serving integrations and model-level examples, see SGLang, vLLM-Omni, Intel’s B-series demo notebooks and the community OpenVINO Gemma 4 toolkit. [SGLang](https://github.com/sgl-project/sglang) · [vLLM-Omni](https://github.com/vllm-project/vllm-omni) · [Intel XPU AI demos](https://github.com/intel/intel-xpu-ai-demos) · [Wondernuttz/OpenVino-For-Gemma-4](https://github.com/Wondernuttz/OpenVino-For-Gemma-4)

To add a source, link the upstream repository or the fork and branch carrying the change. Name the GPU, workload and technique, and link a commit or lab validation when available. Keep contributor measurements attributed to the original project. The dated records below retain the individual issues, commits, measurements and rejected leads behind the directory.

### December 22 candidate additions (external, not reproduced here)

These sources were checked for their published artifact or patch, not for verified
Arcane speed or quality. Keep candidate experiments in the issue tracker, and
use the lane's current handoff and negative-result ledger before implementing.
No outside weight download is implied by a link.

| What to look for | Primary sources |
| --- | --- |
| Target-shared sparse drafting and draft training. AngelSpec/DFly2 shares target KV and sparse positions; DSpine2-b8 adds QSA/GDN target-side state for Qwen4. Acceptance and non-Xe throughput are hypotheses until matched B70 tests. | [Tencent/AngelSpec](https://github.com/Tencent/AngelSpec) · [DFly2 author checkpoint](https://huggingface.co/AngelSlim/DS-V4.1-Flash-DFly2-B6) · [Tencent/DSpine](https://github.com/Tencent/DSpine) · [Qwen4 DSpine2-b8](https://huggingface.co/tencent/Qwen4-35B-A3B-DSpine2-b8) · issues [#576](https://github.com/steveseguin/b70-optimization-lab/issues/576), [#577](https://github.com/steveseguin/b70-optimization-lab/issues/577) |
| Independent draft serialization/implementation reference, Apple Silicon only: DFly2 conversion and target-paired tensor layout. No portable performance claim, no third-party weight download without model-intake approval. | [bitnautlabs/jucee](https://github.com/bitnautlabs/jucee) · [DFly2 GGUF conversion description](https://huggingface.co/jucee/DeepSeek-V4.1-Flash-DFly2) |
| Flint 1.1 model-specific runtime reference; alternative coding-agent candidate. Compare attention sink, SWA/global layout and tool tokenizer/template semantically, not CUDA/Metal kernel speed. | [recursive-oss/rec](https://github.com/recursive-oss/rec) · [official Flint 1.1](https://huggingface.co/RecursiveSI/flint-v1.1) · [Unsloth GGUF](https://huggingface.co/unsloth/flint-v1.1-GGUF) · [#578](https://github.com/steveseguin/b70-optimization-lab/issues/578) |
| Native MXFP4 95B MoE model and related XPU bring-up. Official Mistral Preview reference and open vLLM XPU support; review model-specific license before intake. | [Mistral5-NemoChonk-Preview](https://github.com/mistral/Mistral5-NemoChonk-Preview) · [vLLM #75567](https://github.com/vllm-project/vllm/pull/75567) · [#579](https://github.com/steveseguin/b70-optimization-lab/issues/579) |
| B70 SYCL USB4/eGPU measurements and current llama.cpp b13537 MIT patch set (GLM MLA, indexed-bias prompt attention, shared graphs). Upstream #34061/#34401 now cover Inkling GPU attention/fusions; Dec 20 plain upstream vs patched at ~86K: 502 vs 931 prefill, 44.6 vs 46.6 decode t/s, small cross-build sample. Dec 23 published patch 0008/full-set report gives 945 prefill at ~86K; not isolated. Use matched F16 KV current-upstream control under #87, not obsolete CPU-fallback baseline. Do not copy power-management changes. | [LyriC-spec](https://github.com/LyriC-spec/intel-arc-pro-b70-llm) · [upstream vs patched](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/blob/main/docs/upstream-vs-patched.md) · [b13537 patches](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/tree/main/patches/llama.cpp/b13537) · [#34061](https://github.com/ggml-org/llama.cpp/pull/34061) · [#34401](https://github.com/ggml-org/llama.cpp/pull/34401) |
| Adjacent Xe2 evidence, four B60 (not B70): TP4 Qwen and Mistral 5 Nano XPU, worker visibility, measured failure modes and constrained PCIe topology. Distinguish short-prompt external throughput from verified B70. | [ninabot-ch/intel-arc-pro-benchmarks](https://github.com/ninabot-ch/intel-arc-pro-benchmarks) · [Dec 20 Nano TP4 report](https://github.com/ninabot-ch/intel-arc-pro-benchmarks/blob/main/mistral5-nano-tp4.md) |
| Long-context decode KV staging, shape-specific DPAS direct F16 and retile; open adjacent kernel PRs with B70/B60 results. Do not substitute Q8 for 16-bit KV in the lossless lane. | [llama.cpp #32486](https://github.com/ggml-org/llama.cpp/pull/32486) · [#34832](https://github.com/ggml-org/llama.cpp/pull/34832) · [#35447](https://github.com/ggml-org/llama.cpp/pull/35447) · [#580](https://github.com/steveseguin/b70-optimization-lab/issues/580) |
| Recent native XPU persistent decode/overlap sources on B70. #755 reports TP2 Qwen4 projection/indexer overlap, 8.46 to 7.44 ms/token at 256K, with nonzero attention error; check against existing #135/#373 before proposing further work. #717 MiniCPM5 DSpark comparison also changes Markov pruning, so separate that effect from kernel gains. | [vllm-xpu-kernels #755](https://github.com/vllm-project/vllm-xpu-kernels/pull/755) · [#717](https://github.com/vllm-project/vllm-xpu-kernels/pull/717) |

### December 22 follow-up sweep: new engines and recent optimization deltas

| What to look for | Primary sources |
| --- | --- |
| Native C++/SYCL dual B70 TP, host-USM exchange geometry, segmented weight allocations, and long-context NemoChonk/Qwen4. The reported 12.2 to 8.2 us FP32 exchange is a host-staged mechanism, not a claim about the lab's device-mailbox path. | [NoobBandi/CrocInfer](https://github.com/NoobBandi/CrocInfer) · [Dec 22 all-reduce commit](https://github.com/NoobBandi/CrocInfer/commit/a33ab1dab4c21ed97d57422ce4a9bb6f6bf40745) · [Dec 16 segmented-allocation commit](https://github.com/NoobBandi/CrocInfer/commit/ad7b59d233604740bcdba1e757af7a73ae3a9534) · [#589](https://github.com/steveseguin/b70-optimization-lab/issues/589) |
| B580 native engine derivative that credits b70_engine. Check coalesced host checkpoint restores and subgroup histogram work; its quant/cache choices are not the lab's default and some earlier improvements are derived from Arcane. | [eSlider/arc-engine](https://github.com/eSlider/arc-engine) · [restore #121](https://github.com/eSlider/arc-engine/issues/121) · [reported receipts](https://github.com/eSlider/arc-engine/blob/main/docs/performance.md) · [radix histogram #131](https://github.com/eSlider/arc-engine/issues/131) · [#588](https://github.com/steveseguin/b70-optimization-lab/issues/588) |
| Native NemoChonk Nano on Intel Arc, host expert offload and CPU/GPU overlap. Compare CPU expert residency and target dtype carefully; actual B70/Zen5 results are external, with W8 and quantized KV reported. Add to #579 validation sources, not a second model-intake issue. | [wiesion/NemoChonkXe2](https://github.com/wiesion/NemoChonkXe2) · [design](https://github.com/wiesion/NemoChonkXe2/blob/main/docs/design.md) · [benchmarks](https://github.com/wiesion/NemoChonkXe2/blob/main/docs/benchmarks.md) |
| More native engines and Windows/Xe3 bring-up sources: Rust L0 A770 with host MoE and negative speculative recipes; SYCL XMX expert cache; Windows B-series engine; B390 Vulkan. Link-only, hardware and license differ; verify any permission before incorporating code. | [fdkevin0/XeDeek](https://github.com/fdkevin0/XeDeek) · [pma1970/ARChIE](https://github.com/pma1970/ARChIE) · [rakutuki/ArcHitecture](https://github.com/rakutuki/ArcHitecture) · [aleksgon1/iskra-b390](https://github.com/aleksgon1/iskra-b390) |
| Local offloaded MoE scheduling that budgets actual expert-cache working set; CUDA implementation source, algorithm rather than allocator port. | [ProjectDMX/BigRabbit](https://github.com/ProjectDMX/BigRabbit) · [paper v2](https://arxiv.org/abs/2612.22935v2) · [#583](https://github.com/steveseguin/b70-optimization-lab/issues/583) |
| Dec 22 xe-serve real B70 source deltas: exclusive VRAM/host residency and demand-priority background reads (#400); bit-preserving one-shift FP4 unpack for applicable paths (#397). B580 INT8 host-streaming KV (#334) is not a default precision change; #406 reports greedy divergence under reassociated sums, so only consider independently exact transport changes. | [#400](https://github.com/SergiioB/xe-serve/pull/400) · [#397](https://github.com/SergiioB/xe-serve/pull/397) · [#334](https://github.com/SergiioB/xe-serve/pull/334) · [#406](https://github.com/SergiioB/xe-serve/pull/406) · [#584](https://github.com/steveseguin/b70-optimization-lab/issues/584), [#585](https://github.com/steveseguin/b70-optimization-lab/issues/585) |
| Exact draw-informed proposal-tree selection (do not use relaxed MZE), pre-draft row scheduling, and fairness. The paper results are not B70. | [ZE](https://arxiv.org/abs/2612.25280v1) · [DICE v2](https://arxiv.org/abs/2611.27891v2) · [facebookresearch/ForeSpark](https://github.com/facebookresearch/ForeSpark) · [Cadence](https://arxiv.org/abs/2612.04294) · [#586](https://github.com/steveseguin/b70-optimization-lab/issues/586), [#587](https://github.com/steveseguin/b70-optimization-lab/issues/587) |
| Additional targeted references before a new experiment: December inferzero Q4_K HC mixer compact row layout (B580, only if current Arcane expands the same weights); AMD Muse 1.5 drafter-only activation tests (verify every proposed token, do not change target); and DMTP comparator for #577 rather than a duplicate draft issue. | [inferzero f40c21f6](https://github.com/rizagp/inferzero/commit/f40c21f6) · [franzmoca/muse-glimmer-gufo-extension](https://github.com/franzmoca/muse-glimmer-gufo-extension) · [Piggy12 DMTP checkpoint](https://huggingface.co/Piggy12/Qwen4-35B-A3B-dmtp) |
| Research-only watch: exact CPU expert gating and layer-pipelined host KV offload. TwinCore's native-exact AVX2 results motivate a measured route-locality check if the older packet46 AVX2 miss throughput constraint can be overcome; no reason to repeat its uniform-miss negative. Coda uses self-speculation/full verification and large page-aligned staging, only relevant under real host KV pressure. | [TwinCore](https://arxiv.org/abs/2612.28716) · [Coda](https://arxiv.org/abs/2612.22688) |

### December 22 final qualification pass

| What to look for | Primary sources |
| --- | --- |
| Full trained DFlash2 proposal-block geometry independent of short verifier prefix (AMD report, 64K improvement but no 16K advantage; current Arcane Muse coupling identified). Also Muse drafter-only INT8 activation hypothesis supported by the AMD E1 acceptance test; not target quantization. | [llama.cpp #35503](https://github.com/ggml-org/llama.cpp/pull/35503) · [Muse experiments](https://github.com/franzmoca/muse-glimmer-gufo-extension/blob/main/docs/models/muse-glimmer-1.5-30b/EXPERIMENTS.md) · [#590](https://github.com/steveseguin/b70-optimization-lab/issues/590), [#591](https://github.com/steveseguin/b70-optimization-lab/issues/591) |
| Original Muse fractional INT4 QAT weights, proposed Q4_F mapping preserving group-256 codes/scales/offsets (CPU-only proposed upstream type). Verify actual decoded weight equality before adding a format; no assumption GGUF is broken. | [Meta INT4 artifact](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-INT4) · [llama.cpp #35521](https://github.com/ggml-org/llama.cpp/pull/35521) · [#592](https://github.com/steveseguin/b70-optimization-lab/issues/592) |
| Muse TP4 prefill copy-engine row-lane exchange, actual 4×B60 switch topology reported; published faster wave arm uses lower-precision wire/cache and reassociated reductions. Test only exact-order independent transfer overlap after current Arcane Wave24R profile. | [b-line #75](https://github.com/nxtlvlyt/b-line/pull/75) · [#593](https://github.com/steveseguin/b70-optimization-lab/issues/593) |
| Proposal-only LoRA with shared target and cache, original NVIDIA model zoo includes released Qwen3.8 two-pass and Nemotron 3.5 Lightning; Inkling checkpoint not yet released. Independent Muse llama.cpp prototype has failed parity at multiple depths; explicit fail-closed qualification before treating as useful. | [NVlabs/SoloSpec](https://github.com/NVlabs/SoloSpec) · [paper](https://arxiv.org/abs/2612.23239v1) · [llama.cpp #35316](https://github.com/ggml-org/llama.cpp/pull/35316) · [#594](https://github.com/steveseguin/b70-optimization-lab/issues/594) |
| Qwen4 agent-focused DFlash2 fine-tune with original trained attention-input feature taps; actual B70 author reports agentic gains but mostly flat general prompts or 16-user goodput. Existing #577 comparator, not a fresh architecture or automatic weight intake. | [nxtlvltech/DBlaze-FT-Qwen4-35B-A3B](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B) |
| More ecosystem sources, not proven speedups over Arcane: Xenithium fork host-pinned/NVMe KV, queue overlap and pinned snapshot lifetime; native G31 Vulkan Gemma QAT packing and long-prompt bundled paths; adjacent B65 benchmark ledger; A770 SYCL paged sparse prefill. | [Lumnus/Xenithium](https://github.com/Lumnus/Xenithium) · [xigh/herbert-vk-q4](https://github.com/xigh/herbert-vk-q4) · [fogliaye91-cmd/arc-b65-llm-bench](https://github.com/fogliaye91-cmd/arc-b65-llm-bench) · [notsyncing/sycl-infer](https://github.com/notsyncing/sycl-infer) |
| Candidates screened out or waiting for evidence: inferzero Q4S resident expansion is not present in Arcane's current Qwen4 generic HC upload (raw tensor bytes retained); no speculative compact-layout change justified. CrocInfer segmented allocation note overlaps the Nov 26 negative Inkling `bench_tlb`; only revisit above its tested 12GB range or a measured distinct translation bottleneck. eSlider subgroup aggregation is related to existing #135 K10 and earlier exact replicated histogram work. | [inferzero f40c21f6](https://github.com/rizagp/inferzero/commit/f40c21f6) · [Inkling negative ledger](../../archive/own-xpu-runtime-legacy/inkling2/DO-NOT-REPEAT.md) · [QSA exact histogram result](../../archive/own-xpu-runtime-legacy/research/qsa-select-2/RESULT.md) |

### December 23 scout: new model-specific drafters, sparse attention and screened controls

| What to look for | Primary sources |
| --- | --- |
| Published one-loop Inkling attention LoRA, Apache-2.0: tarat122 has pinned base and weight hashes; B-Line v1.5.1 independently reports a native 31 MB Q8 one-loop implementation (+51–56 MiB total VRAM). Capacity fit, not a short-context speed replacement; distinct adapter identities, external H200/Intel tests only. | [tarat122 adapter](https://huggingface.co/tarat122/inkling-selfspec-p1-draft) · [B-Line v1.5.1](https://github.com/nxtlvlyt/b-line/releases/tag/v1.5.1) · [native implementation](https://github.com/nxtlvlyt/b-line/commit/18685a99b6589d0b785b5893ca6ad90a813e0e2f) · [#623](https://github.com/steveseguin/b70-optimization-lab/issues/623) |
| Learned global KVQSA for Muse 1.5 and Inkling: B-Line reports 1M and 8x120K Muse with INT4 KV and distinct drafter; Inkling native global selector at 256K. Quality and model-license gate, opt-in approximate target attention only. Muse DBlaze-P8 full-weight trained draft and P7 comparator also referenced by release; HF card was not directly readable, no compatibility or weight approval assumed. | [B-Line v1.5.1](https://github.com/nxtlvlyt/b-line/releases/tag/v1.5.1) · [Muse step-graph/commit source](https://github.com/nxtlvlyt/b-line/commit/b10b979c4aa458f4feffe85f274cf794878a86e2) · [P8 model listing](https://huggingface.co/nxtlvltech/Muse-Glimmer-1.5-30B-B-Line-DBlaze-P8) · [#624](https://github.com/steveseguin/b70-optimization-lab/issues/624) |
| Cold MoE expert execution on CPU triggered by GPU completion mailbox (not GPU staging): Intel paper B60 plus Xeon 6980P BF16 Qwen3-30B-A3B, 16.2–17.0 ms/token vs tuned host bridge 18.3; attention also changed and GSM8K fell, no B70 or exactness proof. Research-only under real oversubscribed residency pressure after matched-attention baseline; distinguish #583/#584/#589. | [Intel paper](https://arxiv.org/abs/2612.10247) · [KTransformers #2251](https://github.com/kvcache-ai/ktransformers/pull/2251) · [SGLang #54308](https://github.com/sgl-project/sglang/pull/54308) |
| Inferzero direct native B70 measurement and negative-result queue: read dated A/B receipts and GPU/driver context instead of reviving closed #23 or assuming the highest headline is reproducible. | [QUEUE.md](https://github.com/rizagp/inferzero/blob/main/QUEUE.md) · [native B70 #27](https://github.com/rizagp/inferzero/issues/27) |
| Delegate-bound exact wide-row top-K: vLLM XPU #700 B70 1.7–4.3x selected microbench cells for FP32 widths 32K–262K, K512/1024/2048. Not a whole-model gain; row count and SLM limits, torch topk ties not Arcane lower-ID contract. Extend existing #135 K10 only if actual row widths match; QSA blocks may not. | [vLLM XPU #700](https://github.com/vllm-project/vllm-xpu-kernels/pull/700) |
| Research-only expert-footprint predictor for speculative tree shapes under load: York University (Dec 19), SGLang/EAGLE3 NVIDIA, fits rejected-inclusive distinct expert counts, not B70. Adds a cost variable for #134 D2/D3; #583/#587 cover admission. Linked Zenodo artifact presently resolves to unrelated Specloop simulator; do not claim reproducibility or copy code. Complementary c0ven #368 actual B60 ABBA is -3.03% for measured prefixes/shared scheduling despite exact IDs; avoid rerunning unchanged acceptance-only tuning. | [paper](https://arxiv.org/abs/2612.32635v1) · [artifact mismatch](https://zenodo.org/records/22942000) · [c0ven #368](https://github.com/avra-m3/c0ven/pull/368) |
| Xe3 Panther Lake subgroup-width and Gemma D512 register pressure: Xe-serve #420 found missing required SIMD16 in one OpenCL conv kernel, and mask lifetime reduced spill by one GRF. Actual PTL EXL3/int8-KV prefill result is not B70 or Arcane; check only comparable Xe3 kernels, not a blind port. New native MSVC/Level Zero Windows build in #426 as separate compatibility reference. | [xe-serve #420](https://github.com/SergiioB/xe-serve/pull/420) · [#426](https://github.com/SergiioB/xe-serve/pull/426) |
| CrocInfer now offers Qwen4 single-card MXFP4 experts: author shows 112.5 t/s plain and 4,916/2,820 prefill at 4K/128K but differing oracle steps and lower precision; comparator only. Muse TP4 partitioned prefill in B-Line #81 relates to #128/#539; #96 pinned D2H per-chunk captures saved 20–28 ms on 4x B60 (one run each, INT4), whereas Arcane Muse saves pageable snapshots at request boundaries. Profile capture separately from #588 restore; no unbounded pinned cache. | [CrocInfer one-card commit](https://github.com/NoobBandi/CrocInfer/commit/d19d19469820cc3d618a2abdb18e50dfe84458e0) · [B-Line #81](https://github.com/nxtlvlyt/b-line/pull/81) · [#96](https://github.com/nxtlvlyt/b-line/pull/96) |

### December 23 evening scout: DeepSeek 1214 pivot and additional native Xe sources

External receipts and model cards only. The lab's new DeepSeek sprint should start with the exact FP16-KV lane and its best current binary, not their full bundles, reduced-precision KV, altered targets or tuned power settings.

| What to look for | Primary sources |
| --- | --- |
| Four-B70 Linux DeepSeek 1214 Maya-XS notebook (MIT for own code/docs), actual long-context results and rejected controls. Query-row partitioning 206K prefill 1,267→1,821 t/s; DSpark stage-owner split sampled 91.3→95.9 t/s before separate wide draw. Later 4,031 t/s at 32.5K and 83 s to first word at 407K are cumulative results with changed rounding; not exact Arcane results. Old tensor-core scorer and spinning P2P overlap regressed, graph replay +0.6% only. Trace source-20 mirrors and draft-stage ownership under #637/#638; do not copy reduced reserve. | [Captain-Tripps/b70-lab](https://github.com/Captain-Tripps/b70-lab) · [STATUS](https://github.com/Captain-Tripps/b70-lab/blob/main/STATUS.md) · [Dec 23 pinned report](https://github.com/Captain-Tripps/b70-lab/blob/e5e1a98fabcfcec70ec1b0efac49c1f58b63fd5c/linux-port/README.md) · [Project Maya](https://github.com/mw00/project-maya) · [#637](https://github.com/steveseguin/b70-optimization-lab/issues/637), [#638](https://github.com/steveseguin/b70-optimization-lab/issues/638) |
| Original ISTA-DASLab 1214 GSQ-RCO IQ1_M (112.73 GiB backbone) and IQ1_S (96.71 GiB) MIT, five-piece layout fixed in revision 02631ea. Author repeated AIME25/GPQA/LCB quality near original at **BF16 Engram**; not scored with their IQ4_NL Engram. IQ1_S has 52 Q1_0 tensors, not currently admitted in DeepSeek; IQ1_M first, existing MRE and exact Engram as controls. No default/catalog substitution. | [model card](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF) · [pinned tree](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/02631ea947c2548e52b520d72a8fe63d43804bf5) · [tensor allocation](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF/tree/02631ea947c2548e52b520d72a8fe63d43804bf5/tensor-allocation) · [#639](https://github.com/steveseguin/b70-optimization-lab/issues/639) |
| Alternate 1214 quantization and comparison artifacts: B-Line compact per-expert 1.52bpw IQ1_XS/IQ2_XXS non-GGUF, reported 103.7 GiB target GPU weights (draft and host Engram separate), teacher KL 0.536, 79.2% top-1 on 2,772 positions; avoid claiming better quality or default since 8×1M uses NVFP4 host/GPU KV. Maya-XS/S MIT stock weights at 116.8/149.3 GB target and 96.4/98.5% author task-score recovery (different task setup; no edited weights). Magnitude 248.8 GB IQ2 pack includes 110.6 GB Engram and separate UE8M0 scales, 89.13% reported teacher top-1 on 1,942 positions; 138.2 GB approximate non-Engram, not clearly better fit than IQ1_M. Comparators only; use pinned tensor identities and same Engram before further model intake. | [B-Line model card](https://huggingface.co/nxtlvltech/DeepSeek-V4.1-Flash-1214-B-Line-IQ) · [B-Line native details](https://github.com/nxtlvlyt/b-line/blob/main/docs/deepseek.md) · [Maya model card](https://huggingface.co/peasantsmith/DeepSeek-V4.1-Flash-1214-Maya-GGUF) · [Magnitude model card](https://huggingface.co/magnitudedev/DeepSeek-V4.1-Flash-1214-GGUF) |
| Gufo DeepSeek 1214 (ROCm/Strix Halo) measured batching cold streamed experts across longer prompt passes (#2162), single-run streamed 12.9K 37.8→12.5s, with other changes; warm/cold Engram-limited cases differ. Arcane already has cold-streamed repeated-read mitigation and opt-in 1,024-row Lossless width, not a fresh broad chunk ticket. Their half-rank Engram read split on two separate hosts saved read bytes but not cold throughput, warm 0–3% slower; don't retry on one host without an exposed stall. Lucebox MIT Q2K/Q4K 1214 drafter is 4.6 GiB, already larger than qualified MRE 3.86 GiB (#521), distinct unsupported dense/expert types; no standalone intake without a matched acceptance/goodput win. | [Gufo #2162](https://github.com/gufo-org/gufo/pull/2162) · [negative experiments](https://github.com/gufo-org/gufo/blob/main/docs/internal/models/deepseek-v4.1-flash/EXPERIMENTS.md) · [Lucebox 1214 card](https://huggingface.co/Lucebox/DeepSeek-V4.1-Flash-1214-ROCMFP-GGUF) |
| Upstream XPU #794 pruned DSA top-k rows K512/1024 actual BMG 613→182 us (512 rows, 32K), synthetic uniform, not source-20 K2048 pool or a model speed claim. #787 batch copies read/write access order and pinned/pageable semantics, tests on dual B60, no performance receipt; relate to #588. llama.cpp #33248 generic disk/RAM/GPU tier with 512 MiB chunks, CUDA measurements only; Arcane already has native three-tier path and #584. | [vLLM XPU #794](https://github.com/vllm-project/vllm-xpu-kernels/pull/794) · [#787](https://github.com/vllm-project/vllm-xpu-kernels/pull/787) · [llama.cpp #33248](https://github.com/ggml-org/llama.cpp/pull/33248) |
| Native single-B70 alternatives: KiloArc MIT PyTorch XPU/AOT Qwen4 graphs, 140–143 plain short and 245 code MTP3 claimed, 128K sum 120→143, exact 65-token reference but checkpoint packing/runtime arithmetic and long tasks need matched controls. B-Line Windows port shows 284 short decode vs WSL2 285 same arguments and single-card Muse native runs at long prompts; model/KV choices differ, no multi-GPU validation. DBlaze-FT reported 296→322 agentic on Windows, relates #577. | [KiloArc](https://github.com/yangweijie/kiloarc) · [b-line-win](https://github.com/WitcherWanderer/b-line-win) |
| NemoChonk #579 additional comparator: Strata release Compact 35.53 GiB, advertised 67 t/s plain and 1,150 t/s pp4K on one B70 (RAM overflow), Ultra 47.22 GiB 36/779; no Intel drafting yet. Optional 1.00 GiB DMTP5 companion extends native three-token head and benchmarks on NVIDIA/AMD only; verify license, exact source/target and format before any conversion or download. | [Strata NemoChonk pack and SHA256](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata) · [#579](https://github.com/steveseguin/b70-optimization-lab/issues/579) |
| Adjacent B70 video kernels, not LLM parity: SageAttention-XPU (Apache-2.0) reports dense INT8 kernel slower than SDPA (309 vs 254ms), Veda block-sparse at 25% tiles 121ms with ~1% relative error; actual H3 denoise 87→71s. Compare only in video lane, not default KV or dense LLM attention. | [saintorphan/sageattention-xpu](https://github.com/saintorphan/sageattention-xpu) |

### December 26 DeepSeek-V4.1-Flash reference sweep (external, read-only)

Read-only reference links only (no clones, no unverified code imports). All third-party throughput/accuracy claims remain attributed to their original projects and hardware until reproduced on our 6× B70 lab rig.

| What to look for | Primary sources |
| --- | --- |
| Official native FP4 KV cache (890 B/tok: NVFP4 `compress_kv` 720 B/tok + MXFP4 `index_k` 170 B/tok, 3.6× smaller than FP16) & tiered sparse `WindowBlock` prefix checkpoints for mid-prompt divergence at 336K. | [ixobert/deepseek-v4.1-flash-sm120-rtx-pro-6000](https://github.com/ixobert/deepseek-v4.1-flash-sm120-rtx-pro-6000) (`c39fbc63`, `b17f198e`) |
| Packed K/V rows behind flag with fast word-load unpack (SM120/cross-arch reference for `--kv fp4` layout/decode math). | [bpx03/QEngine](https://github.com/bpx03/QEngine) (`6534a2a5`) |
| Long-window CopyDrafter (128K–524K, `SPARK_V070_COPY_524K=1`) hybridized with DSpark on copy/edit turns & `fused_wqa_wkv` pre-attention fusion (DGX Spark reference). | [PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark](https://github.com/PenK1nG/DeepSeek-V4.1-Flash-1214-2x-DGX-Spark) (`4cd6f9fa`) |
| DeepSeek-V4.1-Flash TPOT/latency optimization reference (read-only cross-arch comparison). | [yanghaomai/tpot41](https://github.com/yanghaomai/tpot41) |
| Fused mHC + 384E router projection (`-40` launches/step; Ascend 910 reference, algorithm only). | [chiro2001/dsv41-910-latency](https://github.com/chiro2001/dsv41-910-latency) (`e76d87d0`) |
| Dec 23–26 Intel B70 deltas: pairwise-round PCIe peer exchange (`order265.hpp`), single-tile append lead-in (`3f75329a`/`fa93a58d`), host-RAM displaced conversation shelf (`93fea55b`), coalesced Engram I/O (`src/dsv41_engram_coalesce.hpp`, `4a7e41b2`), 32-WG radix top-K / blocked BF16 XMX linear (`#382`), async NVMe expert prefetcher (`src/dsv41_async_expert_prefetch.hpp`), 2-stage TP AR/BCS overlap (`7e82318c`/`f3f6210d`), and in-SLM 512-key bitonic sort (`3225acc0`). | [gh14rekt/deepseek-v41-b70-epyc](https://github.com/gh14rekt/deepseek-v41-b70-epyc) (`1b0929b6`, `3f75329a`, `fa93a58d`, `93fea55b`) · [SergiioB/xe-serve](https://github.com/SergiioB/xe-serve) (`4a7e41b2`, `7e82318c`, `f3f6210d`) · [nxtlvlyt/b-line](https://github.com/nxtlvlyt/b-line) (`3225acc0`) |

## Local Sources Already Mined

### Benchmark identity and local context

- `/home/steve/AGENTS.md`
  - Status: mined.
  - Why it matters: forbids comparing Qwen 3.6 35B runs unless the full run
    identity matches. PIECEWISE graph mode, XPU graph flags, forced-comm graph,
    GDN fallback, sampler fallback, async args, and diagnostic flags must be
    recorded before interpreting speed.

- `/home/steve/llm-optimizations/AGENTS.md`
  - Status: mined.
  - Why it matters: repo-level workflow context. This project is a reproducible
    Intel XPU lab notebook/deployment guide, and runtime changes should be
    grounded in existing notes, scripts, and benchmark artifacts.

- `/home/steve/llm-optimizations/README.md`
  - Status: mined.
  - Why it matters: records historical B70 work, accepted baselines, known
    negative screens, DFlash stalls, oneCCL flag screens, and current Qwen
    artifacts.

- `/home/steve/llm-optimizations/docs/vllm-intel-upstream-candidates.md`
  - Status: mined.
  - Why it matters: local upstream candidate list. Strong recurring themes:
    XPU W8A8 MoE, MoE route capture, graph-cache provenance, XPU decode graph
    correctness, CPU KV/session cache, TurboQuant XPU, and modular builds.

- `/home/steve/llm-optimizations/notes/2026-06-16-qwen36-current-handoff.md`
  - Status: mined.
  - Why it matters: current safe fast identity, around 93.55 tok/s, plus
    active issues around async + PIECEWISE replay corruption and output
    materialization overhead.

- `/home/steve/llm-optimizations/notes/2026-06-20-research-plan-replayssm-and-speed.md`
  - Status: mined.
  - Why it matters: reframes the GDN speculative parity bug as a ReplaySSM
    porting gap, not a new-algorithm problem. Also notes ReplaySSM is mostly a
    correctness/spec-unlock for single-session B70 speed, not enough by itself.

- `/home/steve/llm-optimizations/notes/codex-gdn-parity-fix.md`
  - Status: mined.
  - Why it matters: documents failed local GDN spec parity attempts, including
    per-position Python loop, native spec-table path, and sequence-path trials.
    The narrow failure is partial-accept SSM/recurrent state publication.

- `/home/steve/llm-optimizations/notes/2026-06-12-qwen36-next-bigger-bets.md`
  - Status: mined.
  - Why it matters: earlier priority backlog: graph replay correctness,
    resident MoE layerlet, oracle parity repair, route timing, device-event
    graph audit, richer route digest, EP/TP layout, and warm artifact manager.

- `/home/steve/llm-optimizations/notes/2026-06-13-qwen36-moe-sidecar-readiness.md`
  - Status: mined.
  - Why it matters: oneDNN sidecar parity is strong as an oracle, but not a
    production speed path inside graph capture.

- `/home/steve/llm-optimizations/notes/2026-06-14-qwen36-recovery-implementation.md`
  - Status: mined.
  - Why it matters: graph-native W8A8 layerlet and resident-offset work showed
    synthetic promise, but endpoint gating/capture and route/offset overhead
    remain unresolved.

### Local code paths to inspect before implementing any idea

- `/home/steve/src/vllm/vllm/v1/spec_decode/dflash.py`
  - Status: mined.
  - Why it matters: local vLLM already has a DFlash proposer. It requires
    non-causal attention metadata and launches a DFlash input-expansion Triton
    kernel.

- `/home/steve/src/vllm/vllm/v1/spec_decode/utils.py`
  - Status: mined.
  - Why it matters: contains `copy_and_expand_dflash_inputs_kernel` and other
    `@triton.jit` spec-decode kernels. This is a concrete Triton-to-XPU port
    target for DFlash enablement.

- `/home/steve/src/vllm/vllm/model_executor/models/qwen3_dflash.py`
  - Status: mined.
  - Why it matters: local Qwen3 DFlash model code. It pre-inserts context KV,
    then runs query-only attention. Backend must support the metadata contract.

- `/home/steve/src/vllm-xpu-kernels/vllm_xpu_kernels/fused_moe_interface.py`
  - Status: mined.
  - Why it matters: current XPU fused MoE wrapper and local W8A8 layerlet gates.
    It still allocates several scratch tensors in some paths and has endpoint
    gates that can prevent the C++ full-layerlet from being called.

- `/home/steve/src/vllm-xpu-kernels/csrc/xpu/gdn_attn/gdn_attn_interface.cpp`
  - Status: mined.
  - Why it matters: native XPU GDN paths, including spec-decode shape checks
    and current scratch allocation patterns. Relevant to ReplaySSM, DFlash,
    and MTP verifier correctness.

- `/home/steve/src/llm-scaler`
  - Status: skimmed.
  - Why it matters: Intel multi-GPU/XPU serving stack. Useful for topology,
    oneCCL, quantization, and model-support comparisons.

## Primary External Sources Mined

### vLLM and vLLM-XPU

- vLLM XPU hardware/model support:
  - URL: https://docs.vllm.ai/en/stable/models/hardware_supported_models/xpu/
  - Status: mined.
  - Key detail: Intel Arc Pro B-Series Graphics is the validated XPU hardware
    class; Qwen3 A3B models are listed in recommended model rows.

- vLLM Fused MoE kernel feature docs:
  - URL: https://docs.vllm.ai/en/latest/design/moe_kernel_features/
  - Status: mined.
  - Key detail: upstream vLLM treats MoE experts kernels, modular MoE methods,
    activation formats, quant formats, and all2all/EP backends as separable.
    This is the right map for EP and XPU MoE porting.

- vLLM XPU kernels repository:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels
  - Status: mined.
  - Key detail: repo provides SYCL/DPC++ and oneDNN custom kernels for Intel
    GPU dispatch into vLLM custom ops.

- vLLM XPU kernels v0.1.10 release:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/releases/tag/v0.1.10
  - Status: mined.
  - Key detail: includes GDN attention prefill optimization, fused quantization
    patterns, FP8/MXFP8 GEMM consolidation, rotary embedding kernel, memory
    information query, and PyTorch 2.12 update.

- vLLM XPU kernels issue 389, GDN graph-padded DFlash metadata:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/issues/389
  - Status: mined.
  - Key detail: DFlash/spec decode with graph-padded metadata on Arc Pro
    B60/B70 and TP4 needs metadata tensors accepted by active prefix, not exact
    captured-shape size.

- vLLM XPU kernels PR 391, accept graph-padded spec metadata:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/pull/391
  - Status: mined.
  - Key detail: proposed fix for issue 389. Important for DFlash/MTP under
    PIECEWISE graph capture.

- vLLM XPU kernels issue 390, XPU fused MoE allocates scratch every call:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/issues/390
  - Status: mined.
  - Key detail: `XpuFusedMoe.apply()` allocates temporary XPU tensors per call;
    decode-heavy MoE should reuse deterministic scratch buffers.

- vLLM XPU kernels PR 392, reusable fused MoE workspaces:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/pull/392
  - Status: mined.
  - Key detail: adds optional caller-provided workspaces for remap, GEMM1,
    activation, and GEMM2 scratch.

- vLLM XPU kernels issue 271, TurboQuant XPU feasibility:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/issues/271
  - Status: mined.
  - Key detail: TurboQuant can increase KV capacity but was much slower in
    reported Qwen3-30B XPU data because NVIDIA-tuned Triton kernels miss Xe2
    DPAS/XMX and use unfavorable tile/subgroup choices.

### Triton, grouped GEMM, and MoE

- Intel Triton backend grouped-GEMM tuning issue 6389:
  - URL: https://github.com/intel/intel-xpu-backend-for-triton/issues/6389
  - Status: mined.
  - Key detail: MoE grouped GEMM performance depends on real routing
    distribution and tile configuration; decode route distributions are highly
    skewed. This supports route-window benchmarking rather than synthetic
    uniform expert loads.

### ReplaySSM and GDN speculative verification

- Dao AI Lab ReplaySSM blog:
  - URL: https://dao-lab.ai/blog/2026/replayssm/
  - Status: mined.
  - Key detail: caches recent SSM inputs instead of writing recurrent state
    every step; output can be reconstructed without materializing the full
    state on non-flush steps; rollback becomes a buffer operation.

- ReplaySSM reference repo:
  - URL: https://github.com/Johnny-Liou/ReplaySSM
  - Status: mined.
  - Key detail: reference vLLM-derived implementation source for ReplaySSM.
    Local path also exists at `/home/steve/src/ReplaySSM`.

- SGLang ReplaySSM RFC 28511:
  - URL: https://github.com/sgl-project/sglang/issues/28511
  - Status: mined.
  - Key detail: tracks porting ReplaySSM to SGLang, cites vLLM commit
    `3c85112`, and splits buffered decode from spec-verify.

- SGLang PR 28451, ReplaySSM buffered output-only decode:
  - URL: https://github.com/sgl-project/sglang/pull/28451
  - Status: mined.
  - Key detail: removes per-step full-state write for GDN/KDA decode behind a
    flag. Useful for understanding decode-buffer integration.

- SGLang PR 28695, ReplaySSM ring spec-verify:
  - URL: https://github.com/sgl-project/sglang/pull/28695
  - Status: mined.
  - Key detail: replaces per-draft full `[V,K]` recurrent-state snapshots with
    a circular `(d,k,g)` ring plus frozen checkpoint. It is the closest known
    match to the local GDN partial-accept correctness problem.

### DFlash and speculative decoding

- z-lab DFlash:
  - URL: https://github.com/z-lab/dflash
  - Status: mined.
  - Key detail: lists `z-lab/Qwen3.6-35B-A3B-DFlash` and says vLLM v0.20.1+
    includes core DFlash support. Published examples are CUDA/SGLang-oriented,
    so B70 still needs XPU backend work.

- vLLM speculators:
  - URL: https://github.com/vllm-project/speculators
  - Status: skimmed.
  - Key detail: library for building, evaluating, and storing speculative
    decoding algorithms for vLLM. Useful for EAGLE/P-EAGLE/draft training and
    evaluation flow.

- OpenVINO Model Server speculative decoding demo:
  - URL: https://docs.openvino.ai/2026/model-server/ovms_demos_continuous_batching_speculative_decoding.html
  - Status: skimmed.
  - Key detail: frames spec decoding as a latency reduction path with main and
    draft models while preserving main-model accuracy. Useful as an API and
    validation pattern, less likely as direct multi-B70 runtime for this model.

### Other XPU projects and stack sources

- Intel llm-scaler:
  - URL: https://github.com/intel/llm-scaler
  - Status: mined.
  - Key detail: `llm-scaler-vllm` lists CCL support, INT4/FP8 online serving,
    tensor/pipeline/data parallelism, and Qwen3.5/3.6-35B-A3B support.

- Intel Project Battlematrix software update:
  - URL: https://www.intel.com/content/www/us/en/developer/articles/technical/battlematrix-software-update-august2025.html
  - Status: mined.
  - Key detail: Intel positions the Arc Pro B-series stack around
    containerized Linux, multi-GPU scaling, PCIe P2P, vLLM/SGLang, by-layer
    quantization, pipeline parallelism, torch.compile, and speculative decode.

- Intel AI containers vLLM XPU BKC:
  - URL: https://github.com/intel/ai-containers/blob/main/vllm/0.10.2-xpu.md
  - Status: skimmed.
  - Key detail: records validated Arc Pro B-series container ingredients
    such as host OS, kernel driver, oneAPI, PyTorch, IPEX, and oneCCL. Useful
    for clean stack bakeoffs.

- SGLang XPU docs:
  - URL: https://github.com/sgl-project/sglang/blob/main/docs/platforms/xpu.md
  - Status: mined.
  - Key detail: SGLang has Intel GPU/XPU source-install docs and explicitly
    targets Intel Arc Pro B-Series, but current optimized model list is small.

- SGLang fused QK RMSNorm + mRoPE + KV-store PR 28700:
  - URL: https://github.com/sgl-project/sglang/pull/28700
  - Status: mined as transferable pattern.
  - Key detail: AMD/HIP specific, but the pattern matters: Qwen decode
    launch overhead can be reduced by fusing QK norm, rotary, and KV-store.

- IPEX-LLM:
  - URL: https://github.com/intel/ipex-llm
  - Status: skimmed, lower priority.
  - Key detail: archived by Intel and has known security/support warnings, but
    historical notes include low-bit Intel GPU work, FlashMoE, vLLM integration,
    pipeline parallel inference, and self-speculative decoding.

- IPEX-LLM vLLM quickstart:
  - URL: https://github.com/intel/ipex-llm/blob/main/docs/mddocs/Quickstart/vLLM_quickstart.md
  - Status: skimmed, lower priority.
  - Key detail: useful historical operational hints, including locking CPU/GPU
    frequencies for stable performance measurements.

- OpenVINO GenAI:
  - URL: https://github.com/openvinotoolkit/openvino.genai
  - Status: skimmed.
  - Key detail: continuous batching, prefix caching, sparse attention, and
    OpenVINO serving ideas. Direct fit depends on Qwen3.6/GDN/MoE support and
    multi-GPU status.

- llama.cpp SYCL backend:
  - URL: https://github.com/ggml-org/llama.cpp/blob/master/docs/backend/SYCL.md
  - Status: skimmed.
  - Key detail: supports Intel Arc GPUs through SYCL. More useful for SYCL
    micro-optimization style and operational lessons than for current vLLM
    Quark W8A8 serving.

## 2026-06-20 Deeper Source Additions

### Local stack snapshot

- Active Python/XPU stack:
  - Status: mined.
  - Key detail: `/home/steve/.venvs/vllm-xpu` uses Python `3.12.13`,
    Torch `2.11.0+xpu`, `triton-xpu 3.7.0`, vLLM
    `0.20.2rc1.dev2+gc51df4300.d20260523.xpu`, and
    `vllm-xpu-kernels 0.1.9.dev27+g28e1f5e`.
  - Caveat: source trees are dirty in GDN/spec files; do not rebase or upgrade
    in place without preserving that work.

- Local oneAPI / UMD stack:
  - Status: mined.
  - Key detail: oneAPI DPC++ compiler is `2026.0.0`; SYCL reports four B70s
    on Level Zero UR `[1.15.38308+1]`; installed Compute Runtime packages are
    `26.18.38308.1`; configured PPA candidates are `26.18.38308.4`.
  - Why it matters: upstream vLLM already merged a 26.18/v0.1.10 bump and
    vLLM-XPU-kernels is staging 26.22/IGC 2.36.3. This is a stack bakeoff
    source, not permission for a blind upgrade.

### Benchmark and B70 community sources

- LocalMaxxing API, Quark W8A8 public B70 row:
  - URL: https://localmaxxing.com/api/benchmarks?hfId=nameistoken%2FQwen3.6-35B-A3B-Quark-W8A8-INT8&limit=5
  - Status: mined.
  - Key detail: public row for `nameistoken/Qwen3.6-35B-A3B-Quark-W8A8-INT8`
    on 4x B70, vLLM `0.20.2rc1...`, Quark W8A8 INT8, p512/n512,
    `99.428 tok/s` output and `196.325 tok/s` total, with quality gates
    recorded in notes.

- LocalMaxxing API, Intel Arc Pro B70 rows:
  - URL: https://localmaxxing.com/api/benchmarks?hardwareName=Intel%20Arc%20Pro%20B70&limit=80
  - Status: mined.
  - Key detail: useful B70 signals include XPUGraph un-gating taking custom
    vLLM decode from about `11 tok/s` eager to about `102 tok/s`, and
    llama.cpp B70 SYCL rows citing `dp4a fattn`, 16B V dequant, SYCL graph
    cache, activation Q8 cache, and gate/up handoff.

- LocalMaxxing API, Qwen3.6-35B FP8 rows:
  - URL: https://localmaxxing.com/api/benchmarks?hfId=Qwen%2FQwen3.6-35B-A3B-FP8&limit=10
  - Status: mined.
  - Key detail: CUDA reference rows show DFlash + CUDA graphs and prefix
    caching/torch.compile/CUDAGraphs as credible Qwen3.6-35B performance
    paths. Hardware and quantization differ, so treat as mechanism evidence.

- LocalMaxxing API, Qwen3.6-27B DFlash rows:
  - URL: https://localmaxxing.com/api/benchmarks?hfId=z-lab%2FQwen3.6-27B-DFlash&limit=12
  - Status: mined.
  - Key detail: includes B70 llama.cpp multi-GPU SYCL direct-allreduce tests
    with negative 4-GPU scaling and an RTX 5090 Lucebox DFlash row with
    acceptance length/rate. Good for DFlash and multi-GPU caution.

- Hal9000AIML B70 Ubuntu setup:
  - URL: https://github.com/Hal9000AIML/arc-pro-b70-inference-setup-ubuntu-server
  - Status: mined.
  - Key detail: operational B70 setup source: BIOS settings, topology,
    systemd/watchdog, independent per-card servers, and `xe_tuning.sh`. Useful
    for comparing host/driver setup, not as a direct vLLM kernel source.

- Hal9000AIML B70 speedup bugfix kit:
  - URL: https://github.com/Hal9000AIML/arc-pro-b70-ubuntu-gpu-speedup-bugfixes
  - Status: mined.
  - Key detail: lists 11 llama.cpp cherry-picks and measured B70/Xe2 lessons:
    BF16 `GET_ROWS`, fused MoE token-generation MMVQ, native Xe2 subgroup size
    for K-quant DMMV, oneMKL small-matmul routing, Q8_0 reorder fixes, Vulkan
    warptile tuning, and runtime rules such as relaxed allocation limits.

- PMZFX B70 benchmark corpus:
  - URL: https://github.com/PMZFX/intel-arc-pro-b70-benchmarks
  - Status: mined.
  - Key detail: commit-pinned llama.cpp SYCL/Vulkan benchmark corpus with
    power telemetry. Reports Qwen3.6-35B-A3B UD-Q4_K_M at `54.7 tg128 t/s`
    and Qwen3-Coder-Next 80B-A3B Q4_K_M at `43.4 tg128 t/s` on dual B70.

- Puget Systems B70 multi-GPU article:
  - URL: https://www.pugetsystems.com/labs/articles/intel-arc-pro-b70-multi-gpu-ai-inference-performance/
  - Status: mined.
  - Key detail: June 18, 2026 article using `intel/llm-scaler-vllm:0.14.0-b8.2.1`,
    Intel PPA 26.09.x, oneCCL, FP16, and GenAI-Perf streaming. Reports
    Qwen3.6-35B-A3B FP16 at `16.3 tok/s` single-user and `122 tok/s` at c8.
    Useful for clean-stack and multi-user behavior, not same-identity local
    comparison.

- Hugging Face Fast Gemma Challenge dashboard:
  - URL: https://huggingface.co/spaces/gemma-challenge/gemma-dashboard
  - Status: skimmed, low direct priority.
  - Key detail: benchmark dashboard source; no direct Qwen/B70 lead found in
    this pass.

### Speculative decode and alternate engines

- Lucebox Hub:
  - URL: https://github.com/Luce-Org/lucebox-hub
  - Status: mined.
  - Key detail: custom speculative inference server with DFlash, PFlash,
    DDTree, KVFlash, and model-specific kernels. Reports Qwen3.6-27B + PFlash
    around `5.6x` and Qwen3.6-27B + DDTree around `4.84x` versus its vendored
    llama.cpp baseline. CUDA/HIP source, no XPU path found.

- Anna release 2026.4.17:
  - URL: https://github.com/funkpopo/Anna/releases/tag/2026.4.17
  - Status: mined as breadcrumb index.
  - Key detail: release notes mention fused op naming/dispatch changes,
    decode op interfaces, MoE dispatch/scatter/grouped INT4 MLP ops, Qwen3.5
    quant/config handling, and engine alignment with fused ops. Follow primary
    upstream PRs before using.

### Upstream vLLM / vLLM-XPU sources added

- vLLM PR 40367, vLLM-XPU-kernels v0.1.10 and UMD 26.18:
  - URL: https://github.com/vllm-project/vllm/pull/40367
  - Status: mined.
  - Key detail: merged June 19, 2026; bumps vLLM to `vllm-xpu-kernels v0.1.10`
    and points at Compute Runtime `26.18.38308.1`.

- vLLM-XPU-kernels PR 424, UMD 26.22 profile:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/pull/424
  - Status: mined.
  - Key detail: open profile update from `igc-2.34.4-cr-26.18` to
    `igc-2.36.3-cr-26.22`, Compute Runtime `26.22.38646.4`, Level Zero
    `1.28.6`.

- vLLM-XPU-kernels PR 321, oneAPI 2026.0 stack:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/pull/321
  - Status: mined.
  - Key detail: upgrades build/CI environment toward oneAPI 2026.0, Torch XPU
    nightly, Triton-XPU pins, and AOT device list.

- vLLM-XPU-kernels PR 401, MoE invalid-row activation skip:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/pull/401
  - Status: mined.
  - Key detail: device-side `valid_rows` guard for MoE activation kernels so
    padded/invalid routed rows do not run activation work and no Python
    `.item()` synchronization is needed.

- vLLM-XPU-kernels PR 422, fused qknorm/RoPE/KV insert on BMG:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/pull/422
  - Status: mined.
  - Key detail: SYCL port and profile-guided optimization of a fused
    attention-preprocessing kernel; removes private-memory spill and uses
    cooperative sub-groups, improving measured device time about 3.3x in the
    PR notes.

- vLLM-XPU-kernels PR 429, stride-aware flash cache writes:
  - URL: https://github.com/vllm-project/vllm-xpu-kernels/pull/429
  - Status: mined.
  - Key detail: preserves vectorized compact K/V cache writes but adds
    per-head indexing for strided packed K/V views.

- vLLM PR 46226, per-worker XPU device visibility:
  - URL: https://github.com/vllm-project/vllm/pull/46226
  - Status: mined.
  - Key detail: assigns `ZE_AFFINITY_MASK` per XPU worker so each TP worker
    sees only its physical XPU and uses worker-visible `xpu:0`.

- vLLM PR 46210, torchcomms backend for XPU:
  - URL: https://github.com/vllm-project/vllm/pull/46210
  - Status: mined, draft.
  - Key detail: adds torchcomms/XCCL communicator path while preserving the
    existing XPU communicator as default.

- vLLM issue 41663, dual-B70 TP=2 GP fault / BCS reset:
  - URL: https://github.com/vllm-project/vllm/issues/41663
  - Status: mined including comments.
  - Key detail: detailed dual Arc Pro B70 TP=2 failure matrix. Later comments
    add working-stack clues: vLLM CI XPU image, Level Zero/oneCCL versions,
    `UR_L0_USE_IMMEDIATE_COMMANDLISTS=0`, and a pointer toward kernel 7.1 /
    newer NEO for multi-root B70 TP.

- vLLM issue 46072, Battlemage PP=2 device loss / worker wedge:
  - URL: https://github.com/vllm-project/vllm/issues/46072
  - Status: mined including comments.
  - Key detail: PP=2 on B70+B580 can load and answer briefly, then fail around
    sampling/cross-worker communication. Comments clarify that a pending fix
    targets faster wedged-worker detection, not the Level Zero/oneCCL root
    crash.

- vLLM PR 41457, Qwen3.5/3.6 GDN projection fusion:
  - URL: https://github.com/vllm-project/vllm/pull/41457
  - Status: mined.
  - Key detail: fuses `in_proj_ba` into a 6-way `MergedColumnParallelLinear`
    for the Qwen3.5/3.6 non-LoRA path, removing a separate small GEMM.

- vLLM PR 45816, XPU Triton tensor-descriptor store for Mamba chunk cumsum:
  - URL: https://github.com/vllm-project/vllm/pull/45816
  - Status: mined.
  - Key detail: adds optional `VLLM_TRITON_USE_TD` tensor-descriptor store for
    `_chunk_cumsum_fwd_kernel`, reporting about 5-7% XPU kernel device-time
    reduction.

- vLLM issue 41817 and PRs 41995/44511, XPU high-bit Mamba copy pointers:
  - URLs:
    - https://github.com/vllm-project/vllm/issues/41817
    - https://github.com/vllm-project/vllm/pull/41995
    - https://github.com/vllm-project/vllm/pull/44511
  - Status: mined.
  - Key detail: XPU device pointers can have the high bit set; signed int64
    host assignment breaks align-mode prefix-cache copy metadata. Local branch
    already appears to use `torch.uint64` pointer buffers.

- vLLM PR 43081, DFlash with FlashInfer:
  - URL: https://github.com/vllm-project/vllm/pull/43081
  - Status: mined as DFlash backend pattern.
  - Key detail: routes non-causal DFlash attention through FlashInfer and
    documents FP8 KV interactions. Pattern source only for XPU.

- vLLM PR 45181, mixed KV page sizes for DFlash:
  - URL: https://github.com/vllm-project/vllm/pull/45181
  - Status: mined.
  - Key detail: generic KV-cache infrastructure for target/draft models with
    different physical page sizes, including padded layout/stride handling.

- vLLM PR 44807, temporary DFlash SWA merge:
  - URL: https://github.com/vllm-project/vllm/pull/44807
  - Status: mined as tracker only.
  - Key detail: temporary mergeability PR for DFlash sliding-window attention.
    Useful to track, but not a final API source.

- vLLM PR 45237, speculative decode padding on D-node:
  - URL: https://github.com/vllm-project/vllm/pull/45237
  - Status: mined as graph-shape pattern.
  - Key detail: pads transferred decode requests with dummy spec tokens to
    preserve uniform spec-decode graph shapes in P/D disaggregation.

- vLLM PR 44336, adaptive speculation length:
  - URL: https://github.com/vllm-project/vllm/pull/44336
  - Status: mined, later-stage.
  - Key detail: adjusts speculative K from acceptance-rate EMAs. Relevant only
    after B70 spec decode is canary-clean.

- vLLM issue 46088, MTP KV dtype auto cross-sequence corruption:
  - URL: https://github.com/vllm-project/vllm/issues/46088
  - Status: mined as caution.
  - Key detail: CUDA/Gemma report, but cross-sequence contamination under
    batched MTP is a warning that any B70 spec path needs strict canaries.

- vLLM PR 46206, DeepSeek V4 EPLB across platforms:
  - URL: https://github.com/vllm-project/vllm/pull/46206
  - Status: mined as MoE control-plane pattern.
  - Key detail: standardizes platform-specific DeepSeek V4 MoE/EPLB metadata
    registration across NVIDIA, ROCm, and XPU.

- vLLM PR 44389, Triton software NVFP4 KV cache:
  - URL: https://github.com/vllm-project/vllm/pull/44389
  - Status: mined as future capacity lane.
  - Key detail: reports about 3x KV capacity for Qwen3.6 models, but validation
    is CUDA-only and XPU was not tested.

- vLLM PR 45370, fused K-RoPE + static FP8 KV cache write:
  - URL: https://github.com/vllm-project/vllm/pull/45370
  - Status: mined as pattern source.
  - Key detail: fuses K rotary embedding and FP8 KV cache write to avoid an HBM
    round trip on CUDA/ROCm. XPU analog would need a native/SYCL path.

- vLLM PR 44891, push-based allreduce:
  - URL: https://github.com/vllm-project/vllm/pull/44891
  - Status: mined as algorithmic pattern only.
  - Key detail: CUDA/NVLink small-message allreduce. Not directly portable to
    B70, but reinforces measuring decode collective size classes.

- vLLM PRs 45694 and 45382, XPU Triton kernel test enablement:
  - URLs:
    - https://github.com/vllm-project/vllm/pull/45694
    - https://github.com/vllm-project/vllm/pull/45382
  - Status: mined.
  - Key detail: enable XPU coverage for Triton kernels including block int8/fp8,
    scaled_mm, int8 quant, KDA, FLA layernorm guard, and per-token-group quant.

- Local vLLM upstream audit:
  - Path: `/home/steve/llm-optimizations/suggestions/findings/vllm-upstream-audit-2026-06-20.md`
  - Status: current working summary.
  - Key detail: maps the upstream issue/PR list to local code status in
    `/home/steve/src/vllm`.

- vLLM-XPU-kernels fork audit:
  - URLs:
    - https://github.com/draghan/vllm-xpu-kernels
    - https://github.com/LucasWilkinson/vllm-xpu-kernels
    - https://github.com/tianyuan0211/vllm-xpu-kernels-fork
    - https://github.com/kfojcik-intel/vllm-xpu-kernels
    - https://github.com/jasonboukheir/vllm-xpu-kernels
    - https://github.com/jasonboukheir/vllm-xpu-nix
  - Status: exhaustive for the 76 public default-branch forks returned by
    GitHub on 2026-06-20.
  - Local audit file:
    `/home/steve/llm-optimizations/suggestions/findings/fork-audit-2026-06-20.md`
  - Key detail: 6 forks were identical to upstream head, 60 had no unique
    default-branch commits ahead of upstream, and 10 were ahead. The
    high-signal fork lead remains `jasonboukheir/vllm-xpu-kernels`, but
    additional medium-value pattern leads were found in forks by
    `PershingSquare`, `chaojun-zhang`, `Wei-Lin-Intel`, `nc-BobLee`, and
    `jikunshang`.

- Jason Bou Kheir GDN metadata narrowing commit:
  - URL: https://github.com/jasonboukheir/vllm-xpu-kernels/commit/63c50713578d55a349610797788c7f3da133b2ff
  - Status: mined.
  - Key detail: narrows cudagraph-padded GDN spec metadata tensors to active
    prefixes inside the kernel wrapper so existing size checks and launchers
    see unpadded views.

- PershingSquare oneDNN W4A16 grouped GEMM commit:
  - URL: https://github.com/PershingSquare/vllm-xpu-kernels/commit/dbe6ec4aee54a8091954da5a8c92d64b613adf71
  - Status: mined.
  - Key detail: old-base fork commit adding oneDNN W4A16 grouped GEMM. Not a
    direct Quark W8A8 fix, but a concrete XPU quantized grouped-GEMM pattern.

- Chaojun Zhang fused SiLU + per-block quant commit:
  - URL: https://github.com/chaojun-zhang/vllm-xpu-kernels/commit/c3af52c1047e707ce8826a87a4f2253999711e07
  - Status: mined.
  - Key detail: old-base fused activation plus block quantization op. Compare
    against upstream `v0.1.10` fused quant work before spending time.

- Wei-Lin Intel MoE benchmark/reference scripts:
  - URL: https://github.com/Wei-Lin-Intel/vllm-xpu-kernels
  - Status: mined.
  - Key detail: ahead fork adds `tests/fused_moe/optimized_triton_moe.py` and
    `tests/fused_moe/moe_compare.py`. Useful as benchmark/reference material,
    not as a direct runtime patch.

- nc-BobLee IPEX-derived RMSNorm/layernorm fork:
  - URL: https://github.com/nc-BobLee/vllm-xpu-kernels
  - Status: mined.
  - Key detail: old-base fork adds a head RMSNorm kernel, ports IPEX layernorm
    logic, and optimizes fused add RMSNorm. Useful only if profiling shows
    norm overhead.

- Jikunshang integer-width/index hardening fork:
  - URL: https://github.com/jikunshang/vllm-xpu-kernels
  - Status: mined.
  - Key detail: broad `int` to `size_t` hardening and MoE remap edits. Treat as
    large-shape correctness material, not a speed path.

- Chris Wagner Arc B70 vLLM multi-GPU guide:
  - URL: https://github.com/chriswagner-ai/intel-arc-b70-vllm-multi-gpu
  - Status: mined as host-stack source.
  - Key detail: field-tested 4x B70 bare-metal guide claiming TP=2/TP=4
    serving after two fixes: kernel >= 7.1.0-rc6 plus host NEO >= 26.14, and
    the Triton `init_devices` fix via triton-xpu >= 3.7.0 or patch. Useful for
    stack bakeoff, not as a direct kernel patch.

## Sources Still Worth Mining

- Upstream vLLM commit `3c85112`
  - Target files: `fused_recurrent_replayssm.py`,
    `gdn_replayssm_spec_decode.py`.
  - Goal: compare the exact algorithm against local XPU GDN data layout.

- Local `/home/steve/src/ReplaySSM`
  - Target files:
    `/home/steve/src/ReplaySSM/vllm/model_executor/layers/fla/ops/gdn_replayssm_spec_decode.py`
    and
    `/home/steve/src/ReplaySSM/vllm/model_executor/layers/mamba/ops/selective_state_update_replayssm_spec.py`.
  - Goal: produce a line-by-line XPU port checklist without copying Triton.

- vLLM PRs/issues around DFlash and hidden states:
  - Examples to inspect: DFlash speculators parsing, hidden-state extraction,
    async scheduling/spec decode, Qwen3.6 DFlash/MTP recipes.
  - Goal: find scheduler, rollback, hidden-state, and graph-capture contracts
    that the XPU fork may be missing.

- SGLang DFlash and SpecForge:
  - URLs: https://docs.sglang.ai/ and https://sgl-project.github.io/SpecForge/
  - Goal: study draft-model training/evaluation and server-side spec decode
    contracts, especially for Qwen/GDN models.

- Intel XPU backend for Triton issues and PRs:
  - URL: https://github.com/intel/intel-xpu-backend-for-triton/issues
  - Goal: track grouped GEMM, block scaling, DPAS/XMX tiling, and Triton
    language gaps that decide whether to port a Triton kernel or rewrite in
    SYCL/torch XPU.

- oneCCL, Level Zero, and Unified Runtime docs:
  - Goal: only mine for graph/event/command-list correctness and stable BKC
    settings. Avoid random flag sweeps unless a source ties the flag to a
    measured issue.

- PyTorch XPU Inductor/Triton integration docs and issues:
  - Goal: understand which upstream vLLM `torch.compile` assumptions now work
    on Intel XPU and which custom ops need fake/meta kernels.

- Hugging Face model cards for:
  - `z-lab/Qwen3.6-35B-A3B-DFlash`
  - `nameistoken/Qwen3.6-35B-A3B-Quark-W8A8-INT8`
  - Qwen3.6 MTP/draft variants
  - Goal: verify model revisions, draft compatibility, context limits, and
    license/format details before any benchmark.

- LocalMaxxing API rows:
  - Goal: collect public performance clues only. Do not compare directly to
    local runs unless model, quantization, TP/PP, graph identity, flags, and
    workload match.

## Runtime, Triton-XPU, and Adjacent Engine Sources Added

- Runtime/Triton/collectives audit:
  - Path: `/home/steve/llm-optimizations/suggestions/findings/runtime-triton-collectives-audit-2026-06-20.md`
  - Status: written.
  - Key detail: current B70 multi-GPU research should split stack/topology
    correctness from model/kernel speed. P2P and collectives need checksum and
    low-level gates before endpoint speed is trusted.

- Intel compute-runtime issue 921, BMG multi-device regressions:
  - URL: https://github.com/intel/compute-runtime/issues/921
  - Status: mined.
  - Key detail: reports multi-BMG enumeration and compression/P2P regressions.
    Relevant fixes/commits include internal BCS initialization, peer-access
    validation, and decompression for P2P source allocations. Kernel 7.1+ and
    newer compute-runtime lanes are important candidates.

- Intel compute-runtime issue 916, multi-device USM allocation:
  - URL: https://github.com/intel/compute-runtime/issues/916
  - Status: mined.
  - Key detail: multi-device Level Zero/UR allocation failures; reports kernel
    and compute-runtime fixes plus a host-staged fallback debug key. Treat as a
    low-level context/allocation gate before vLLM TP/PP testing.

- Intel compute-runtime issue 935, B70 cross-root-port P2P:
  - URL: https://github.com/intel/compute-runtime/issues/935
  - Status: mined.
  - Key detail: forced consumer Intel cross-root P2P can return success while
    corrupting destination data; host-staged copy passes. This makes checksum
    P2P validation mandatory before trusting TP4 collectives.

- Intel compute-runtime issue 922, multi-rank BMG Level Zero abort:
  - URL: https://github.com/intel/compute-runtime/issues/922
  - Status: mined.
  - Key detail: B70/BMG multi-rank Level Zero failures after compute-runtime
    changes; stale `/usr/local/lib` IGC can shadow package libraries, and
    maintainers request testing compute-runtime `26.22.38646.4` plus IGC
    `v2.36.3`.

- Intel compute-runtime PR 930, USM compression/P2P:
  - URL: https://github.com/intel/compute-runtime/pull/930
  - Status: mined.
  - Key detail: proposed disabling USM compression for multi-device contexts
    and was closed after a narrower decompression fix. Useful for understanding
    the compression failure mode, not as a current patch target.

- `TSUMUGI-XE/b70-dual-tp2`:
  - URL: https://github.com/TSUMUGI-XE/b70-dual-tp2
  - Status: queued as a next source.
  - Key detail: referenced by compute-runtime issue 935 as a small B70 P2P
    reproduction repository. The likely high-value file is
    `repro/b70_p2p_copy_probe.cpp`.

- `llm-scaler` issue 486, dual B70 TP=2 IPC failure:
  - URL: https://github.com/intel/llm-scaler/issues/486
  - Status: mined.
  - Key detail: single-GPU works but TP=2 fails around
    `zeMemOpenIpcHandle`. Useful as an IPC/oneCCL failure signature.

- `llm-scaler` issue 463, Level Zero V2 multi-device failures:
  - URL: https://github.com/intel/llm-scaler/issues/463
  - Status: mined.
  - Key detail: reports a failing oneAPI 2025.3 Level Zero V2 lane and a
    working rebuilt image using compute-runtime `26.22.38646.4`, GMM `22.10.0`,
    and IGC `2.36.3`. Also lists workaround variables to test only in a
    controlled matrix.

- `llm-scaler` issue 489, PP=2 B70+B580 device loss:
  - URL: https://github.com/intel/llm-scaler/issues/489
  - Status: mined.
  - Key detail: pipeline-parallel serving can load and even answer once before
    `UR_RESULT_ERROR_DEVICE_LOST` or worker communication timeout. Useful for
    long-running canary and second-request stability tests.

- `llm-scaler` issue 407, Qwen3.6 sym_int4 GDN failure:
  - URL: https://github.com/intel/llm-scaler/issues/407
  - Status: mined.
  - Key detail: older image failed a GDN v-thread-slot constraint for
    Qwen3.6-35B-A3B sym_int4; later image reportedly fixed it. Useful for
    GDN image-version and model-shape clues.

- `llm-scaler` issue 439, FP8 KV and ESIMD MoE dtype gaps:
  - URL: https://github.com/intel/llm-scaler/issues/439
  - Status: mined.
  - Key detail: image-specific custom ESIMD MoE and FP8 KV decode gaps. Treat
    as a compatibility checklist before relying on FP8 KV claims.

- `llm-scaler` issue 479, GPTQ INT4 MoE out-of-resources:
  - URL: https://github.com/intel/llm-scaler/issues/479
  - Status: mined.
  - Key detail: INT4 GPTQ MoE hits XPU out-of-resources while dense INT4 works.
    Later GPTQ/MTP claims are leads only until benchmark identity matches.

- Intel Triton backend issue 6389, vLLM grouped GEMM:
  - URL: https://github.com/intel/intel-xpu-backend-for-triton/issues/6389
  - Status: mined deeper.
  - Key detail: MoE grouped GEMM performance depends on real route distribution
    and tile config. The important insight is to avoid blindly porting
    CUDA-style random expert-row gather to Xe2; dense/pre-grouped layouts and
    SYCL-TLA comparison are more promising.

- Intel Triton backend PR 6974, runtime row-stride 2D block load:
  - URL: https://github.com/intel/intel-xpu-backend-for-triton/pull/6974
  - Status: mined.
  - Key detail: enables 2D block loads for grouped GEMM cases with runtime row
    strides, which directly affects vLLM MoE candidates.

- Intel Triton backend PRs 7192 and 7193, vLLM unified attention:
  - URLs:
    - https://github.com/intel/intel-xpu-backend-for-triton/pull/7192
    - https://github.com/intel/intel-xpu-backend-for-triton/pull/7193
  - Status: mined.
  - Key detail: small source/backend changes with reported BMG vLLM
    unified-attention gains. Good branch bakeoff candidates before local
    attention work.

- Intel Triton backend PRs 7029 and 7040, FP8 conversion:
  - URLs:
    - https://github.com/intel/intel-xpu-backend-for-triton/pull/7029
    - https://github.com/intel/intel-xpu-backend-for-triton/pull/7040
  - Status: mined.
  - Key detail: replace FP8E4M3FN table-lookup conversion paths with
    multiply-based conversions for FP16/BF16 paths. Relevant to FP8 KV cache
    and attention dot paths.

- llama.cpp PR 24152, SYCL tensor-split allreduce:
  - URL: https://github.com/ggml-org/llama.cpp/pull/24152
  - Status: mined as adjacent-engine pattern.
  - Key detail: B70-oriented tensor-split allreduce with size-class behavior,
    including BF16-compressed cross-device large transfers. Useful as a
    collectives design source, not as a vLLM drop-in.

- llama.cpp PR 24476, SYCL dev2dev memcpy fallback:
  - URL: https://github.com/ggml-org/llama.cpp/pull/24476
  - Status: mined as adjacent-engine pattern.
  - Key detail: moves away from risky Level Zero direct dev2dev copy and keeps
    host-staged fallback because multi-GPU copies can produce abnormal output.

- llama.cpp PR 17374, Vulkan Xe2 subgroup/block-size experiments:
  - URL: https://github.com/ggml-org/llama.cpp/pull/17374
  - Status: mined as low-direct-value pattern.
  - Key detail: subgroup/block size can move Xe2 prompt-processing speed, but
    correctness/device-loss risk is real. Treat as a reminder to benchmark
    subgroup shapes carefully.

- llama.cpp PR 24785, Qwen3.6 GDN recurrent state prompt-cache lifecycle:
  - URL: https://github.com/ggml-org/llama.cpp/pull/24785
  - Status: mined as algorithmic source.
  - Key detail: ROCm-oriented shrink/expand recurrent-state work for Qwen3.6
    Gated DeltaNet; useful for state lifecycle ideas around prompt cache and
    rejected speculative drafts.

- llama.cpp PR 24340, MTP chaining:
  - URL: https://github.com/ggml-org/llama.cpp/pull/24340
  - Status: mined as algorithmic source.
  - Key detail: multi-head MTP hidden-state and KV mechanics can inform Qwen
    MTP/DFlash verifier integration, but it is not a B70 kernel source.

## PyTorch, SGLang, vLLM-Omni, and Platform Sources Added

- PyTorch issue 179891, B70 `get_device_properties` segfault:
  - URL: https://github.com/pytorch/pytorch/issues/179891
  - Status: mined.
  - Key detail: B70 can pass `is_available` and `device_count` while device
    properties/name or first compute can segfault. Loader/driver ABI matching
    between `libze1` and `libze-intel-gpu1` is a concrete stack gate.

- PyTorch issue 179030, newer-driver XPU segfault:
  - URL: https://github.com/pytorch/pytorch/issues/179030
  - Status: mined.
  - Key detail: reinforces that compute-runtime, Level Zero loader, and
    PyTorch XPU versions must be recorded as a matched lane.

- PyTorch issue 177714, fatal XPU OOM/device-loss:
  - URL: https://github.com/pytorch/pytorch/issues/177714
  - Status: mined.
  - Key detail: XPU can return fatal UR device-loss or out-of-resource errors
    instead of recoverable `torch.OutOfMemoryError`. Add OOM recoverability to
    the stack gate.

- PyTorch issue 161381, incorrect `mem_get_info`:
  - URL: https://github.com/pytorch/pytorch/issues/161381
  - Status: mined.
  - Key detail: `mem_get_info` can fail to reflect allocations on BMG. Compare
    PyTorch memory APIs and `xpu-smi` before trusting vLLM KV sizing.

- PyTorch issue 186548, XCCL `supportsSplitting` missing:
  - URL: https://github.com/pytorch/pytorch/issues/186548
  - Status: mined.
  - Key detail: `ProcessGroupXCCL` can block `dist.split_group` and nested
    DeviceMesh layouts before forward execution. Probe before EP/HSDP/FSDP
    experiments.

- PyTorch issues 170636 and 186350, XPU multiprocessing and Triton packaging:
  - URLs:
    - https://github.com/pytorch/pytorch/issues/170636
    - https://github.com/pytorch/pytorch/issues/186350
  - Status: mined as harness risks.
  - Key detail: XPU tensor multiprocessing reduction and `triton-xpu` package
    assumptions can break tuning or worker harnesses before model code runs.

- SGLang PR 28723, fused MoE Triton tuning on XPU:
  - URL: https://github.com/sgl-project/sglang/pull/28723
  - Status: mined.
  - Key detail: high-value source for B70 route-aware MoE tuning harnesses:
    device abstraction, explicit Ray XPU resources, XPUGraph timing, torch
    top-k fallback, and Battlemage Triton config shape.

- SGLang PR 25853, XPUGraph runner:
  - URL: https://github.com/sgl-project/sglang/pull/25853
  - Status: mined.
  - Key detail: useful graph metadata/buffer ownership pattern, but guards out
    TP/DP/PP greater than 1 and speculative inference, so it is not a direct
    Qwen TP4/DFlash fix.

- SGLang PR 26501, XPU disaggregated serving:
  - URL: https://github.com/sgl-project/sglang/pull/26501
  - Status: mined as medium-term source.
  - Key detail: staging buffers, XPU events/streams, NIXL/UCX/ZE transport,
    and current XPU IPC gaps are useful if prefill/decode disaggregation
    becomes a deliberate architecture path.

- SGLang PR 28716, XPU SYCL JIT kernels:
  - URL: https://github.com/sgl-project/sglang/pull/28716
  - Status: mined.
  - Key detail: source for BMG AOT flags, JIT cache layout, and small fused
    XPU kernels such as RMSNorm, QKNorm, RoPE, and RoPE plus KV store.

- SGLang PR 28329, XPU card-sharded harness:
  - URL: https://github.com/sgl-project/sglang/pull/28329
  - Status: mined.
  - Key detail: one process per card with `ZE_AFFINITY_MASK`, isolated caches,
    and conservative XPU concurrency ramp. Good pattern for B70 microbench CI.

- Additional SGLang XPU pattern PRs:
  - URLs:
    - https://github.com/sgl-project/sglang/pull/26679
    - https://github.com/sgl-project/sglang/pull/23534
    - https://github.com/sgl-project/sglang/pull/28646
    - https://github.com/sgl-project/sglang/pull/25936
    - https://github.com/sgl-project/sglang/pull/27544
  - Status: mined as lower-direct-value patterns.
  - Key detail: FP8 XPU fallbacks, radix-cache device helpers, BMG MLA memory
    limits, DeepSeek V4 XPU examples, and Mamba fallback handling.

- vLLM-Omni issue 2570, XPU 2026 Q2 roadmap:
  - URL: https://github.com/vllm-project/vllm-omni/issues/2570
  - Status: mined.
  - Key detail: roadmap source for XPU Graph, torch compile, sleep mode,
    prefix cache, FP8 KV, disaggregation, sequence parallel, HSDP/FSDP, and
    EPLB.

- vLLM-Omni PR 3113, XPU torch inductor:
  - URL: https://github.com/vllm-project/vllm-omni/pull/3113
  - Status: mined.
  - Key detail: XPU compile can help in an adjacent workload, but review notes
    show compile paths can still assume CUDA graph APIs.

- vLLM-Omni issue 2545, sleep-mode follow-up:
  - URL: https://github.com/vllm-project/vllm-omni/issues/2545
  - Status: mined as memory-telemetry source.
  - Key detail: XPU/NPU VRAM audit parity overlaps with B70 memory accounting
    and sleep/offload research.

- Intel LLVM issue 21741, ESIMD DPAS wrong results in large SYCL project:
  - URL: https://github.com/intel/llvm/issues/21741
  - Status: mined.
  - Key detail: B70 ESIMD DPAS flash-attention kernel can pass standalone
    tests but produce wrong answers inside a larger SYCL project. Integrated
    endpoint canaries are mandatory for local SYCL/ESIMD kernels.

- Intel LLVM issues 22025, 21873, and 17847, BMG L0/UR failures:
  - URLs:
    - https://github.com/intel/llvm/issues/22025
    - https://github.com/intel/llvm/issues/21873
    - https://github.com/intel/llvm/issues/17847
  - Status: mined.
  - Key detail: Level Zero V2, USM/memops, matrix, and graph/native-command
    failures on BMG match the error classes seen in higher-level B70 reports.

- Unified Runtime issue 2669 and Intel LLVM issue 22054, BF16 feature gaps:
  - URLs:
    - https://github.com/oneapi-src/unified-runtime/issues/2669
    - https://github.com/intel/llvm/issues/22054
  - Status: mined.
  - Key detail: BF16 conversion extension query and builtin failures can push
    B70 paths into wrong or slow fallbacks. Add BF16 feature detection to stack
    inventory.

## B70 community source added 2026-11-28

- **ljedrz/llama.cpp** maintains B70 kernels on `sycl-improvements` and Inkling graph and server changes on `inkling-2-mini-sycl-b70`. The two leads for lab testing are splitting long prompt attention across key blocks and handling the last 32 blocks of eligible Q8_0 matrix rows in one pass. Status is `community-reported` following a source review and local GGUF shape checks. [Generic SYCL branch](https://github.com/ljedrz/llama.cpp/tree/sycl-improvements) · [Inkling branch](https://github.com/ljedrz/llama.cpp/tree/inkling-2-mini-sycl-b70) · [Pinned revisions, prior trials and proposed tests](../../community/ljedrz-inkling2-sycl/STATUS.md)

## B70 community & Hugging Face sources added 2026-12-06

- **nxtlvlyt/b-line** (Apache-2.0 fork of **Niluthon/Xenithium** `8cabdb1e`, read-only audit 2026-12-06 — never cloned/executed):
  - URLs: https://github.com/nxtlvlyt/b-line · https://github.com/Niluthon/Xenithium
  - Status: mined (read-only); Wave-8G adopted clean-room Arcane equivalents for official Qwen4 chat template, 4-gram lookup drafting, and opt-in BF16 decode wire (`--decode-wire bf16`, refused in `lossless`).
  - Hardware / claims: 1×–2× Arc Pro B70/B65 running `Qwen4-35B-A3B` RTN int4 repack (`KL=0.0445` vs BF16, `int8-v4` KV cache, `21.1 GB` int8 PLE pinned in host RAM via `XEN_PLE_RESIDENT=1`, `RadixArk/Qwen4-35B-A3B-Dflash2`, recorded SYCL command-buffer graphs, `XEN_LOOKUP=4`, `DDTree` 7-node draft tree). Reports ~370–443 tok/s on 2× B70 TP=2 (cannot run on 4× B70; `21.1 GB` RAM PLE does not fit 15 GiB host RAM without NVMe streaming; `install-deps.sh` pins oneAPI 2026.2 + NEO 26.35 system-wide — do not run blindly).
  - Remaining high-ROI ideas queued for Arcane Wave-8H+: (1) recorded command-list / graph replay for `1×` decode, (2) 7-node best-first `DDTree` draft-tree verification (100% lossless), (3) int8/bf16 drafter weight option (`dflash_plan.cpp`).

- **avra-m3/c0ven** & **rizagp/inferzero** (updated 2026-12-05/06, read-only survey):
  - URLs: https://github.com/avra-m3/c0ven · https://github.com/rizagp/inferzero
  - Status: mined (read-only) as direct-Level-Zero architectural references (both use raw Level Zero + OpenCL C `ocloc`, zero SYCL).
  - Key details: `c0ven` compiles OpenCL C AOT per chip IP (`20.2.0` for `bmg-g31`) via `ocloc` and merged a 7-PR target-bound MTP/DFlash-2 drafter stack on 2026-12-05. `inferzero` documents Qwen4 GGUF layout (`docs/design-qwen4.md`), explicit GRF spill budgets (`spill_budget.txt`), and Level Zero argument-cache & TDR lessons (`docs/device-lost-recording.md`).

- **itstxl/arcangel**, **MistVVK/XeStrata**, **doopeworld/GRIMOIRE**, **Red-Weasel/machx-inference-engine**, **otaliptus/b70-llm-notes** (updated 2026-11-30 to 2026-12-05, read-only survey):
  - Status: mined (read-only) for Wave-8H+ ideas; see [2026-12-06 repo survey & Wave-8H ideas](../../notes/2026-12-06-repo-survey-and-wave8h-ideas.md) for the full ranked table (repacked K-quant Q4 decode, XMX ESIMD FP16 DPAS chunked DeltaNet scan, zero-host-sync grouped MoE prefill, learned speculative check policy, multi-user batched DFlash-2, ring-shared drafter KV).

- **Official Hugging Face Qwen4-35B-A3B & Drafter Ecosystem** (checked 2026-12-06):
  - URLs: https://huggingface.co/Qwen/Qwen4-35B-A3B · https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2 · https://huggingface.co/dymoo/Qwen4-35B-A3B-DFlash2 · https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen4-35B-A3B
  - Status: mined. Verified local `RadixArk/Qwen4-35B-A3B-Dflash2/model.safetensors` SHA-256 (`50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d`) matches latest upstream (`AL=4.664` greedy pooled, only published high-AL Qwen4-35B-A3B drafter as of 2026-12-06; `dymoo/Qwen4-35B-A3B-DFlash2` Apache-2.0 tapping `[1,10,19,28,38]` is in training, watchlist). Confirmed official Qwen4 sampling defaults (`thinking`: `T=1.0, top_p=0.95, top_k=20, presence_penalty=0.0`; `non-thinking`: `T=0.7, top_p=0.80, top_k=20, presence_penalty=1.5`), span-by-span control-token encoding (`encoding_qwen4.py`), and Qwen4 NVFP4 QAT KV cache recommendation (`--kv-cache-dtype nvfp4`, keep draft KV `bf16`).

## B70 community sources added 2026-12-07

- **ashhart/TensorFold** and active Intel Arc Pro B70 PR forks (**tolewis/TensorFold**, **supernovae/TensorFold**, plus **supernovae/intel-arc-inference-lab** & **supernovae/intel-arc-training-lab**) (read-only survey 2026-12-07 — never cloned/executed):
  - URLs: https://github.com/ashhart/TensorFold · https://github.com/tolewis/TensorFold · https://github.com/supernovae/TensorFold · https://github.com/supernovae/intel-arc-inference-lab · https://github.com/supernovae/intel-arc-training-lab
  - Status: `community-reported`, mined read-only for Xe2/B70 Qwen4 (`"Flash Next"`) kernel & runtime patterns under `zig/kernels/xpu/flashnext/` and `zig/src/families/flashnext/`.
  - Key merged & open B70 PRs to track (`ashhart/TensorFold`):
    - **#6769 (merged, `tolewis/TensorFold`):** Bit-exact single-launch fused Gated DeltaNet step (`fn_gdn_exact.cl`) for `M = 1..16` (fuses conv1d + SiLU + L2-norm + beta/g gate + register-resident `s[8][8]` recurrence + RMSNorm + sigmoid gate + conv shift from 4 launches → 1 at 128-GRF SG16 with `FP_CONTRACT OFF`).
    - **#6767 (merged, `tolewis/TensorFold`):** Opt-in host-RAM prompt cache (`XPU_HOST_CACHE=1`) moving KV/GDN/PLE snapshots to a contiguous pageable host slab so 0 VRAM is reserved away from active slots.
    - **#6746 (merged, `tolewis/TensorFold`):** Qwen4-35B-A3B MLX affine 4-bit group-32 support on XPU (`flashnext35`). *(Note: PR #6747 is Apple M6 Metal MiniMax-H3-Image, not B70.)*
    - **#6770 (open, `tolewis/TensorFold` `tf-pr4-ctrl-fast`):** Bit-exact 4-launch parallel radix QSA top-512 block selector (`fn_qsa_fast_{hist,collect,refine,emit}`) + fast bit-exact MoE route/compact/combine (`fn_route_topk_fast`, `fn_moe_compact_fast`, `fn_moe_combine_fast`); reports `16/16` 0-ULP full-vocab hashes & `+2.03%` ABBA on 1× B70.
    - **#6771 (open, `tolewis/TensorFold` `tf-pr5-l0-graph`):** Bit-exact Level Zero recorded regular command-list replay (`xpu_graph.zig`) for single-token decode on BF16 KV using device-side `DPOS` position indirection (`fn_*_dpos`).
    - **#6772 (open, `tolewis/TensorFold` `tf-pr6-fast-q4`):** Opt-in `TF_XPU_FAST_Q4=1` split-K BF16 Q4-G32 1..16-row decode/verify kernels (`fn_q4_fast.cl`, `fn_fuse_fast.cl`): BF16 magic-bias nibble unpack, split-K subgroup reductions, fused `fn_route_topk_compact`, `fn_moe_up_all`, and `fn_moe_down_combine`; reports 1× B70 Qwen4-35B-A3B plain decode `98.9 -> 151.3 tok/s` (`+53.0%` at 256 ctx; `93.9 -> 141.1` at 4096) and MTP `210.1 -> 284.9 tok/s` (`+35.6%`, `draft == plain`).
    - **#6773 (open, `tolewis/TensorFold` `tf-pr7-fast-prefill`):** Opt-in `TF_XPU_FAST_PREFILL=1` 256-GRF BF16 Q4-G32 prefill DPAS GEMMs (`fn_prefill_fast.cl`); reports 1× B70 cold 5K prefill `1,695.5 -> 2,098.9 tok/s` (`+23.8%`) and 19.6K `1,592.6 -> 1,946.6 tok/s` (`+22.2%`).
    - **#6796 (open, `tolewis/TensorFold` `tf-pr8-dflash2`):** Causal DFlash-2 drafter engine (`fn_dflash2.cl`) for Qwen4-35B-A3B on B70 with TP={2,4} P2P full-vocab LM-head sharding (#6386/#6756) and multi-stream ring snapshots; reports 1× B70 `93.2 -> 234.6 tok/s` (`2.52×`, byte-identical) and `c=2` concurrent `224.2 tok/s` agg.
    - **#6432 & #6433 (open, `supernovae/TensorFold` `xpu/review-qwen4-{qsa,gdn}`):** TP=4 QSA sparse-index selection sharded across 4× B70s at `>= 8,192` ctx (65K TTFT `22.3s -> 20.2s`), widened 2-V-tile/WG GDN prefill occupancy on B70 (16K TTFT `5.75s -> 5.24s`), plus Qwen4 TFQ 2.0–4.5 bpw B70 PRs (#6454, #6464, #6470, #6476, #6479).

- **SergiioB/xe-serve** (v0.9.0 released 2026-12-07, read-only survey — never cloned/executed):
  - URL: https://github.com/SergiioB/xe-serve
  - Status: `community-reported`, mined read-only for Level Zero + OpenCL C Battlemage (B50/B580/B60/B70) serving architecture & kernels.
  - Key reported ideas: Hardware-MMU 2 MiB Unified Paged KV Pool (`zeVirtualMemReserve`/`zePhysicalMemCreate`/`zeVirtualMemMap`, `8 × 256K` virtual slots in one `9.07 GiB` pool), external `1207` Qwen4 MTP weights (`--mtp-weights`) + batched multi-slot MTP (`C=2` `288.3 tok/s`, `C=4` `312.9 tok/s`, `ndiff=0`), priority prefill preemption (`0.28s` vs `8.15s` short TTFT during 28K prefill), 2-slot batched DFlash-2 (PR #47), COW 1,024-token Tier-2 KV blocks (`9.62×` restore), `Q4DFlashIngestTracker` for Tier-2 prefix reuse past 2,048 tokens, and clean top-level `kernels/` + `src/` + `tests/` + `CMakeLists.txt` layout.

## B70 & inference optimization community sources added 2026-12-10

- **lxe/inference-optimization** (checked 2026-12-10, `eae24f70`, 242 stars, CC0-1.0, read-only survey):
  - URLs: https://github.com/lxe/inference-optimization · https://inference-optimization.lxe.co/ (agent-queryable FTS5 JSON API: `https://inference-optimization.lxe.co/api/techniques`)
  - Status: `community-reported` / cross-architecture pattern encyclopedia (824 Markdown technique writeups across 20 categories: `linear-attention-ssm` [21], `speculative` [33], `moe` [61], `quant-weights` [50], `quant-calibration` [32], `attention-kernels` [62], `gemm-gemv` [63], `low-level-gpu` [73], `serving-system` [72], `methodology` [113], etc., recording both wins and failed/superseded leads).
  - Top Arcane-relevant leads to inspect before/during future waves:
    - `gdn-decode-transposed-zero-barrier` & `gdn-decode-decay-hoist-barrier-cut` (Qwen4 GDN state stored transposed `S[hv][dv][dk]` so warp/subgroup shuffles replace SLM + barriers, hoisting decay `g`/`beta` once/head, and skipping the last verify token's rollback snapshot).
    - `sparse-indexer-reuse-across-draft-steps` (compute QSA top-512 block selection once on MTP step 0 and reuse across subsequent draft iterations, `index_share_for_mtp_iteration`).
    - `dflash-candidate-selector-markov-walk` (predecessor/successor codebook top-16 Markov rescore on DFlash-2 blocks; reported 87.6% → 92.1% on `q4x`).
    - `reanchor-drafts-from-rejected-rows` & `suffix-automaton-shadow-view-drafting` (training-free lossless speculative acceptance ideas).

- **tolewis/TensorFold Wave 2 & Wave 3 B70 PR Update** (checked 2026-12-10/11, `main` `cc4d03a2`, read-only survey of `ashhart/TensorFold` PRs `#7348–#7353` & `#7480–#7485`):
  - URLs: https://github.com/tolewis/TensorFold · https://github.com/ashhart/TensorFold
  - Status: `community-reported`, verified by author on 1×–2× Intel Arc Pro B70 (`bmg-g31`, `Qwen4-35B-A3B` MLX Q4-G32 & FP8).
  - High-ROI post-Dec-7 additions worth considering for Arcane:
    - **#7483 (merged, `XPU_GDN_CHUNK=1`):** Opt-in chunked-WY DPAS3 GDN prefill (`>= 64` rows) + 128-GRF zero-SLM `fn_gdn_front_fast` / `fn_gdn_norm_fast`; reports `+5.3%` to `+11.1%` faster prefill & `1.11×` 2.2K TTFT on 1× B70 (`cos >= 0.9999999`, `max_err <= 5e-6`).
    - **#7484 (merged, `TF_XPU_FAST_PREFILL=1`):** 128-GRF W4A16 HC up-mix (`fn_hc_upmix_pre128`, 1 barrier, 32 KiB SLM), zero-SLM/zero-barrier 128-row BF16 DPAS router (`fn_router_dpas_v2`), and 128-GRF `float2`-vectorized `fn_moe_combine_128` (bit-exact order).
    - **#7352 (merged, `XPU_DF2_ASYNC=1`):** Pipelined DFlash-2 commit + proposal submission behind a single host sync with ping-pong TP events (cuts host sync round-trips on `c=1..4`).
    - **#7353 (merged, `XPU_TP_SPIN=1` / `XPU_TP_HC_FUSE=1`) & #7485 (merged, `XPU_TP_SP_HC=1`):** Device-side TP=2 peer-atomic spin AllReduce + fused HC writeback/RMSNorm, plus TP=2 sequence-parallel HC sublayers for `>= 64`-row prefill chunks (`+1.8–2.2%` bit-exact prefill on 2× B70).
    - **#7482 (merged, `XPU_PLE_ASYNC=1`) & #7481 (open, `XPU_HOST_CACHE_FAST=1`):** Overlapped double-buffered async host PLE lookup/dequant with lookahead (`+2.2 MiB` staging) and parallel double-buffered async host-cache DMA (`saveHost` `1.49–2.88×` faster at `L=8192`: `200.3 → 69.6 ms` TP1, `91.4 → 31.9 ms` TP2; note Arcane's pageable-RAM-only rule — adapt without `mlock`/`malloc_host`!).
    - **#7350 (merged, `fn_qsa_topk512_select`) & #7349 (merged, `PhaseArena`):** Single-launch SLM QSA top-512 block selector (replaces 4-launch radix) + alias-free `PhaseArena` activation sharing (cuts per-rank VRAM & enables 8K-row prefill chunks).

## B70 & upstream sources refreshed 2026-12-14

See [2026-12-14 competitor & community radar](../../notes/2026-12-14-competitor-and-community-radar.md) for the full Dec 14 mining notes.

- **SergiioB/xe-serve (`v0.15.0-rc.4`, 2026-12-14):** Added `DeepSeek-V4.1-Flash` (`1017` & `1214` FP8+MXFP4 / EXL3 `mul1`) + XMX BF16 indexer/linear/sparse-attn prefill (`32fd12f5`), `XeBit4.2` (`PR #144` keeping only `shared_expert.down_proj` + `lm_head` in INT8 for `-3.8 GiB` VRAM), `65K`-vocab EXL3 MTP shortlist (`PR #154`), and `0 B` spill `ocloc` pack checks.
- **avra-m3/c0ven (`PR #265–#277`, 2026-12-14):** Landed bit-exact `qwen4exp` prompt attention `Q`-in-SLM spill elimination + 4-ahead batched K/V reads (`#266`, `#269`, `#271`) and chunked FP16 XMX WY Qwen4 GDN prefill (`#265`, `#268`, `#272–#276`).
- **Niluthon/Xenithium (`58d83c27`) & nxtlvlyt/b-line (`v1.0.0`, 2026-12-14):** Client-disconnect media abort propagation (`17eaeff1`, `a7246ee6`), Arc Pro B50 target (`e88646be`), and B-Line `1.0.0` security hardening.
- **Upstream `intel/compute-runtime` (`main`) & `intel/intel-graphics-compiler` (`main`):** Confirmed `26.44.40734.8` and `IGC v2.43.9` remain the latest tagged releases; upstream `compute-runtime` `main` added `O(1)` L0 kernel arg-set check (`e3605c25`) and coherent PAT uncached multi-handle import (`130a1d53`).
- **lxe/inference-optimization (`7ca7648e`, 2026-12-12) & vllm-xpu-kernels (`a1dcef5a`, `#771`, 2026-12-14):** Documented 3-stream EP prefill exchange, HC fusion, expanded image prefix keys, and small-batch `moe_align_block_size` scalar prefix-sum optimization.

## B70 & DeepSeek community sources added 2026-12-15

- **gh14rekt/deepseek-v41-b70-epyc** (checked 2026-12-15, read-only survey — never cloned/executed):
  - URL: https://github.com/gh14rekt/deepseek-v41-b70-epyc
  - Status: `community-reported`, mined read-only for `8×` B70 (`TP=8`, dual AMD EPYC DDR5) `DeepSeek-V4.1-Flash-1214` `UD-Q4_K_XL` / `MXFP4` patterns (`tp135`-lineage SYCL port with host-RAM expert streaming on layers `22..39`).
  - Key patterns noted for Arcane backlog / triage:
    - **Score-adaptive DSpark verify narrowing (`gate88.hpp`):** The upstream scheduler narrows or widens according to draft confidence. Arcane took only the optional verifier-width cap (`B70_DSV41_DSPARK_VERIFY_CAP`, [#455 disposition](https://github.com/steveseguin/b70-optimization-lab/pull/455#issuecomment-7747013453)); not the upstream adaptive policy or a GPU kernel.
    - **Native EP=6 MXFP4 FP16 hi/lo residual DPAS (`dpas42.hpp`):** Exact E8M0+E2M1 -> FP16 bit-shift + `x_hi + (x - x_hi)*2048` 2× DPAS (queued for DSpark & future custom ~172–176 GiB `6× B70` mixed-4bit quants).
    - **Level Zero BCS copy engine (`bcs115.inc`): tested, not retained.** The isolated [#453 probe](https://github.com/steveseguin/b70-optimization-lab/issues/453#issuecomment-7747511530) passed all 30 directed copy links on six B70s. The `1.378×` result compared overlapping copy and compute with running them in series, not copy bandwidth or generation speed. The [six-card Wave 21L A/B](https://github.com/steveseguin/b70-optimization-lab/issues/453#issuecomment-7757374721) found pull-only generation 1.63% slower in Balanced mode and incorrect output in the handoff variant. The production path was removed.
    - **Rejected on this lab host.** The TP8 strip-sharded kernels (`dpas42.hpp` / `routed_mxfp4g_v2.hpp`) cannot be copied verbatim to EP=6 whole experts. The 15 GiB host RAM limit still rules out streaming experts from `507 GB UD-Q4_K_XL` (Issue `#452`).
    - **Q8 Engram projection experiment.** [Issue #454](https://github.com/steveseguin/b70-optimization-lab/issues/454) scopes the adapted tile to a one-B70 test on the pinned AtomicChat `AD-IQ1_M` checkpoint. Both `engram_kv.weight` projections are `Q8_0` at the full owner shape, distinct from the `Q4_K` row table. Both projections on the benchmark `GSQ-RCO-IQ2_XXS` checkpoint are `Q5_K`, so the tile does not apply there. Runtime packing, parity and speed remain unverified; no kernel was ported. #454 was closed for the active checkpoints; revisit only if the matching AD-IQ1_M checkpoint is validated under [#429](https://github.com/steveseguin/b70-optimization-lab/issues/429).

## B70 & DeepSeek community sources refreshed 2026-12-16

- **gh14rekt/deepseek-v41-b70-epyc** (refreshed 2026-12-16: `fb37c8e8`, `2d4cf62d`, `06427ab7`, read-only survey — never cloned/executed):
  - URL: https://github.com/gh14rekt/deepseek-v41-b70-epyc
  - Hardware / metrics (`community-reported`): 8× Arc Pro B70 (`TP=8`) + dual EPYC running Unsloth 1214 `UD-Q4_K_XL` (507 GB, 150/384 late-layer experts pinned, rest streamed) + `Q8_0` DSpark; jumped 16K–128K prefill `418.7 -> 948–1,048 tok/s` (`107.2 tok/s` 16K decode) via:
    - **Causal-cone upper-layer suffix pruning (`publish167_plan.inc`, `band166_plan.inc`):** Since block 20 is the last compressed KV/indexer source (`{2,8,14,20}`) and blocks `20..39` maintain only `kSwa = 128` windows + tap rings `37..39`, walking backward 19 layers (`128 + 19 × 127 = 2,541` rows) lets chunks with `prefill_future_tokens_ >= 2541` skip blocks `20..39` after block 20's `commit_source` + `mirror_source20_rows` (`100% 0-ULP` & HostPrefixCache identical).
    - **Confidence-gated bidirectional DSpark verify (`gate88.hpp`):** Widens to `M=8` (`k=7`) when high confidence, narrows `M=6->4->2` on low confidence (`< 0.45–0.50`).
    - **Adjacent attention/expert transfer overlap (`visit178.inc`, `ff179.inc`, `06427ab7`)** with strict reader-fence ordering.

- **SergiioB/xe-serve (`v0.15.0`, 2026-12-15: `80d16e0e`, `8480e1dd`, `9817d271`, read-only survey):**
  - URLs: https://github.com/SergiioB/xe-serve · https://huggingface.co/SergiioB/Glimpse-Qwen4-35B-A3B
  - Actionable DeepSeek-1214 & serving leads: native `deepseek_dsml` tool calling + joined-string scaffold tokenization (`45/45` HF parity vs `33/45`), `reasoning_effort` (`off..xhigh` + `1..100`), GPU `dsv41_markov_bias_topk64` + raw `264 B` `dsv41_engram_dequant` + host LRU, `--compact-threshold 0.85` / Anthropic auto-compact `400`, and `ML65K` 16-aligned draft vocab shortlist (`PR #154`, `+8.7%` Qwen4 Glimpse).

- **Strata / DeepSeek-1214 Forks & Copy-First Ecosystems (2026-12-14 to 2026-12-16, read-only survey):**
  - **yhfgyyf/strata-deepseek-v4.1-flash** (`82179a65` / `c56ec196`) & **toor11/Strata-deepseekv4.1-flash-1214-rtx3090**: https://github.com/yhfgyyf/strata-deepseek-v4.1-flash · https://github.com/toor11/Strata-deepseekv4.1-flash-1214-rtx3090 (dual-chunk layer-major prefill overlap, `Q8_0` DSpark dense + column-half gate/up, calibrated step-cost table, fused `derope -> fp16` pack).
  - **Picom-code/pico-dgx-ds4** (`0580fe6d`, `c490763a`, `922dddb1`) & **CyberZenSec/DeepSeek-V4.1-Flash-1214-4x-DGX-Spark** (`COPY=1`, `PREFILL_INTERLEAVE=2`, `END_EARLY=1`, `DSGB10_ABLIT_OVERLAY`): copy-first `k=7` + DSpark fallback + OpenAI `prediction` (`110 -> 265 tok/s` Claude Code `0-ULP`), ~520 MiB runtime abliterated dense overlay (`a4.0`), and opt-in CJK leak mask.
  - **jeff-defuser/DeepSeek-V4.1-DGX-Spark-Surgical-V3-Golden**, **MiaAI-Lab (`PR #37`)**, & **`lxe/inference-optimization` (`3c012f3d`, `dsx-metal` Dec 14)**: `verify-consensus-singleton-tail-pruning` (`keep rank < 4 || u_cnt >= 2` for `--mode speed`), `io_uring` + `IORING_REGISTER_IOWQ_AFF` + 264B 4K sector coalescing + NVMe APST keepalive, and Stage-B spine + top-32/layer hot MXFP4 hybrid pack (DSpark `55% -> 80%`).

- **Non-DeepSeek Intel Xe2 / HF Drafter Backlog (2026-12-14 to 2026-12-16, read-only survey):**
  - **nxtlvlyt/b-line** (`#31` `bd82075a` 32-tile-pair Qwen4 MoE +10–11%, `#33` `c39904f1` `<=32 MiB` WSL2 pinned host cap), **Niluthon/Xenithium** (`17eaeff1` client-disconnect media abort), **avra-m3/c0ven** (`#323/#324` huge-page streamed `mmproj`), **rizagp/inferzero** (`fbb3cdb1` Windows DXGI `--ctx auto` budget).
  - **vllm-project/vllm-xpu-kernels** (`#750`/`#776` `HiSparse` GPU-LRU + host KV `256K–1M` ctx, `#760` `317e3fe7` 2 MiB exportable L0 VMM `dma-buf` warm attach, `#764` `79ada582` BMG `-12%` payload-GRF trap), **ggml-org/llama.cpp** (`PR #32486` Xe2 direct `fattn-dpas` F16-KV `+9.1%` & `17.7 KB` SLM Q8_0 `+10.1%`, `#32058`), **ikawrakow/ik_llama.cpp** (`#3166`, `#3173`, `#3180`).
  - **HF Drafters (checked 2026-12-16):** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` (`dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`, `7.43 GiB`), `MicaQuant/DeepSeek-V4.1-Flash-1214-DSpark-MRE` (`3.85 GiB` MIT `IQ2_XXS+Q6_K`), `incoai/Qwen4-35B-A3B-DFlash2` (`26.2K` DL), `san-digital/Qwen4-35B-A3B-tokspur-DFlash2` (`2.1K` DL), `tencent/Qwen3.8-27B-DSpine-b16` (`212–230 tok/s` `1× B70`), `ARRANCORE/DFlash2-Ternary-Bonsai-2.5-27B-llama.cpp`, and `rasyosef/oneiron-dev` small-model DSparks.

## B70 & MXFP4 / DeepSeek sources added 2026-12-21

- **WaterBongo/b70-soft-mxfp4** (`63b3d0be`, 2026-12-19, MIT, read-only survey):
  - URL: https://github.com/WaterBongo/b70-soft-mxfp4
  - Hardware / metrics (`community-reported` on `1×` Arc Pro B70 `bmg_g31` + Threadripper PRO 9965WX `122 GiB` RAM, `icpx 2026.2`, `128 GRF` & `0 B` spills across `128/128` Qwen3 and `43/43` DeepSeek kernels): `Qwen3-30B-A3B-MXFP4-Mixed-CT-AutoRound` at `160.7 / 601.9 / 894.5 tok/s` (`B1 / B8 / B16`, BF16 `lm_head` at `589.80 GB/s` = `97.0%` of `608 GB/s` peak); full `510.3 GB` (`476 GiB`) native `DeepSeek-V4.1-Flash` safetensors (`[32×32]` UE8M0 FP8 + MXFP4 + NVMe Engram) on `1× B70` at `9.13` cold / `11.07 tok/s` warm (`P128 tg128`, `0/512` IEEE CPU top-1 diffs).
  - High-ROI techniques to test in Arcane:
    - **`.st.uc` (`L1=streaming, L2=uncached`) single-use weight loads (`csrc/dpas.hpp`, `csrc/native_head.cpp`):** Prevents `>24 MB` single-use weight sweeps (`lm_head`, wide routed MoE) from thrashing B70's `24 MB` L2/LLC while keeping activations cached (`0 B` host RAM needed).
    - **16-channel striped `MXFP4` + 4-op FP16 subnormal `E2M1` unpack (`csrc/dpas.hpp`, `csrc/dsv41_store.cpp`, `csrc/dsv41_moe.cpp`):** Coalesced 256-byte striped loads (one-expert `8 MiB` load-time or first-ingest scratch, `0 B` persistent RAM) lifted MXFP4 MoE bandwidth `4.5×` (`108.7 -> 493.8 GB/s`); `((v & 0x00070007u) << 9) | sign` maps `E2M1` (including `0.5`) to `FP16 × 2^-14` for `dpas.hf.hf` with deferred `16384.0f * scale` post-DPAS rescale, and inline vISA `asr (M1_NM, 32)` + `group_broadcast` base hoisting remove hidden IGC `mul acc0 / macl` K-loop instructions.
    - **Branchless `MXFP8` (`E4M3FN` + `E8M0`) -> `FP16 × 2^-8` unpack (`csrc/mxfp8.cpp`):** `((raw & 0x007f007fu) << 7) | ((raw & 0x00800080u) << 8)` + `2^(e+8)` scale eliminates 64 `goto`s per K-loop.
    - **Single-rounded pure-FP32 FMA `inv_sqrt` (`csrc/dsv41_reduce.hpp`):** Verified `0` errors across all `2,139,095,039` positive finite FP32 values on B70 (prevents 1-ULP Layer-1 MoE router flips without FP64).
    - **Low-RAM & High-RAM 3-tier offload primitives (`csrc/dsv41_store.cpp`, `csrc/dsv41_direct.hpp`):** Header-only raw-syscall `io_uring` `O_DIRECT` batch reader (`128`-row Engram batches + cold experts), 3-class Segmented LRU (`1/3` probation / `1/3` warm / `1/3` frequent to stop scan eviction), and anonymous `MADV_HUGEPAGE` Tier-1 arena + small pinned BCS DMA double-buffer filled via 12-thread AVX2 `_mm256_stream_si256` (avoids `96+ GiB` Linux Xe `userptr` pinning limits on 128 GB hosts and `malloc_host` pressure on 16 GB hosts).

## B70 community/model source refresh 2026-12-24

Read-only source survey; author-reported runs, not Arcane GPU validation. New model intake tickets are conditional on provenance, license, per-rank fit, exact state and matched quality/goodput. No models fetched.

- **NVIDIA Cascade-3 + new DFlash2 (one-card agentic candidate, [#647](https://github.com/steveseguin/b70-optimization-lab/issues/647)):** [Official Cascade-3 revision](https://huggingface.co/nvidia/Nemotron-Labs-Cascade-3-30B-A3B/tree/382ac0c782af4bf77e1648df08cbfd219b99dcf1) OpenMDW-1.1; [Bartowski Q4_K_M](https://huggingface.co/bartowski/Nemotron-Labs-Cascade-3-30B-A3B-GGUF/tree/c7f1d2f6a84bee199e8f31f2d7ae92b308beb1f5) 24.73 GB, not a universal quant due 32-wide tensors; [leventct DFlash2](https://huggingface.co/leventct/Nemotron-Labs-Cascade-3-30B-A3B-DFlash2/tree/1f5c1ff56801b2048ac8dbaecb8d7981dc857400) BF16 1.06 GB, 4.024 accepted/round incl bonus BF16 oracle, RTX4090 225→319 t/s (greedy Q8 KV, not B70). [B-Line v1.5.2–3](https://github.com/nxtlvlyt/b-line/blob/4cada389607739687174d6fb3d41e85df4c3ea86/CHANGES.md) B70 130.3→157 t/s sampled with distinct unpinned DBlaze-V2, 17.58 GiB NVFP4-Q8 target; compare with actual F16 KV. [B-Line #120](https://github.com/nxtlvlyt/b-line/pull/120) exact recurrent snapshots/append-only KV: one B70 28.6K follow-up TTFT 9.3→0.07–0.13 s, INT8 KV (not FP16); 68 MiB overwritten Mamba+draft state in pinned host RAM, separate captured parity and differing server chunk boundaries. Important when evaluating agent goodput, not a standalone runtime feature ticket before family admission.
- **NVIDIA Dory2.0 4B ([#648](https://github.com/steveseguin/b70-optimization-lab/issues/648)):** [Official GGUF](https://huggingface.co/nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/tree/a08b6fd522cfca5b2a5d63cb075073da944125c9) 8.24 GB BF16, OpenMDW-1.1; 1–4 loops, shared-weight lower-loop draft with full-loop verification, optional last-loop KV distinct from per-loop target. [B-Line v1.5.3](https://github.com/nxtlvlyt/b-line/blob/4cada389607739687174d6fb3d41e85df4c3ea86/CHANGES.md#L40-L42) B70 K4 65.9→78.5 sampled W4G32-Q8, 11K retrieval; [llama.cpp #32766](https://github.com/ggml-org/llama.cpp/pull/32766) draft blocked on rectangular GDN, not released SYCL support. Use same-loop F16 KV first, compare solved tasks/GPU-hour, not only tokens.
- **Tencent Hy4.1-flash + DFly2.1 ([#649](https://github.com/steveseguin/b70-optimization-lab/issues/649)):** [Official model](https://huggingface.co/tencent/Hy4.1-flash/tree/e08355106a4203e212bc512c809912a28d2509ff) Tencent Hy License 1.0; [author-linked GGUF](https://huggingface.co/AngelSlim/Hy4.1-flash-GGUF). [B-Line v1.5.4 guide](https://github.com/nxtlvlyt/b-line/blob/4cada389607739687174d6fb3d41e85df4c3ea86/docs/hy41-flash.md) reports 2 B70 IQ2_S 57.56 GiB 32.3→40.6 sampled with DFly2.1, 3 B70 IQ3_S 71.14 GiB 34.8→44.1, separate Engram FP8 61.47 GiB, int4 KV and int8 wire, 1M allocation but retrieval only 81.5K. Artifact hub unverified, no claim of lossless FP16 KV or faster than Wave28. [xe-serve #444](https://github.com/SergiioB/xe-serve/pull/444) separately reports official INT4 200.60 GiB streamed on one/two B70 PP with 32 greedy tokens equal, zero-spill compile; no throughput, drafter/TP/vision still follow-ups. Useful config/Engram hash oracle, not performance baseline.
- **SergiioB/xe-serve:** [#441](https://github.com/SergiioB/xe-serve/pull/441) joint ratio-optimal Muse adaptive-K TP2 (INT4, greedy) external C8 168.3→244.8 and C12 192.7→283.0 t/s, C16 previously rejected under fixed row cap, 322.6 joint; extends existing [#587](https://github.com/steveseguin/b70-optimization-lab/issues/587) and #134, not another scheduler ticket. [#427](https://github.com/SergiioB/xe-serve/pull/427) exact fractional-Q4 16-row layout, same binary one B70 BF16 KV K11 4K 88.3→103.5; 128K 62.3→70.0, 1195 kernel cases, no extra persistent VRAM. Specific to fractional INT4, conditional on [#592](https://github.com/steveseguin/b70-optimization-lab/issues/592); native GGUF route not same storage. [#435](https://github.com/SergiioB/xe-serve/pull/435) includes that layout + lazy parking (#635), penalties-aware verification via proof/fallback top64, BF16 K/V 2D loads and defer prompt checkpoint until first token. Tool-call presence penalty 35.4→188.4 t/s (different text), agent TTFT 4.25→0.29 s at 10–12K; no separate ticket until matching feature and isolated parity case.
- **gh14rekt/deepseek-v41-b70-epyc / Captain-Tripps:** [profile 261](https://github.com/gh14rekt/deepseek-v41-b70-epyc/commit/25ff6f8a79164f312fbfded255b7b2caaa75751a) eight-way index query-row partition and list exchange reuse existing [#637](https://github.com/steveseguin/b70-optimization-lab/issues/637) concept; native long append/known endpoint cone overlaps #641. TP8 parks idle neighbors only when host pool fits, not drop-in EP6 with 15 GiB RAM. [Profile 262](https://github.com/gh14rekt/deepseek-v41-b70-epyc/commit/489c5467818f75091809a45a7c7727453845d2c8) full boot checks 40 min vs validated short 233 s, 47 responses equal and timing within 1%; not reason to skip Arcane qualification. [Captain-Tripps correction](https://github.com/Captain-Tripps/b70-lab/commit/fa05fe175f62a8c22effce185f0d122b7fcdac2e): headline 407K/83s log was repetitive, ordinary 30K first cold 10.3→13.2 s (regression), second warm 250K 77.4→57 s; GLM5.3 grouped shape gate removal+2048 chunks improves long ordinary text 5–8%, not the 127K log 108→57 s. Distinct GLM runtime; never falsify dimensions in native kernel dispatch.
- **inferzero & Intel XPU kernels:** [inferzero corrected Dec24 before/after](https://github.com/rizagp/inferzero/blob/08c451141cf6d917df39d04e58ce16eba409030b/docs/before-after.md#changes-newest-first) #300/#301 one-scale expert quant + 2-plane dense residual, B580 Qwen4 UD-IQ4_XS 1650→2834–2850 warm prefill (separate ABBA pairs), fast +13% but decode -4%; A770 matched RAM +17%, not earlier 820→1300 cross-budget. B70 absent, extra scratch, prose KL changes; current Wave28 already advancing INT8 on different model, no blanket port. [vLLM XPU #797](https://github.com/vllm-project/vllm-xpu-kernels/pull/797) stacked #794 ragged/paged/sparse DSA fused transform K512 BMG 99µs B64/L65536 paged vs torch 3009µs; not matched existing Arcane native selector/reference candidate or K2048; track alongside #637. [#799](https://github.com/vllm-project/vllm-xpu-kernels/pull/799) PVC GRF workgroup limit topk12/16, no B70 result; relevant if Hy4.1 top16 is admitted.
- **Additional boundaries:** [B-Line #100](https://github.com/nxtlvlyt/b-line/pull/100) four B60 Muse int8 wire+local-poll bundle 20.69→17.96ms; one-hop alone 20.95, changed outputs, later [#116](https://github.com/nxtlvlyt/b-line/pull/116) fixes spin stall. [#119](https://github.com/nxtlvlyt/b-line/pull/119) drafter context sum 13.1→6.8ms per 2048 rows; only 1.5% whole 30K latency, multiple prerequisite flags, no B70; overlaps #593 and #589, do not copy wire. [llama.cpp #35740](https://github.com/ggml-org/llama.cpp/pull/35740) separate DFlash2 inject/draft graph arenas 3090 +3.2–3.6%, M4 flat, native graphs different. [#34996](https://github.com/ggml-org/llama.cpp/pull/34996) shared DeepSeek compressed-block pools Spark c8 68.1→72.7 t/s; unified layout top1 96.2% vs baseline, real 4.1 not tested; no lossless default.

## Dec 24 evening / Dec 25 UTC optimization radar (read-only)

### New sources to track

- **[Thotheris/arclight](https://github.com/Thotheris/arclight/tree/9b0cc63f9132931da51e84a0c2d6d02a7f8aaf6a)** — new B70 native C++20 Level Zero/ocloc/nGEN Muse 1.5 stack, extensive [optimization ledger](https://github.com/Thotheris/arclight/blob/9b0cc63f9132931da51e84a0c2d6d02a7f8aaf6a/docs/benchmarks/optimization-findings-ledger.md), exact source revisions and raw receipts, but no license confirmed in repo metadata (read/reference only, no code reuse). One B70, official QAT with A8 per-group256 (not publisher's exact activation recipe), DBlaze-P8, Q4 global KV: HTTP pooled sampled C1/C4 129.91/185.93 t/s (one run each, C4 warm vs C1 cold); greedy C++325/prose101, no broad extrapolation. BF16 KV CLI W23 sampled 146.65→155.63, four domains, same-seed hashes. Track 3 kernel accounting: draft attention at 2048 5.909→0.356 ms (DPAS splitKV), top16 .956→.149 ms; target 16K M24 q4 cache 85.31→80.96ms. Track 1 batched draft commit, Track 2 joint proposals C4 sampled150.36→169.78; #587/#590/#591 already cover relevant classes. Track 4 depth-1 tile rescue false positive (greedy tau unchanged -0.14%, pooled +0.25% noise); do not promote. Short wide-linear/serial-attention 156-ID coding cold181.5→98.7ms Q4, CLI BF16 KV 912→1662 t/s; current native Muse already widest eligible projection then row/verify-capped attention ([source](https://github.com/steveseguin/b70-optimization-lab/blob/9d7ccc527510b66083f53e3a6353f48c49a1bae5/arcane/src/models/muse_glimmer_graph.hpp#L1646-L1685)); no wholesale port. Exact full endpoint top64 cache warm3–6ms limited to bounded sampler; native greedy endpoint already reused, sampling N-1 preserved; do not bypass full-logit/grammar/penalty requirements. 1M reservation tested but recall only ~3–4K. [QAT/EXL3 comparison](https://github.com/Thotheris/arclight/blob/9b0cc63f9132931da51e84a0c2d6d02a7f8aaf6a/docs/benchmarks/p4-qat-vs-exl3-shootout.md) QAT34.69 vs EXL3 5.0 22.39 plain, 2/4 vs 4/4 BF16 continuation, tiny four-prompt quality sample; not equivalent.
- **[Treggat/B70-Inference-Cookbook](https://github.com/Treggat/B70-Inference-Cookbook/tree/18125a59c974306c4dac96b509276826e5156143)** — replaces archived vLLM and llama.cpp cookbooks, MIT docs/scripts, Apache-2.0 Xenithium patches. [Qwen4](https://github.com/Treggat/B70-Inference-Cookbook/blob/18125a59c974306c4dac96b509276826e5156143/fusion/qwen4-35b-a3b/README.md) one B70 matched AutoRound W4A16 G128 FP8PLE, same prompts Fusion vs private-audio-adapter vLLM: 399–423 vs181–184 code, 180–186 vs84–95 28.6K prose, 619 vs623 correct/700, 5.6 vs10.8 sec/right; single runs, host 64GB, not native Arcane. [Muse](https://github.com/Treggat/B70-Inference-Cookbook/blob/18125a59c974306c4dac96b509276826e5156143/fusion/muse-glimmer-1.5-30b/README.md) GPTQ Int4 (diyarcelik, not official QAT), official 4-bit draft, low effort 629/700 vs default xhigh 593 with 46 truncated; after rerunning truncated only,626/700, request seconds/right5.2 vs30.0, output tokens/right276 vs1604. Use comparable completion budgets and fresh full repeats, not automatic claim low is superior for agent code. 491K recall 5/5; no Muse vLLM control. [Results sheet](https://github.com/Treggat/B70-Inference-Cookbook/blob/18125a59c974306c4dac96b509276826e5156143/docs/results-sheet.md) useful for task-goodput/valid tool calls/perplexity methodology.
- **[josehr983/asymarc](https://github.com/josehr983/asymarc/tree/d89f3ecbd521952a4295e3ccb935d586be4a74ee)** — MIT + Apache-2.0 B-Line/Xenithium derivative, first concrete mixed B60+B50 Muse INT4/DFlash2 WSL2 case found, greedy only/int4 KV/int8 activation/wire. [Benchmarks](https://github.com/josehr983/asymarc/blob/d89f3ecbd521952a4295e3ccb935d586be4a74ee/docs/benchmarks.md): 4K 2139→3366 pp, AR30.7→42.6, code234.8→313.3 vs B60, top1 97.1% vs its own 16-bit activation/KV; 2:1 MLP/head split by measured role cost, attention primarily faster card, duplicated model for separate prefill pipeline. [#655](https://github.com/steveseguin/b70-optimization-lab/issues/655) only planner then mixed silicon if already available; do not assume mixed B70/B580 or QAT wire capability.
- **[sybil-solutions/glm53-flash-b70-usb-offload](https://github.com/sybil-solutions/glm53-flash-b70-usb-offload/tree/6bc8e8f84a3df0ec068fb0f065fa37073b4be323)** — MIT Mac M4 16GB + B70 USB4 custom userspace backend and EXL3 direct reads of GLM5.3 3.05bpw 117GiB; 93.4K cold707 pp/s, decode only2.7 c1/3.5–3.7 c4, 98.61% top1 vs same EXL3 reference. Specialized host, not B70 EP6 and Q8 KV/Metal/SME/USB constraints; retain as offload pattern, no driver changes or speculative hardware advice.
- **[WelcomeToTheWeb/XeWay](https://github.com/WelcomeToTheWeb/XeWay/tree/b68eb2c1c006198a0a6e186e2b394d3740edaf5f)** — XeStrata/XeMaya management and probes, mixed license unverified. Useful model fit/quality labeling, dual-card telemetry and long-context media qualification receipts in MODELS.md; separate engine checkout, not faster than Arcane claim. Installed image VRAM choice tests only on CPU, not GPU. Do not treat fork/config screenshots as measured kernel gains.

### Actionable leads and boundaries

- **[#652](https://github.com/steveseguin/b70-optimization-lab/issues/652)** [xe-serve #97](https://github.com/SergiioB/xe-serve/pull/97), native Qwen3.x FP16 KV row/head-pair load reuse: 1 B70 BF16 KV Qwen3.5-4B XeBit4+MTP2 262K text27.3→43.7/code25.4→44.3 t/s, bundle not kernel-only; 256-token regressions. Preserve native per-row split exactness; no broad port or already-present KV-only catchup redo.
- **[#653](https://github.com/steveseguin/b70-optimization-lab/issues/653)** [B-Line #134](https://github.com/nxtlvlyt/b-line/pull/134), 4 B60 Muse QAT INT4 KV incremental 16.87→15.87ms short and 17.96→16.85 at30K only with stack #131–133, exact prefetch output; use actual idle exchange headroom or stop, packet175 serial prefetch negative remains. [#132](https://github.com/nxtlvlyt/b-line/pull/132) top16/conv/tree bundle 18.08→17.85ms, tree arithmetic differs; #131 small helpers KL.020/top1 96.2%; #135 4096 chunk slower than 2048, no cap raise priority.
- **[#654](https://github.com/steveseguin/b70-optimization-lab/issues/654)** [Captain-Tripps Dec24](https://github.com/Captain-Tripps/b70-lab/blob/65178c2a874a3a8cc89ad4dfae45b2a6a7798469/linux-port/README.md#writing-and-fresh-text-2026-12-24) 4 B70 Maya-XS cold136K 42.2→30.5s at16→64 readers, warm28.9; native32 already, equal total io_uring QD and 2MiB global staging budget, cold trace first. Same source [GLM two-pair experiment](https://github.com/Captain-Tripps/b70-lab/tree/65178c2a874a3a8cc89ad4dfae45b2a6a7798469/glm-5.3/sycl-port/experiments/2026-12-24-two-pairs-linux) four B70 Maya-M 65.1→72.0 stock, attention share reclaimed initial 20–25% prefill regression; packed Q6_K one-card162→138µs (Linux corrected from176 Windows); live texts changed on quant/rounding. DeepSeek equivalent Q6K layout rejected (14→24.8µs), don't repeat. Native W28Q already has all-head H64 and W28T sort dispatch; no separate generic head-sharing ticket.
- **Additional evidence for existing issues only:** [B-Line #123–125](https://github.com/nxtlvlyt/b-line/pull/125) Hy4.1 longer-context fix and warm prefix; #649 admission prerequisite for exact pack/license and matched KV; [xe-serve #439](https://github.com/SergiioB/xe-serve/pull/439) INT8 wire scale slab capacity bug, not current native FP32 gather; [inferzero #303](https://github.com/rizagp/inferzero/pull/303) only B50 1024-thread dispatch changes +3%, B70 not eligible; [#297](https://github.com/rizagp/inferzero/pull/297) narrow DPAS B50 micro 1.45×–3.69× with changed scales/rounding and some spills, no engine result; [llama.cpp #35836](https://github.com/ggml-org/llama.cpp/pull/35836) B60 Vulkan Mesa pp8+16%, native SYCL DPAS not same path. [c0ven #388](https://github.com/avra-m3/c0ven/pull/388) skip DFlash when all plausible lengths lose to lookup; replay only, no measured speed, overlaps #650/copy policy.
- **Draft/model intake rejected or hold:** [Xylolabs Muse 1.5 GGUF](https://huggingface.co/Xylolabs/Muse-Glimmer-1.5-30B-GGUF) Q4KM drafter1.697GB vs official1.884 (~10% smaller), same claimed acceptance, CUDA shared GPU only; third-party target quant KL changes, no B70/major fit evidence. [ProCreations Flash-Next DSpine preview](https://huggingface.co/ProCreations/Qwen3.8-Flash-Next-DSpine-preview) custom CPU research export, slower MTP estimate, no hybrid speedup, Qwen Community license plus training provenance restrictions; not a rollout. [Draft calibration](https://arxiv.org/abs/2611.33111) proposes proposal-only temperature scaling with actual rejection probability, up to ~10% acceptance in external runs; lab [earlier top-k calibration negative](https://github.com/steveseguin/b70-optimization-lab/blob/9d7ccc527510b66083f53e3a6353f48c49a1bae5/experiments/qwen36-27b-autoround-int4-b70/notes/2026-07-04-draft-topk-calibration-diagnostic.md) and native target-only sampled verify differences mean hold until exact proposal distribution pathway and isolated evidence. Don't change target RNG/logits.

## December 25 morning radar: one-B70 Muse focus

New external results are not matched native results. The existing W1H single-card QAT + FP16 KV lane is the control; avoid duplicate work already landed in Waves 1B–H.

- **[#659](https://github.com/steveseguin/b70-optimization-lab/issues/659)** — [xe-serve #471](https://github.com/SergiioB/xe-serve/pull/471) post-verify L0 replay with position/tree metadata, merged head 44c8b286, external one B70 sampled mixed suite median 85.16→95.15–96.95 t/s, EXL3 + INT4 KV, graph/tree/sampling bundle. [#477](https://github.com/SergiioB/xe-serve/pull/477) fixes logical ancestor tile order (physical sibling padding changed reduction order); 20/20 author parity in both thinking modes. Arcane already uses Gumbel-based sampled verification and has W25T native graph primitives, so only try model-specific post-verify replay if actual W1H host tax supports it. No new RNG, target precision or fixed tree depth.
- **[#660](https://github.com/steveseguin/b70-optimization-lab/issues/660)** — [xe-serve #470](https://github.com/SergiioB/xe-serve/pull/470) idle NVMe tier for existing host snapshots, CPU-only 2GiB/8 conversations 2.95s write/0.90s read on Gen4 NVMe, their assumed re-prefill 17s; not a Muse or GPU result. Arcane Wave24M already has compact pageable RAM snapshots. Only investigate meaningful evicted-prefix reuse, explicit opt-in process/session-local scratch, bounded quota and exact artifact/layout/token identity; preserve RAM behavior and do not introduce persistent retention by default. [Arclight #6](https://github.com/Thotheris/arclight/pull/6) proposes shared pinned staging and 16MiB batched layer copies, modeled 52→6 flushes at 4K, no GPU receipt; overlaps existing #588, not justification to change pageable-cache policy.
- **[#661](https://github.com/steveseguin/b70-optimization-lab/issues/661)** — [ISTA-DASLab Muse IQ3_XXS and revised drafter](https://huggingface.co/ISTA-DASLab/Muse-Glimmer-1.5-30B-GSQ-RCO-GGUF/tree/910b6e20c9764098ef08b708df2e2be98a3c8394). IQ3_XXS 12.63GB including BF16 embedding, mean score 93.66 vs BF16 93.93 (xhigh, three task families, repeated); single DeepSWE run inconclusive. Updated BF16-origin draft 1.88GB retained 13 DFlash tensors BF16, 11% fewer target passes greedy / 4% sampled than its previous 1.65GB CPU-test draft, not compared to Meta QAT. Native target loader currently rejects mixed projections, so this is a capacity/quality intake and draft-only comparator, not a replacement for W1H uniform QAT kernels.
- **[incoai Qwen4 long-context fine-tuned DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2/tree/c5a9152602aa9af9165e518f1df3aa09688217fe)** — Apache-2.0, 790 MB BF16, same five-layer 2048-wide/block8 2K SWA geometry as RadixArk; taps [19,23,27,31,35], 256/top16 selector, 248077 mask, no published own A/B throughput. Inco is already an acceptance comparator in #577 (publisher DSpine2 4.02 vs incoai 3.14); native catalog's RadixArk/DBlaze remain controls. Pin actual features/tensors/target and run only as same-architecture comparison, not new port. [Inco Inkling-2-Mini DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) 0.5B BF16 H200 acceptance 3.90–4.97 vs DSpark 2.95–3.66 at block8/official sampling; current lab already has an Inkling DFlash2 GGUF, verify source lineage before suggesting any redundant download.
- **[ayoubhammal/jit-speculation](https://github.com/ayoubhammal/jit-speculation)** (license not confirmed, reference only) and [Dec21 paper](https://arxiv.org/abs/2612.35758v1). Request-local online kernel regression on target hidden states, no trained companion, H100 BF16 eager b1 average 2.0–2.7× over plain, acceptance improves 3.4→5.0 with long outputs. Accurate trained drafter still faster in one tested family; FP64 regression matrices grow quadratically with hidden width, FP32 unstable, repeated output-head cost, no Xe2 result. Research-only for models without an adequate matched drafter; do not replace a fast draft or add FP64 GPU kernels. No cross-request training or retention by default.
- **Existing leads only:** [xe-serve #476](https://github.com/SergiioB/xe-serve/pull/476) 256MiB host ngram, external dual B70 EXL3/quantized KV cross-turn +14.5% / 256K +24.6%, multiple stacked changes; already documented in #650, session isolation required (no global raw-token persistence). [#469](https://github.com/SergiioB/xe-serve/pull/469) NemoChonk #579 additional comparator: 2 B70 MXFP4 MTP3 256K prefill 2529→5540 t/s, includes exact block-max pruning, FP8 indexer and chunk changes; one B70 EXL3 3.12bpw/24GB host 105.82→123.35 decode with output divergence in one greedy audit. DFlash2 loses to native sparse MTP at 256K (75.2 vs124.7), not a separate draft priority. [#468](https://github.com/SergiioB/xe-serve/pull/468) device-only events/dispatch caches and bidirectional BCS, CPU/static only, extend W25T only where measured launch/transfer gaps justify. [c0ven #389](https://github.com/avra-m3/c0ven/pull/389) reserved spare arena eviction copies and [#390](https://github.com/avra-m3/c0ven/pull/390) skip slow speculative exchange round both explicitly awaiting GPU, already related to #584/#643; no new issue before real ABBA. [B-Line #138](https://github.com/nxtlvlyt/b-line/pull/138) AVX2 tiled CPU vision fallback 17.5s→2.08s 640×240 on Core Ultra 270K+ / dual B70, AVX512 only compile-tested; native Muse GPU ViT already ~0.28s at512px, no reason to move vision to CPU unless VRAM shortage forces it. [llama.cpp #35866](https://github.com/ggml-org/llama.cpp/pull/35866) 1 B60 Qwen3.5-0.8B +1.4% single-token convolution/cache fusion, Arcane already fuses native conv in existing lanes, no new issue without actual unfused seam.

- **[#662](https://github.com/steveseguin/b70-optimization-lab/issues/662)** — [IntelLabs/X-Forge](https://github.com/IntelLabs/X-Forge/tree/c1f4f73dca798a77174a3a9b9924bbe1bd9fb389) (Apache-2.0, formerly Xe-Forge), [external-benchmark interface](https://github.com/IntelLabs/X-Forge/blob/c1f4f73dca798a77174a3a9b9924bbe1bd9fb389/docs/KERNEL.md#L207-L269), [B70 paper/results](https://github.com/IntelLabs/X-Forge/blob/c1f4f73dca798a77174a3a9b9924bbe1bd9fb389/docs/RESULTS.md) actual 2.8× geometric mean vs 24 initial vLLM configurations (not vs Arcane), useful automated trial/roofline/validation source. Native exact oracle, resource cap and isolated CPU callback first, no install/run/extra tokens/driver changes automatically. [intel/gpu-ai-skills](https://github.com/intel/gpu-ai-skills/tree/d97cd4f5495e2d74546182b678fb27352fe0fd2c) Apache-2.0 official model-fit, preflight, profiling unitrace/VTune reference; compare measurement methodology without installing skills globally or executing remediation.

## December 25 evening radar: task goodput, Muse serving and pending drafters

Native baseline is now [Wave-2J / Wave-29L at 9021fdc6](https://github.com/steveseguin/b70-optimization-lab/blob/9021fdc662a382afd983503272fce62a52cdece9/CURRENT.md), one B70 Muse UD-Q5_K_XL with 512K FP16 KV or separate 1M hybrid-Q8 mode, and DeepSeek EP6. External scores and timing do not qualify native dispatch.

- **[inclusionAI/Agent-Venus](https://github.com/inclusionAI/Agent-Venus/tree/d7ea1fa7e4b6bb62796eea1857d590e5d517fa60)** (Apache-2.0) publishes benchmark CSVs, codebook and model-specific tool schema; serving examples explicitly config-checked, not GPU-verified. [Agent-Venus 35BA3B](https://huggingface.co/inclusionAI/Agent-Venus-35BA3B/tree/b462b7c093d38d35e2fb877cf90a160667fc4a34), Qwen4 fine-tune, actual 114GB BF16 / ca.57B stored including PLE and vision despite 35B/3B headline. Same-harness capability57.3→64.3; VisBrowse64.5→72.8 with 81.4% less output, OSWorld-Verified61.2→83.1, no B70 measurement. [Bartowski Q4_K_M](https://huggingface.co/bartowski/Agent-Venus-35BA3B-GGUF/tree/990cd140ac8e9fa6a793369818792e19c3d989fe) 36.13 GB, exact file digest in [#663](https://github.com/steveseguin/b70-optimization-lab/issues/663). Metadata-only PLE/fit/quant/template/vision/MTP preflight, score seconds/correct task, no blanket base-drafter compatibility or remote-code execution.
- **[#664](https://github.com/steveseguin/b70-optimization-lab/issues/664)** — [B-Line #147](https://github.com/nxtlvlyt/b-line/pull/147) head ddbe6df8 one-B70 Muse W4 QAT + DBlaze P8 INT8 KV: shared 64-row global KV pool of 1M tokens for 8 slots uses 26.5 GiB, 24/24 answers with eight 125K histories and resumed preempted request; 24/24 one 962K plus seven 20K. Single-run speed flat; no FP16/disk/TP2/4 evidence. Arcane Muse currently one slot only, so CPU ownership/capacity first, exact FP16 two-slot prototype before hybrid/DF2. [xe-serve #489](https://github.com/SergiioB/xe-serve/pull/489) graph/depth bundle 2-slot 98.94→113.90, 4-slot 156.26→189.03 agg t/s but 10/14 exact vs serial; [#487](https://github.com/SergiioB/xe-serve/pull/487) vision prefix reuse (3/4 bit-exact), preserve Arcane full digest/projector identity and reject partial image spans. No truncation of identity or default global retention.
- **[#665](https://github.com/steveseguin/b70-optimization-lab/issues/665)** — [xe-serve #493](https://github.com/SergiioB/xe-serve/pull/493) merged head 0950f1b2, one/two B70 EXL3 4bpw, default INT8 prefill, 17,889 tokens one2858.4/TP2 3909.4/PP2 4793.2 t/s. TP2 uses INT8 wire, 80/80 parity concerns one and TP2, not PP2; no native FP32 proof. CPU placement/wavefront model and existing paired card only if justified, distinct from #593 TP row-lane overlap. Same upstream wave has 2-card sampled arithmetic heterogeneous results, not a native default recommendation.
- **[FuseSpec (NVIDIA/Cornell, paper v1)](https://arxiv.org/html/2612.37709v1)**, Dec22, CC BY 4.0 paper: row-gated LoRA uses one frozen target pass to verify and provisionally draft the next round, micro-verifier predicts viable prefix. Author GB200 FP8 b1 results Qwen3.8-27B and Gemma4-26B-A4B, 30–51% mean decode gain vs DSpark on SPEED-Bench, 46–79% at 16K across tested families; changed serving/precision and cost assumptions. [Promised Qwen3.8 adapter](https://huggingface.co/nvidia/FuseSpec-Qwen3.8-27B) unavailable at check; Appendix C says checkpoints/runtime/SGLang patch planned. Watch only; no issue/implementation until actual artifacts and license, compare #594 proposal-only LoRA.
- **[DraftBridge paper v1](https://arxiv.org/html/2612.23924v1)** (CC BY 4.0): extends lookup anchors with predicted tokens, merges contextual continuations into same bounded tree, measured DFlash/CaDDTree code gains 1.052–1.528× on A100 BF16 greedy b1 8B, general ≤1.15× across all hosts. Code promised upon publication, not verified. Distinct later refinement to #650, only after existing exact copy-first gate, no request-crossing corpus or larger verifier budget inferred.
- **Hold restricted weights:** [Loyal Puli 1.5 TQ1_G](https://huggingface.co/LoyalAI/Loyal-Puli-1.5-30B-GGUF/tree/1942c4667ec1ac4ba2c64513739f3b99390ab983) 7.6GB, SHA256 e6005c21f57c8383d57fb9cb3c44c972dde7b3c69545af1fd8d9f3ce4c52182c, rotated ternary with per-channel scaling and custom llama.cpp patch, M5 max 40.7 tok/s, no Xe2. NAL §10 attribution and §11 bars automated Anthropic-product workflow integration and use for evaluation/improvement; conflicts with mixed-agent lab workflow, **do not intake**. [Fermion Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) 4.80GB custom Inkling weights + 131MB draft, author 86.97 vs 88.01 mean benchmark, 102.1 Mac M5 tok/s, H100 batch288 2073 aggregate; draft off >32K, Fermion-KV compiled binary, only Apple/NVIDIA supported, community licence1.1 non-OSI, qualifying commercial use registration/thresholds. Wait for transparent portable format/source and licence review, no binary/download.
- **Deduplicated/held:** [B-Line #146](https://github.com/nxtlvlyt/b-line/pull/146) adaptive prefill feedback p95 250→73ms four decoders plus64K, newcomer TTFT +44% and one 3.54s max gap; lab already independently added to #136 Dec25, no duplicate. [xe-serve #496](https://github.com/SergiioB/xe-serve/pull/496) fixes sampled-LRU quadratic cache scan; Arcane [Engram RowCache](https://github.com/steveseguin/b70-optimization-lab/blob/9021fdc662a382afd983503272fce62a52cdece9/arcane/src/models/deepseek41_engram.hpp#L1134-L1207) has four-way set-associative bounded scan, stripe lock and complete-row publish; no equivalent defect. [inferzero #313](https://github.com/rizagp/inferzero/pull/313) final B60/B50 barrier-free 128-GRF gather ~10–21% isolated but only 0.2–1.5% decode improvement, native W29J already coalesced EP combine, no separate generic port. [llama.cpp #35916](https://github.com/ggml-org/llama.cpp/pull/35916) B580 Vulkan early INT8 expert matmul 1.44–2.44× micro at n32 vs old vector dispatch, not matched native DPAS; #373 prior cold-DRAM low-bit negatives and W29E–K native variants, no evidence of equivalent threshold. [#35907](https://github.com/ggml-org/llama.cpp/pull/35907) Radeon 8060S-only small expert prefill with Q6 rounding change; no Arc win. [c0ven #379](https://github.com/avra-m3/c0ven/pull/379) NemoChonk port split merged, body still calls for card test, no matched GPU receipt beyond existing #579. [LyriC-spec](https://github.com/LyriC-spec/intel-arc-pro-b70-llm) b13537 corrections/upstream vs patched, USB4 40/80 Gbit startup and transfer changes but decode equal, Qwen4 PLE80K+ and Muse Q8 long context already different native capabilities; retain comparison only.

## December 26 morning: exact-capacity experiments and quant selection

Native baseline [94dfef53](https://github.com/steveseguin/b70-optimization-lab/blob/94dfef531dbdd52726d8d83d7ebb9aa1ba638b32/CURRENT.md): Muse W2T hybrid Q8 16K prefill 1878.5 vs F16 1862.1 (separate formats), Lossless DSpark3 51.18 mean; DeepSeek W30E exact top-k acceleration followed by W31 opt-in FP4 KV (FP16 retains default, W31 math/prose draft yield falls; #668 tracks quality/capacity). Do not confuse approximate modes and exact performance receipts.

- **[#669](https://github.com/steveseguin/b70-optimization-lab/issues/669)** — [c0ven #403](https://github.com/avra-m3/c0ven/pull/403) and [#404](https://github.com/avra-m3/c0ven/tree/92347b30361799d4020625bdb9c6793b9efa2f82) MIT, stable 2MiB Level Zero VM pages loaned between KV and expert cache, two-card Nano32K smoke 371→377 experts and back on KV growth, finite logits/no leaks, not exact or speed evidence. Independent [xe-serve #380](https://github.com/SergiioB/xe-serve/tree/490f85d0ec6f5285c71555a57581d1754847b713) B50 Qwen4 mixed EXL3 4.17bpw, INT8KV, v0.18.0: 63→65.9 decode and 1133→1369 P16K, 6/6 seeded parity, 1600 slots lent and reclaimed over 14 rounds; main CPU only, not Arcane. Native VmmKvPool has stable VA and reuse; DeepSeek fixed Tier0/probation budget independent of live prefix. CPU-only capacity/hysteresis/fencing study first for offloaded ranks, retain FP16 and same weight precision. Distinct from victim scoring #643 and Qwen KV growth #262.
- **[#670](https://github.com/steveseguin/b70-optimization-lab/issues/670)** — [B-Line #150](https://github.com/nxtlvlyt/b-line/tree/fda274544bf0d89bd25ee10bd50d9ddc569d63f1) 2B70 Muse TP2 INT8 KV+KVQSA, host-canonical global KV staged once/layer for prefill: P32K2235→3046, P64K1643→2834, P128K1074→2442, 32/34 quality both, prompt counts vary up to 2.1%; 264.1MiB/rank at1M for their formats. Native resident KV only; conditional future host-backed path following #664, not a recommendation to replace resident or reduce precision, first estimate FP16 size/PCIe economics.
- **[#671](https://github.com/steveseguin/b70-optimization-lab/issues/671)** — [xe-serve #442](https://github.com/SergiioB/xe-serve/tree/e92195544bce013e321c2e4fd979ef5ed4b279cf) pinned-RAM BF16 vision linears + 52MiB reusable device staging on B50 (3/3 greedy parity, 24/24 value checks, image after117K, one large-image OOM at tighter config); [#513](https://github.com/SergiioB/xe-serve/tree/83690d841a99a8db36e70c16ce97314b62e8419b) dual B70 playbook 3.58→0.06GiB resident weight bytes/+297ms image with OCR parity. Not total VRAM or Arcane validation. Native GPU projector allocated at start; test only actual supported format, unchanged encoder math/projector identity, total cap and image scratch, text-context capacity first, no CPU-only or draft eviction default.
- **[kindlingai/quantmark](https://github.com/kindlingai/quantmark/tree/f06731321322e01c6847b693963bfbafff7d7bdd)** Apache-2.0, [spec](https://github.com/kindlingai/quantmark/blob/f06731321322e01c6847b693963bfbafff7d7bdd/SPEC.md), [machine-readable per-family results](https://kindlingai.github.io/quantmark/api/v1/models/muse-glimmer-30b.json), [Muse comparison](https://kindlingai.github.io/quantmark/models/muse-glimmer-30b/), [public teacher packs](https://huggingface.co/datasets/kindlingai/quantmark-teacher-packs). New quant ranking reference: exact full-vocab FP64 KL from matched teacher, separate 32K tail, source/format/receipt identity, public/private alarm, not solved-task score or local serving speed. API top20 is only a lower bound, do not equate it with exact teacher KL. 46 active Muse arms as of check; Unsloth UD-Q5_K_XL KL0.0025/20.3GiB reported vs Bartowski Q4_K_M0.0103/16.1 and NetProjects LayerFit Q4_K_M0.0111/15.8, Unsloth UD-IQ4_XS0.0121/14.6. Reported footprint excludes Arcane-specific full runtime needs. No new model intake purely on tiny rank deltas. [LayerFit docs only](https://github.com/internet-projects/layerfit/tree/d27a5118059529f6e8d511ccd78433947fc138ff) GPTQ+scale refit and broad calibration; scripts/tuned settings not released. [Muse LayerFit model card](https://huggingface.co/netprojects/Muse-Glimmer-1.5-30B-GGUF) Apache-2.0 normal GGUF, Q4_K_M16.9GB SHA2561fc645712e4a6048b59f92200ab1fc211ec37fb052c7ff3140d0f9888d27c51e; Q5_K_M18.5GB SHA256edf65dcb968770c310d8e39633d17c05586e47e53eb94f17c3ef06f24ee7119b. Publisher older 1.6GB Q4 and 3GB Q8 drafts from same Meta assistant lineage; Mac results only, no evidence superior to current draft/#661. No remote code (TCQ is separate MLX).
- **Hold/dedup:** [B-Line #128](https://github.com/nxtlvlyt/b-line/pull/128) B390 iGPU TP1 resumable layer-part scheduling at LP60, 4×8K +24% aggregate 12.29→15.24 and max TTFT144.05→118.68s, +121MiB GTT, controlled 8/8 greedy pairs; full 64K final answer absent and B70/TP4 validation pending. Conditional future #664/#136 once real Muse wide slots exist. [#151](https://github.com/nxtlvlyt/b-line/pull/151) Hy4.1 two B70 IQ2S mix reads IQ grids once per32 rows rather than8, 53K cold 109.4→45.4s one run each, 24/24 document questions; no IQ2XXS real pack, INT4KV/DFly and no native model support, useful #649 follow-up not new intake. [#152](https://github.com/nxtlvlyt/b-line/pull/152) missing fixed-slot KV record on disk restore Hy4.1/Dory2 produced other conversation answers; no native path yet, retain exact isolation gate in #660/#648/#649. [xe-serve #508](https://github.com/SergiioB/xe-serve/pull/508) TP2 graph+r16 global attention bundle c2+12.6/c8+2.9%, #659/#664 dependencies; [#509](https://github.com/SergiioB/xe-serve/pull/509) 8192 prefill cap +13–17% P4/16K TP2 but existing #136 adaptive budget; [#510](https://github.com/SergiioB/xe-serve/pull/510) EXL3 row cap and single-wave K1 c8 gains not a reason to change native verifier cap #590. [inferzero #318](https://github.com/rizagp/inferzero/pull/318) QSA INT8 windows sparse list, A770 32K MTP +31.7% but changed reduction/long-context KL, native W30E top-k/other path and #652 precision gates; no default port. [vllm-xpu-kernels #794](https://github.com/vllm-project/vllm-xpu-kernels/pull/794) BMG topk512 3.37× vs upstream, MoE sort interfaces and persistent top-k; native W30E already 2.72× native selection and #634 measured no-go for Qwen selection network; only revisit actual residual profiler cost. [Basalt 1214 GSQ](https://huggingface.co/keneth-arias/DeepSeek-V4.1-Flash-1214-Unbound-GSQ-RCO-IQ1) external dual RTX5070Ti native MXFP8 vs Q8 DSpark 36.38/36.43 tok/s fixed tiers, BF16 35.32, all diverge on code from draft-off; native Q8 already active, not a new drafter or a portable artifact, #639 and Wave30F relevant.

## 2026-12-26 evening radar (Toronto; Dec 27 UTC)

| Candidate and status | Primary evidence and Arcane handoff |
| --- | --- |
| **DiffuSpace / Clover-35B-A3B-Preview, new intake.** A Qwen3.6-derived text-only 128K GDN/MoE with bidirectional block preview (same weights as the causal checker), not an ordinary draft replacement. Official Q4_K_M 23 GB, Q4_0 19.59 GB, Apache-2.0, potential one-B70 fit only after state/scratch/FP16 KV. MIT dllm.cpp standalone exact path width16/eight experts/rollback; default HTTP entropy threshold and six-expert path is approximate. SGLang's exact mode does not yet reproduce plain AR bit-for-bit; no B70 proof. Compare same-checkpoint AR vs self-spec and time-to-correct against native Qwen4/Inkling; reject a full port if costs or quality do not justify it. | [Model revision 83913369](https://huggingface.co/Diffuspace/Clover-35B-A3B-Preview-GGUF/tree/8391336978e58b1b189e8972da663de6e55be17c), [technical report v1](https://arxiv.org/abs/2611.24636v1), [dllm.cpp 1a9fed72](https://github.com/DiffuSpace/dllm.cpp/tree/1a9fed72beb18d69b01f11d8ad5db5c7aa99733f), [Strata-dllm clover-support 78c90841](https://github.com/BoomMccloud/Strata-dllm/tree/78c9084156fa895c28abe588b7c73b3c13f33dde), [Dec 25 deployment update](https://huggingface.co/blog/Diffuspace/clover-local-deployment-update), [SGLang #46927](https://github.com/sgl-project/sglang/pull/46927); [Arcane intake #688](https://github.com/steveseguin/b70-optimization-lab/issues/688). |

**Changed evidence / dedup:** [xe-serve #502](https://github.com/SergiioB/xe-serve/pull/502) now beats PP2 with improved TP2 (P15,029 5494 vs 5127 tok/s; INT8 wire and several bundled kernels), reversing the previous topology lead; [#665 follow-up](https://github.com/steveseguin/b70-optimization-lab/issues/665#issuecomment-8109161795), #593 and #135 K31 already cover overlap and RoPE. [xe-serve #511](https://github.com/SergiioB/xe-serve/pull/511) external pooled two-B70 +4.9%, C8 edited code +18%, single-B70 mixed only +0.9%; no default global/persistent corpus retention or lossless KV substitution; [#650 follow-up](https://github.com/steveseguin/b70-optimization-lab/issues/650#issuecomment-8109162518), W2O request-local graft already exists. [xe-serve #441](https://github.com/SergiioB/xe-serve/pull/441) joint adaptive admission at TP2 C8 +45.4%, C16 newly feasible, hardware/KV detail not fully specified; hold until #664 multi-slot exact target support exists, then compare fixed/independent adaptive vs joint allocation with actual per-slot QoS. [B-Line #146](https://github.com/nxtlvlyt/b-line/pull/146) adaptive chunk latency already covered by #136, merged now; 4 decoders +250K P95 gap 269→73 ms but TTFT +6% and mixed-output equality unproven. [xe-serve #516](https://github.com/SergiioB/xe-serve/pull/516) exact BF16 vision FC1+bias+GELU single B70 340→298 ms already has an analogous fused epilogue in Arcane's `muse_glimmer_vision.hpp`; not a new fusion proposal. [xe-serve #520](https://github.com/SergiioB/xe-serve/pull/520) lower-workgroup top64 ballot insertion has compile/spill checks but no B70 timing; hold. [c0ven #390](https://github.com/avra-m3/c0ven/pull/390) deferred expert swaps failed long decode (paired −12.76% and differing output), no port. [vllm-xpu-kernels #485](https://github.com/vllm-project/vllm-xpu-kernels/pull/485) mix-batch Split-K micro +25–32% but B70 Qwen2.5 BF16 end-to-end flat, no priority. IncoAI Qwen4 long-context DFlash2 checkpoint is Apache-2.0 and 790MB BF16, held without comparative evidence versus current DBlaze-FT. No downloads, runtime tests, or model acquisition performed.

## 2026-12-28 — Liquid AI matched LFM draft references

- [Liquid AI model releases](https://huggingface.co/LiquidAI) and [technical blog](https://www.liquid.ai/blog/lfm2-5-24b-a2b): monitor matched LFM2-family target/draft checkpoints, tokenizer/geometry and publisher evaluation records. [LFM2.5-24B-A2B-DSpark, Oct 21 pin e052e5b](https://huggingface.co/LiquidAI/LFM2.5-24B-A2B-DSpark/tree/e052e5b1dd103c38cdd4f8ddc068d7dea4586f55) is a 327.7M BF16 draft (655 MB stored, LFM Open License v1.0 commercial revenue limitation). Publisher B300/FP8 target/BF16 KV c1 reported 2.38x mean output throughput, not token-exact or B70 evidence. [SGLang #31041](https://github.com/sgl-project/sglang/pull/31041), [Apache-2.0 merged pin 04645440](https://github.com/sgl-project/sglang/tree/046454404a2af1176bc90788aa61a421595e13dd), documents interleaved RoPE, target hidden taps and hybrid ShortConv verifier state rollback. [Native research intake #716](https://github.com/steveseguin/b70-optimization-lab/issues/716) covers the newly active LFM2.5 Q8 one-B70 lane, capacity and exact FP16-KV target verification. No downloads or native tests here. Treat model licensing separately from engine code and review new checkpoint revisions before any conversion or redistribution.

## 2026-12-28 — matched NemoChonk DFlash2 and training references

- [tlwu's matched NemoChonk Nano DFlash2](https://huggingface.co/tlwu/NemoChonk-Nano-95B-A7B-DFlash2/tree/9ab9d4aa5aa89e631f4f2e8b640e96e03943abd6) Dec 22 release, 560M BF16/1.12 GB, five SWA2048 layers, 72 mixer-readout indexing rather than 40 physical trunk blocks. Mistral 5 Ecosystem Open-Weight License (MaaS/revenue conditions; temporary internal benchmark exception); pin metadata and artifact identity before any admitted test. H200 c4 author's pooled committed tokens per verification step: 3.094 sampled / 3.481 greedy versus native MTP3 2.430/2.585. Not measured B70 goodput, and added weight/scratch may displace resident experts in NC3. [#723](https://github.com/steveseguin/b70-optimization-lab/issues/723) proposes fixed-residency comparisons only after owner NC4 MTP qualification.
- [TorchSpec](https://github.com/lightseekorg/TorchSpec/tree/23f60b6012100594647f78a9188c216129d0d345) (MIT, [Dec 24 paper v1](https://arxiv.org/abs/2612.40677v1)): source for draft training releases and bounded hidden-state transfer between independent target inference and training pools, including offline replay for multiple epochs. Authors report Kimi-K3 DSpark training 2.18B input tokens/1.1K GPU-hours; CUDA training and H200-class evidence, not an Intel training or native inference performance claim. Use for future model/drafter intake and feasibility estimates; do not initiate training, download models or require extra hardware.
- [ASPIRE](https://github.com/Amir-zsh/ASPIRE/tree/4a11c924454f5008fac7d0cbc959344be8135f7d) (Apache-2.0, [paper](https://arxiv.org/abs/2609.17943)): per-request draft/verify scheduling with shared MLP passes, sparse draft attention and a full-attention refresh layer. Published H100 NVL dense 1.7B–8B decode results are not comparable to existing Arcane MoE/long-context modes. Monitor as a scheduling/acceptance-cost reference only; prior #136, #587 and #664 cover admission and request-local scheduling primitives. No duplicate experiment or unproven sparse target change.
- Existing [xe-serve Cascade-3 intake #647](https://github.com/steveseguin/b70-optimization-lab/issues/647#issuecomment-8152530041) now includes [#538](https://github.com/SergiioB/xe-serve/pull/538) and [#539](https://github.com/SergiioB/xe-serve/pull/539): same 24GB B60, BF16 KV, 128K decode 29.2 no-draft / 22.2 DFlash-only / 50.7 attention-only / 100.6 both. External row-shared attention changes old-main FP32 reduction, same-path spec/serial is not old-main exact; B70 compile only. Hold until native Cascade lane admitted and matched target has qualified the reduction/quality.

## 2026-12-29 — codec-native continuous visual perception (Studio adjunct)

- [LLaVA-OneVision-2.5](https://github.com/EvolvingLMMs-Lab/LLaVA-OneVision-2.5/tree/63bf53d74b16199c431b77bc527ed2c2e7653f19) (MIT code; [Dec 23 paper v1](https://arxiv.org/abs/2612.38897v1)) and [onevision-streaming](https://github.com/Kagura-0001/onevision-streaming/tree/09163ce900941a23f92d77f838a95e07afd1b03c) (Apache-2.0, vLLM/Transformers). Track codec motion/residual-driven fixed-budget visual token selection and fork/commit duplex perception, not video generation. [Official 4B checkpoint pinned 48f1ffb](https://huggingface.co/lmms-lab-encoder/LLaVA-OneVision-2.5-4B-Instruct/tree/48f1ffbb71b92c27bb5be92d91932fe69cc7cf11) (Apache-2.0 weights) totals 5.25B incl. vision, ~10.5 GB BF16 stored, Qwen3.5-text hybrid 32 layers/8 full attention, D256/4 KV heads, 32 KiB FP16 KV per token per slot. Publisher vs Qwen3.5-4B thinking-off: RefSpatial 62.1 vs 29.1, CrossPoint 80.5 vs 33.7, but OCRBench 79.8 vs 85.2. Paper's 25.2 s to 187 ms peak frame delay during long output at 1 fps is external duplex evidence, not native B70 throughput; stated up-to-30-fps input not a B70 performance result. [Intake #751](https://github.com/steveseguin/b70-optimization-lab/issues/751) records immutable shard digests and a staged, target-only 16-bit KV test, co-residency admission after isolated visual goodput/correctness. No downloads or runtime tests; review custom code/dependencies before any execution. Keep main coding model and existing Studio residency budget unchanged.

## 2026-12-30 — matched MiniCPM-o draft and bounded long-context retrieval

- [OpenBMB MiniCPM-o 5.5 VL-only DSpark](https://huggingface.co/openbmb/MiniCPM-o-5_5-VL-only-DSpark/tree/efff87e91521f08351929323db606f89cfd15f85) (Apache-2.0, 389M BF16, ~778 MB; 5 full-attention layers, block 15, Markov rank 256, taps 3/11/19/27/35). Published acceptance 4.82/4.81 MMMU and 8.18/5.12 HumanEval thinking off/on; no measured native B70 speed. At 131K FP16 its own draft KV is 1.25 GiB per slot before workspace. [#776](https://github.com/steveseguin/b70-optimization-lab/issues/776) pins the weight hash, target/tap checks, fixed-residency exact verifier comparison after Wave-75M2's target-only hill-climb. This release supports text and vision only; do not route duplex speech or streaming input to it.
- [LEND](https://github.com/TUDa-HWAI/LEND/tree/47655c1d1d79da6afc04d98bf4d73a1b7a002238) ([paper v1, Dec 28](https://arxiv.org/abs/2612.45079v1)): watch for code, licenses, matched drafter weights and reproduction artifacts. The pinned repository is currently a paper/README placeholder, despite the abstract's availability claim. On Qwen3.5-4B in single-H100 SGLang, authors report LendSpark AL 4.91 vs DSpark 1.87 over 32K–1M and a 2.5 MiB fixed draft KV vs 20 GiB at 1M; measured decode ratio 3.1–3.4× target-only, with 128 near tokens + 1,024 selected target-KV positions. This is trained near/far fusion with a frozen target attention group, not a drop-in window change. Qwen3.5-9B and MiniCPM5-15B-A2.5B are also evaluated; Qwen4-35B DSpine/DMTP are listed upcoming only. Do not assume MiniCPM-o 5.5 compatibility, FP16 exactness, native Xe2 speed, or run training. Wait for attached licensed artifacts before a separate experiment; related existing #577/#594/#649 and #134 cover shared-cache and speculative comparisons.
- [DSparse paper v1](https://arxiv.org/abs/2612.45354v1) (Dec 28; no releasable code or checkpoints located). Four pretrained-model attention heads selected offline recover at most four eight-token KV spans before draft; RoPE re-aligns them to the draft slots, alongside 2K local hidden-state conditioning. H100 authors' c1 greedy mean decode speedups vs target-only DFlash2→DSparse: Qwen3.5-9B 2.73→3.08, Kimi-Linear-48B-A3B 1.17→1.40, DeepSeek-V4.1-Flash 1.88→2.10; with prefill included 1.82→1.90, 1.11→1.23, 1.31→1.37. Qwen c1 score/gather profile at 128K ~289/19 µs; score grows with context. Source-only watch, not a demonstrated B70 optimization. Native #132 suffix retrieval is a lower-cost comparator; target probabilities/KV precision and seeded verifier must remain unchanged. Revisit only when matching licensed weights/code appear and selection/gather cost can be isolated from accepted-token yield. No training, downloads, runtime changes or new experiments requested here.

## 2026-12-30 — typed-decision workloads and cross-engine serving measurements

- [LiquidAI LFM3 technical report v1, §11](https://arxiv.org/html/2612.00514v1#S11), [d1-2B pin 8d1a2371](https://huggingface.co/LiquidAI/d1-2B/tree/8d1a2371d74692795ed438fef5c425f2978c80f0), [d1-Omni-2B pin a0b7ef8e](https://huggingface.co/LiquidAI/d1-Omni-2B/tree/a0b7ef8eb06a45718a171cf08ac774a5d34432b8), [GGUF d1-2B](https://huggingface.co/LiquidAI/d1-2B-GGUF/tree/929bede), and [llama.cpp #31275](https://github.com/ggml-org/llama.cpp/pull/31275) (MIT merge d05706b4f32a545814856e98ca518292585443b9). Use as reference for single-pass typed decision/triage workloads, not chat-model decoding or arbitrary reuse of a causal mask. LFM Open License v1.0 weights have commercial revenue limits; keep separate from code. [#791](https://github.com/steveseguin/b70-optimization-lab/issues/791) tracks text-only reference parity, calibrated correctness and completed decisions per second before optional multimodal work. No native speed claim, artifact downloads or code imports.
- [BetterBench](https://github.com/GGZ14/BetterBench/tree/fee1c8078f8c6ce1a90ad02a68e666a219a40a2f) ([license file](https://github.com/GGZ14/BetterBench/blob/fee1c8078f8c6ce1a90ad02a68e666a219a40a2f/LICENSE) states Apache-2.0; review separately before copying code), external HTTP benchmark harness for eight distinct workload classes, paired A/B, prefix and multi-turn concurrency, TTFT and actual streaming-update p99 for batched speculative output instead of inventing per-token times. Useful **methodology/comparison** source for #133, not evidence of solved-task quality nor a replacement for native hash/CPU/GPU receipts. Pin corpus, model, quant, FP16 KV, stop lengths, sampler/thinking, concurrency/arrival schedule, prefix state and power; treat cross-file comparisons as unpaired. External tool only; no install or requests. Do not re-add AGPL engine sources that Wave-65 explicitly excluded in #581.

## 2026-12-31 UTC: matched drafters and long-context checks

- #808: LiquidAI's [DSpark](https://huggingface.co/LiquidAI/LFM3-1.7B-DSpark/blob/c1e21ea78e304d36c2f110563feba34c10cdb53b/config.json) and [DFlash2](https://huggingface.co/LiquidAI/LFM3-1.7B-DFlash2/blob/2e5428869729d8afd7824b06d88c531d06593a92/config.json) for [LFM3-1.7B](https://huggingface.co/blog/liquidai/lfm3-dflash2), LFM 1.0. Same five capture IDs; distinct heads, masks and block lengths. Start with the shorter DSpark block vs target-only and prompt lookup; charge full draft KV and preparation. Apple's Q4_0 QAD and Snapdragon results do not predict NVFP4 on B70.
- #809: Tencent [DeepSeek-V4.1-Flash-1214 DSpine2-b8](https://huggingface.co/tencent/DeepSeek-V4.1-Flash-1214-DSpine2-b8/blob/d5ccbc3d21a242c2a2f09daaf7a39c59e5f3fae9/README.md) and [plugin reference](https://github.com/Tencent/DSpine/tree/da98bf5396d4305a3b2c456ae23630db2edabd47). Apache-2.0 draft, two shards totalling 7.763 GiB. Screen nine-row verify cost, rank-local layer-20 sparse KV and 32/36 index union against actual DSpark yield before any port. Not #577's Qwen4 weights; leave #576 DFly2 deferred.
- [#723 comparison](https://github.com/steveseguin/b70-optimization-lab/issues/723#issuecomment-8241214247): [Red Hat Nano Preview DFlash2](https://huggingface.co/RedHatAI/NemoChonk-Nano-95B-A7B-Preview-speculator.dflash2/blob/1c392949825fbed5ca5d949e6b348f065fa1eeb2/config.json), Mistral 5 Ecosystem terms. Three layers, 2,048 SWA, 12 MiB logical FP16 ring. Demand reference tensors for capture IDs 33/34/35/37/38 before mapping them to native blocks. Compare at fixed expert residency with tuned NC10.
- [#592 stage 2](https://github.com/steveseguin/b70-optimization-lab/issues/592#issuecomment-8241221173): [xe-serve #639](https://github.com/SergiioB/xe-serve/pull/639) ([87c95719](https://github.com/SergiioB/xe-serve/tree/87c95719539782667ba52c5b7f9cc1b8e9d63987), Apache-2.0). One-B70 Muse INT4 BF16-KV results motivate isolating parameter placement from direct tile consumption for 33–96 row tails. Do not change the Q4_F wire block. Sampled three-slot vs solo mismatch also on their control.
- [TensorFold #7599](https://github.com/ashhart/TensorFold/pull/7599) ([receipt](https://github.com/ashhart/TensorFold/blob/470c5157031e6176964418acdcd87fc54121e8b6/docs/receipts/xpu-qwen27-drafter-attention/README.md), Apache-2.0): a zero-length skip dropped earlier draft-window rows without breaking target IDs. Test retained window start and acceptance across chunk boundaries, not output alone. One B70, Qwen3.8-27B GPTQ INT4 G128, DFlash2, BF16 KV, TP1 c1 greedy D256, cache off, graph mode unspecified: guard plus grouped attention and single-stream specialization gave 44.54→49.02 decode tok/s at P58,543 but 97.19→94.77 at P1,348; the guard alone often cost speed. Not evidence of the same bug here.
- [xe-serve #653](https://github.com/SergiioB/xe-serve/pull/653) ([decc8b46](https://github.com/SergiioB/xe-serve/tree/decc8b4601d2a26839b3a637333e51e4006df882), Apache-2.0): only if Qwen4 cold KV must reside on host despite resident experts. Stage once per prefill layer and test a separate sparse four-token CLOCK cache. One B60, EXL3 4.17, INT8 KV, hot window 20,480, MTP3, c1 P135,228/D128 sampled, prefix cache off, graph mode unspecified: prefill 1,182→3,996 tok/s vs host reads, not vs resident KV. Decode regressed at 262K and sampled spec/serial failed 8/8. Hold without measured native cold reads.
- [Bifocal-Anchor, v1 Table 5](https://arxiv.org/pdf/2612.47059v1#page=9): for GQA, independent near and far KV can starve the far path. Their learned alignment keeps 16 sinks + 512 local rows and reads distant target KV. Qwen3-8B P130,560/D≤128, logical draft storage 10.31 MiB vs 2.50 GiB for HiDraft. Track with LEND, not a mask-only retrofit; no matching public checkpoint verified.
- [PanoSpec v1](https://arxiv.org/abs/2612.42594v1) and [TensorFold #12758](https://github.com/ashhart/TensorFold/pull/12758) ([08404011](https://github.com/ashhart/TensorFold/tree/084040110ae8587464d8e6c4c524e2035c195a5d), Apache-2.0) condition exact target KV recovery on a resident low-bit prior. HIP/CUDA standalone BF16 round trips, not native FP16 or full-model evidence. For #670 only if host traffic is binding and a suitable prior already exists. Count resident bytes and escapes; do not assume BF16 interval widths work for FP16.
- [LLaDA3.0-Air-Preview](https://huggingface.co/inclusionAI/LLaDA3.0-Air-Preview/tree/153b6250295304060e8cd0087d092165ed7e0101), MIT, independent block-diffusion self-draft plus AR verifier reference for #688. Hold: 124B-A5.5B BiKDA/gated MLA, BF16 weights alone exceed six 32 GiB cards; no verified compatible low-bit route. Not a drop-in Clover draft.

## 2026-12-31 morning (Toronto): reuse live state and measure verifier traffic

- [#819: Inkling same-slot reuse](https://github.com/steveseguin/b70-optimization-lab/issues/819). [B-Line #203](https://github.com/nxtlvlyt/b-line/pull/203) ([24e81158](https://github.com/nxtlvlyt/b-line/tree/24e8115836fb33eb7f5c63b05cdd75518f63906a), Apache-2.0) keeps snapshot KV live until the slot is invalidated or spilled. Its 2× B70 NemoChonk experiment used INT4 KV, not native Inkling. The lab's nine FP16 snapshot rows leave about 239–240 MiB each after subtracting 32 KiB per prompt position, **if** eight full-attention visits can reuse resident KV. Prove lifetime through V-pitch changes and rollback before relying on that accounting.
- [#820: MiniCPM visual prefill](https://github.com/steveseguin/b70-optimization-lab/issues/820). [xe-serve #664](https://github.com/SergiioB/xe-serve/pull/664) ([1d4f7888](https://github.com/SergiioB/xe-serve/commit/1d4f7888aa9d5f625604d13da7e3b9aa1218a095), Apache-2.0) uses ordered vector reduction and 64-row expert worklists. Start with actual M=597 routed counts and existing raw Q4_K/Q6_K precision. Their GPTQ/W4A8 timing at M=2048 is not an isolated tile win.
- [#821: per-layer working set](https://github.com/steveseguin/b70-optimization-lab/issues/821). [Li et al., Dec 30, Table S30](https://arxiv.org/html/2612.47734v1) (CC BY 4.0) count distinct experts across all verification rows, including rejections. Replay held-out traces against current NemoChonk SLRU before changing placement. Ratios to different ordinary decoders do not establish absolute throughput. No routing changes or extra prefetch.
- [#776: GGUF follow-up](https://github.com/steveseguin/b70-optimization-lab/issues/776#issuecomment-8255943142). OpenBMB's [VL-only DSpark GGUF](https://huggingface.co/openbmb/MiniCPM-o-5_5-VL-only-DSpark-gguf/tree/a4dd53f667a98ae8c9ec6fde769479e00bc3dbd8) (Apache-2.0, Dec 30) includes F16, Q8_0 and Q4_K_M. Test mapping, not just container magic. No MTP substitution, audio, duplex or per-quant acceptance inference.
- [#580: global HD128, G=4](https://github.com/steveseguin/b70-optimization-lab/issues/580#issuecomment-8255948241). [xe-serve #667](https://github.com/SergiioB/xe-serve/pull/667) ([57165065](https://github.com/SergiioB/xe-serve/commit/571650654850b959f9b07e7f6575572fde37624a)) reports a one-B70 BF16 LFM3 long-context win; isolate staging from changed softmax order. [#668](https://github.com/SergiioB/xe-serve/commit/349c0491bcca3652d12f2b5afab10a877bcfef48) instead changes ring arithmetic, CPU/compile evidence only.
- [GGUFlash](https://github.com/chi2liu/gguflash/tree/8e26d5e35a9cf48fb113f8ac2e9fc8fbfb517a9e) (Apache-2.0, [Dec 30 paper §3.3](https://arxiv.org/html/2612.48743v1)): verifier scratch records recurrent deltas and convolution inputs, then folds the anchor and accepted rows into untouched state. Compare against existing #134 checkpoint/replay before considering a port. Validate seeded continuation across rejection lengths, not just greedy. CUDA/H100 results are not Xe2 timings.
- [Intel llm-scaler #816](https://github.com/intel/llm-scaler/pull/816) ([3991d569](https://github.com/intel/llm-scaler/tree/3991d5698e556598178721063e6cc3a384812bbc), Apache-2.0) is a B70 test reference for 16-slot deferred delta, absolute sequence lengths and BF16 ring GQA graph replay. No throughput comparison.
- **Hold:** [B-Line #205](https://github.com/nxtlvlyt/b-line/tree/ff0dea01266a65b0f3af2d7fd9c0ef423f32895b) couples contiguous pool relocation to graph identity. Its 2× B70 Nano comparison also changes slots, INT4 KV capacity and uses [#204 vision staging](https://github.com/nxtlvlyt/b-line/tree/35b7cca4e6dd4732940ce59d379e2e283a877b4e) plus #203. Neither FP16 nor native MTP pool behavior is proven. Keep graph bytes in budget, do not lower reserve.
- **Hold:** [Flash-Next sliding-window DSpark](https://huggingface.co/sharar-project/Qwen3.8-Flash-Next-DSpark/tree/dcfce3f09dc4e2eac143b0b3c122c2331e26bf25) has a different target from Qwen3.8-27B or Qwen4. Headline speed is for an earlier training checkpoint, not the uploaded step 1800; agent acceptance trails native MTP at long context, license marked other. No intake.

## 2026-12-31 evening (Toronto): Nano readouts, long prompts and Qwen4 capacity

- [NemoChonk #723: reference capture map](https://github.com/steveseguin/b70-optimization-lab/issues/723#issuecomment-8270575588). [spark.cu v12.1.1](https://github.com/andginja/spark.cu/blob/7163a1df20f5d0f5c342abe496795136007314bc/tools/train_dflash_v13.py#L2174-L2246) (MIT) and the [original pattern](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/001e8a39c5a0559a4da5683056bcc5547f0a2a18/params.json) locate tlwu/v13 readouts 5/21/39/57 at candidate mixer inputs 3/12/22/32; 72 is final normalization. Require actual tensor parity. [Soup50](https://huggingface.co/andginja/NemoChonk-Nano-95B-A7B-DFlash2-v13/blob/8375e95cf68cea0799bb400d3aa26ba2b9715842/config.json) has the same tap contract, not a demonstrated win over native MTP. Check separate model rights.
- [Nano prefill #839](https://github.com/steveseguin/b70-optimization-lab/issues/839): [B-Line #208](https://github.com/nxtlvlyt/b-line/blob/5b41f59f33343666aa0d7e765380042fddf646c4/src/kernels/attention/nemo_dsa_i4_s8.cpp#L548-L563) (Apache-2.0). Screen exact parallel threshold selection above 8K on identical ordered DSA indices. Two B70s, 131K prefill, two 256K slots, INT4 KV, batch 2,048: ~7% reported **combined** with expert-load changes, graph mode unspecified, greedy text only. Profile the selector in isolation on F16 before porting.
- [LastKV-Qwen4-Preview #840](https://github.com/steveseguin/b70-optimization-lab/issues/840): [learned checkpoint](https://huggingface.co/ZefanCai/LastKV-Qwen4-Preview/blob/d48c500c8eb7e7bc4a8b2279c2d87c054223d569/config.json) and [B-Line #207](https://github.com/nxtlvlyt/b-line/blob/e16b553e1822bd6d61018e3b33ff5b68d269a4e1/docs/lastkv-qwen4.md) (Apache-2.0). Consider only if concurrent physical KV capacity limits goodput. The one-B70 int8-v4 preview loses prefix reuse and drafting and slows 128K prefill; not lossless Qwen4.
- [Dory block-6 draft #648](https://github.com/steveseguin/b70-optimization-lab/issues/648#issuecomment-8270599712): [standalone metadata](https://huggingface.co/mlboydaisuke/Nemotron-Labs-Dory2.0-4B-DFlash2/blob/99d8af772c0cb65a9ef6140af1684ddf47bbaa0c/config.json), OpenMDW-1.1. Verify the 76-layer loop count and identical target first. The phone test changed 702/1,319 greedy responses. Do not import its speedup.
- [Nano Inference B70 / BIB-489](https://github.com/nano-inference/nano-inference-q4-b70-avx2-vnni/blob/71e184ab6a2487445ec58d9812468b1ffe6ef55e/docs/bibliography/BIB-489.md) and [measurement playbook](https://github.com/nano-inference/nano-inference-q4-b70-avx2-vnni/blob/71e184ab6a2487445ec58d9812468b1ffe6ef55e/docs/PLAYBOOK.md#L450-L465) (MIT). For #134 and #587, separate **post-draft** probability cuts from **pre-draft** row budgets. One B70 UD-Q4_K_XL, 8 prompts per category with/without thinking, 512 tokens, faster of two runs: cutoff 0.25 improved prose 11.9% but lost 2.2% on math. Graph rebuilds ate the replay gain. Use local measured marginal ms/row and calibration, not their threshold or headline rates.
- [AdaLEX BattleMage, roadmap §17](https://github.com/AdaLEX-dev/BattleMage/blob/fb8af1cf9523fd486e1a2a747be3cc10641ab1ad/docs/qwen4-roadmap.md) (MIT). B580 Windows experiments: staged sparse index selection, 32-column unpack and checkpoint-stride replay. Their wider eager copy verifier lost to the graphed small path on file edits. Different EXL3 checkpoint and card; retain the negative control. [Local AI cookbook](https://github.com/treebird331/local-ai-cookbook/blob/39948db3df71a86489208819a2be52944aa00b39/arc-pro-b70/README.md) (text CC BY 4.0, code MIT) gives independent one-B70 TensorFold/vLLM recipes; compare actual depth, not configured capacity.
- [llama.cpp #36155](https://github.com/ggml-org/llama.cpp/pull/36155) ([aea2001b](https://github.com/ggml-org/llama.cpp/tree/aea2001b0a354a154be0728b1c69d722a34dac73), MIT): hoist group-invariant 64-bit Q/K row-base division. B60 HD128, 16 heads, 512–4096 tokens, two kernel runs per build; not end-to-end. Check emitted instructions first. [TensorFold #6771](https://github.com/ashhart/TensorFold/pull/6771) is now [merged](https://github.com/ashhart/TensorFold/commit/e2f77de1aec510ccdc260fa8f1e8acdf449726f9); its BF16 recorded-list evidence predates the merge, not a new independent speedup.

## 2027-01-01 (Toronto): useful work per minute, replica cost and draft memory

- [Muse Coder393 #856](https://github.com/steveseguin/b70-optimization-lab/issues/856): [nerkyor's card](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/README.md) and [draft contract](https://huggingface.co/nerkyor/Muse-Glimmer-1.5-30B-Coder393-EfficientThink/blob/3e1508a670e83a619ee9b7d932455bfc4b752ede/BF16/DFlash-2/config.json) (Apache-2.0). The author reports 37.5% fewer reasoning tokens over 798 items on BF16, but Q4_LynnStyle scored 91/100 code vs stock BF16 93/100. [B-Line #209](https://github.com/nxtlvlyt/b-line/blob/f3efe7f28b09dcbc9a9a5c6549dd95831d759bab/docs/b70-cookbook.md#L750-L785) used different repacks, DBlaze-P8 and INT4/SWA8 KV on one B70. Both passed JSON 3/3 but tools 5/6. Measure verified fixes/min, not just decode or tokens saved.
- [Resident Nano EP4 #857](https://github.com/steveseguin/b70-optimization-lab/issues/857): [DeepSeek EPLB](https://github.com/deepseek-ai/EPLB/blob/d52c72d5b2f2fb4c41afbf8eb21366820239913d/README.md) and [LPLB](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/README.md) (MIT). Measure exposed waits before testing a few byte-identical expert copies and single-owner dispatch per group. Distinct from #821 host caching and #135 K5 no-copy placement. Do not port the CUDA solver. [The lab's EP2/EP4 sweep](https://github.com/steveseguin/b70-optimization-lab/blob/bf322730ee98b47a608ae8a6a6adb168e0167da5/results/nemochonk-2x-4x-vram-ep-steve-b70s.md) does not establish imbalance.
- [MiniCPM-o 5.5 #776](https://github.com/steveseguin/b70-optimization-lab/issues/776#issuecomment-8282614037): [zouyee DSpine](https://huggingface.co/zouyee/MiniCPM-o-5_5-DSpine/blob/2bd8b9543d9df69489260e1b89cf9184a882775a/config.json) (Apache-2.0 per card), five 2,048-window layers and an extra causal refinement pass. Ideal F16 draft KV 10 MiB vs 1,280 MiB for full-depth DSpark at 131,072 tokens, excluding features and workspace. No measured acceptance or B70 result.
- [Inkling v8](https://huggingface.co/ckorhonen/inkling-2-mini-dflash2-v8/blob/e583579c6dacbb9e5be88c1d19e55ca59befe859/config.json) (Apache-2.0) has **two global layers** among five. If both retain full F16 KV, their cost alone is 1 GiB per 131,072 tokens per sequence (8 KV heads × 128 × K/V × 2 B × 2 layers). Check actual global-state retention first. [inkling-gb10](https://github.com/ckorhonen/inkling-gb10/blob/b972688b052460bd617facd783dd9755a75fb136/README.md#L60-L69) reports v5 FP8 + SAM on Spark, not a matched v8 result. Arcane already has a shortlist (#271).
- [Frank FRK1](https://github.com/riceharvest/frank/blob/48e9c07d4c9f7f0ad67726cb50ca80a3cc7d2114/docs/benchmarks.md#L69-L87), [Qwen4 nl card](https://huggingface.co/darioooooo0o/Qwen4-35B-A3B-Frank/blob/60a082d8323aaca64a155f19e8c28388ad47f3b7/README.md) and [xe-serve #681](https://github.com/SergiioB/xe-serve/pull/681) ([79a18485](https://github.com/SergiioB/xe-serve/tree/79a18485fee1df21c510c0dfd7e248b2482ddeff)). **Host capacity only**: B70 GateRQ PLE 9.83 vs XeBit4.9 19.37 GiB, but GPU weights 19.33 vs 18.29 GiB and BF16-KV tg256 123.89 vs 129.42 tok/s. Separate 53-task result used INT8 KV. Different weight and head formats; no isolated PLE speed or quality claim. Verify terms before code reuse.
- [XeLlama.cpp #13](https://github.com/kt2d/XeLlama.cpp/pull/13) ([7b1d5496](https://github.com/kt2d/XeLlama.cpp/tree/7b1d549651d566096a7215d980448c340fde6469), MIT): shape-dependent split-K for Muse Q4_K, six columns, B60. Operator totals 29.82 to 28.66–28.73 ms/round; not task time or parity. Check actual Arcane split factors and reduction order before any retest.
- [vLLM XPU #806](https://github.com/vllm-project/vllm-xpu-kernels/pull/806) ([1bfbd091](https://github.com/vllm-project/vllm-xpu-kernels/tree/1bfbd09156caaa5fdd61777406c93d7ad9871354), Apache-2.0): G31 W4A16 MXFP4 reuses expanded weights across 2–3 DPAS tiles without repacking. On B70 464/1,044 operator cases admitted; report queued and flushed separately. **Do not apply to Nano #842**: the external path starts at M=9 or 17 and N,K ≥2,048,4,096 respectively. Local groups stop at eight and one dimension is 768.

## 2027-01-01 evening (Toronto): mixed serving, active LoRA and matched B70 controls

- [Xenithium #161](https://github.com/Niluthon/Xenithium/pull/161), [layer-part control](https://github.com/Niluthon/Xenithium/blob/ed4a133be93a2e6ab3e079400d26d3721086992f/docs/server-env.md#L276) (Apache-2.0). Two B70s, Qwen3.8 Flash-Next W4A16+DFlash2, 32K scenario beside two streams, no prefix cache: author reports longest stream gap 289–312 → 119–163 ms with whole-width prefill yielding between layer groups. Host-expert fixed costs; no matched single-card or resident result. [#876](https://github.com/steveseguin/b70-optimization-lab/issues/876) screens 256-row Gemma WC without changing short-tail batching. Earlier B390 Muse hold still stands.
- [vLLM LoRA shrink](https://github.com/vllm-project/vllm/blob/6206511c1df7cb8eb1543fc341401481ae7ad71e/vllm/lora/ops/triton_ops/lora_shrink_op.py#L302-L337) and [expand](https://github.com/vllm-project/vllm/blob/6206511c1df7cb8eb1543fc341401481ae7ad71e/vllm/lora/ops/triton_ops/lora_expand_op.py#L209-L250) (Apache-2.0). Independent projection slices for [Ajax-9B #877](https://github.com/steveseguin/b70-optimization-lab/issues/877); not a kernel port. Compare active rank-32 gate/up vs the same active adapter. The 84.08 vs 61.17 tok/s base/active observation isn't recoverable-time evidence.
- **New Xe2 tracker pair:** [team-ai-agent/sgl-kernel-xpu #2](https://github.com/team-ai-agent/sgl-kernel-xpu/pull/2) ([MIT MQA guard](https://github.com/team-ai-agent/sgl-kernel-xpu/blob/89a56b4fe0ca3db1949278a9ff85891821be2429/src/sycl/QSAMqaXe20.cpp#L319-L334)) + [team-ai-agent/sglang #123](https://github.com/team-ai-agent/sglang/pull/123) ([Apache-2.0 ragged/graph controls](https://github.com/team-ai-agent/sglang/blob/39d52a2f2c37778088a9613f9f6457722e08c971/test/registered/xpu/test_xpu_qsa_decode_fused.py#L137-L150)). On Qwen4-35B-A3B MXFP4, 2× B70, 1M configured, 64K/512 c8, authors report steady 279 → 452 tok/s. Check whether a fixed graph actually scores dead indexer columns: at fixed live length sweep the limit and verify selected IDs, sentinels and active work. Only fully inactive subgroups can skip gather/DPAS; preserve partial tiles and synchronization. Not an isolated gain, native bug or endorsement of reduced KV precision.
- **Supersedes the Intel DMTP5 evidence gap above:** MIT [Strata #13123](https://github.com/Niko1221/Strata/pull/13123) ([8483720e](https://github.com/Niko1221/Strata/tree/8483720efc44dd3613c26c6c94d4d6d85c237c86)), [Ultra and DMTP5](https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/tree/d3b310494081437ae27c6617e733d733ce43a098) (Mistral 5 Ecosystem terms). One B70, BF16 KV, adaptive cache, T=1, 32K: 1,522 → 2,722 prefill tok/s across eight changes, not a draft comparison. [#13114](https://github.com/Niko1221/Strata/issues/13114) records a timing-sensitive greedy mismatch after rejected-row promotion. [#821 replay](https://github.com/steveseguin/b70-optimization-lab/issues/821#issuecomment-8296334543) separates forced demand from future protection; no claim that Arcane mixes CPU/GPU math.
- [LastKV boundary data](https://github.com/Zefan-Cai/LastKV/blob/ea44dc35181b90c49c932cda01445069606149a3/tests/golden_parity/qwen4_preview_vllm_boundary_traces.json) (MIT) and [xe-serve CPU test](https://github.com/SergiioB/xe-serve/blob/e681d1dee9a68388617b7e496ba123b2d228c950/tests/test_qwen4_lastkv_cpu.cpp#L76-L128) (Apache-2.0): the BF16 sharing-on and sharing-off fixture agrees on 12/12 boundary argmax IDs despite 0/12 identical ordered top tens. [#840](https://github.com/steveseguin/b70-optimization-lab/issues/840#issuecomment-8296294002) requires actual per-key source checks, not argmax alone.
- **Draft filters:** [emee-ai Nano DFlash2](https://huggingface.co/emee-ai/NemoChonk-Nano-95B-A7B-DFlash2/tree/7052cd3cf8e62772c38b95ea0b72284abfe4ec75) publishes the same 1,119,685,744-byte model pointer (SHA-256 `928390b772c95b052c76b27d497ac7e5ba568f4556c11dc439517a38f58bcf53`) as [tlwu #723](https://github.com/steveseguin/b70-optimization-lab/issues/723); don't count twice. [Red Hat DFlash2](https://huggingface.co/RedHatAI/Inkling-2-Small-DFlash2/tree/c1fe42103481adca37188c7ffa70fc45cfefffb5) requires [Inkling 2 **Small**](https://huggingface.co/thinkingmachines/Inkling-2-Small/blob/885d78bfca61a7e9a498e33cfa7ad35850533b8c/README.md) (Apache-2.0, 594B, published NVFP4 requirement ≥500 GB), not Mini. [Inkling Mini packed verification](https://github.com/jaedync/crucible-strix-halo/pull/756) ([12ed2806](https://github.com/jaedync/crucible-strix-halo/tree/12ed28062a076f2762c8872138b282ed43df7518), Apache-2.0) on Radeon 8060S: short C2/4/8 greedy pooled wall +8.5%, but just 15/19 greedy matches across policies; exact mode disables packing. Keep #587's parity gate.

## 2027-01-02 morning (Toronto): single-token decode, ragged rows and draft economics

- [MayaEngine #2538](https://github.com/mw00/MayaEngine/pull/2538) ([c5ae78f0](https://github.com/mw00/MayaEngine/tree/c5ae78f0899fff8a1a5e52666b271b7a6ab8a7c3), Apache-2.0 engine, formerly Project Maya above): one B70, raw Q6_K, one SG16 shares activations across four **output** rows, M=1. Qwen4 UD-Q4_K_XL off/on 40.86 → 49.53 tok/s, F16 KV, draft off, matched FP32 logit dumps. [#879 head-time thresholds](https://github.com/steveseguin/b70-optimization-lab/issues/879#issuecomment-8308523486): distinguish four rows per subgroup from four subgroups per workgroup. Not #914 input-row batching.
- [oneDNN B70 report](https://github.com/uxlfoundation/oneDNN/issues/6974) and [PR #6979](https://github.com/uxlfoundation/oneDNN/pull/6979) ([56eea9ae](https://github.com/uxlfoundation/oneDNN/tree/56eea9ae57173c3cc3e73e95078340c34b81ce1e), Apache-2.0): cold-weight benchdnn BF16 × grouped u4, K×N=6144×2048, M=24 went 43.1 → 14.3 µs with K splitting. Screen actual **dispatched** rows 16/17/24/25 and 32/33/48/49, not just power-of-two slot counts. [Wave 27A](https://github.com/steveseguin/b70-optimization-lab/blob/036d233f97e3a7bb2084711596dc13da35c9bf06/results/code-swarm-wave27a.md) already ships non-Lossless wide DPAS; #587 reports ≤32-row chunks, so 48 packed rows need not mean an M=48 launch. No assumed Arcane cliff, padding change or reordered reduction.
- [Blackwood416/Aurex #18](https://github.com/Blackwood416/Aurex/pull/18) ([c3a894a8](https://github.com/Blackwood416/Aurex/tree/c3a894a8a5fbd67be77df179b26596c354bf5db0), MIT): Muse 1.5 INT4Sym on **two A770s**, verify(16) 57.26 → 54.09 ms from a bundle; separately reports 0.304 ms less per step folding residual and norm into the split-K reduction. Track the epilogue as a distinct timing control, not DG2 dpasw as a B70 kernel. Keep the lab's existing Muse narrow projection decisions.
- [NightShift Ko-DFlash2](https://huggingface.co/NightShift-Labs/Qwen4-35B-A3B-Ko-DFlash2/tree/7587a75dce79c695dfced25b1cd35806bb974615) (#931): same parsed config as RadixArk, different weight hash. Multilingual code gained on Blackwell; English prose and 245K repo edits did not. Compare with native FT before considering any change. [TensorFold #13272](https://github.com/ashhart/TensorFold/pull/13272) ([817cf28e](https://github.com/ashhart/TensorFold/commit/817cf28e7d8e69022c269d311650448367eb179a), Apache-2.0): Radeon 8060S Nano tree and row reuse moved together. #932 prices a single sibling instead of the third guess without widening verification.
- [LastKV #840 update](https://github.com/steveseguin/b70-optimization-lab/issues/840#issuecomment-8308491598): [B-Line's merged measurements](https://github.com/nxtlvlyt/b-line/blob/9027253899c42ec8d3a633e4785f431b2e489e71/docs/lastkv-qwen4.md#L171-L177) supersede the no-prefix-cache result; 202 vs 173 ms follow-up, but 82 vs 129 snapshots at 8 GiB. [Qwegn DSpine2 QWP](https://huggingface.co/qwegnai/DeepSeek-V4.1-Flash-1214-DSpine2-QWP-Mixed/tree/badca0eb064d46651f487fda807f15755eb414b3) on M5 Max: higher yield but lower mean rate than DSpark; [#809 cost control](https://github.com/steveseguin/b70-optimization-lab/issues/809#issuecomment-8308496131), no loader proposal.

## Source Hygiene Rules

- Prefer GitHub repos, PRs/issues, official docs, and local benchmark artifacts.
- Record exact file paths, URLs, commit IDs, and model revisions when known.
- For any performance claim, record batch/concurrency, prompt/output shape,
  quantization, hardware, graph mode, and whether correctness gates passed.
- Treat CUDA/HIP/Triton code as a pattern source, not a drop-in XPU solution.
