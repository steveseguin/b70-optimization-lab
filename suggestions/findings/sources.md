# Source Registry

Created: 2026-06-20

Use this as the source list for future digging. Keep sources here even when a
lead is later rejected, but mark the status and reason.

## B70, Arc and XPU repository directory

Last checked 2026-12-21. Start with the table for the problem you are working on. Each entry links to the people who publish the code, patches, recipes or measurements. Hardware and precision vary across projects. For results reproduced by this lab, see the evidence level in the [community contribution index](../../community/README.md). The [November project survey](../../notes/2026-11-25-ideas-from-recent-b70-repos.md), [December 6 project survey](../../notes/2026-12-06-repo-survey-and-wave8h-ideas.md), [December 14 competitor radar](../../notes/2026-12-14-competitor-and-community-radar.md), and [December 20 third-party delta radar](../../notes/2026-12-20-third-party-repo-optimization-radar.md) record individual ideas and which ones the lab subsequently tried.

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
| Strata family and alternate serving stacks. Check the backend for each kernel or measurement. The upstream engine includes multiple backends, XeStrata has separate ports, and the Windows port documents B70 operation. | [Niko1221/Strata](https://github.com/Niko1221/Strata) · [MistVVK/XeStrata](https://github.com/MistVVK/XeStrata) · [rakutuki/XeStrata-win-Arc](https://github.com/rakutuki/XeStrata-win-Arc) · [urakozz/intel-arc-inference-server](https://github.com/urakozz/intel-arc-inference-server) · [labscommunity/cascadia](https://github.com/labscommunity/cascadia) |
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
| Actual B70 SYCL USB4/eGPU measurement and model-specific GLM-4.7 Flash/Inkling 2 Mini patches (MIT, llama.cpp b12809); multi-model independent-card routing and hardware failure observations. Compare exact GGUF, flags and topology, not headline numbers. Do not copy power-management changes. | [LyriC-spec/intel-arc-pro-b70-llm](https://github.com/LyriC-spec/intel-arc-pro-b70-llm) · [upstream vs patched](https://github.com/LyriC-spec/intel-arc-pro-b70-llm/blob/main/docs/upstream-vs-patched.md) |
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

- **urakozz/intel-arc-inference-server** (updated 2026-12-06, read-only survey):
  - URL: https://github.com/urakozz/intel-arc-inference-server
  - Status: mined (read-only); key reference for **pure Level Zero + offline `ocloc` OpenCL C** (zero SYCL / zero `icpx`).
  - Hardware / claims: 1×–2× Arc Pro B70 running Qwen4-35B-A3B + DFlash-2 (`289 t/s` 1× code, `303 t/s` 2× TP code, `876 t/s` 2× replica 8-req code; **`7,889–8,050 t/s` 1× prefill** and **`9,898 t/s` 2× TP prefill** at 32k; `524,288` context with int8 KV; host spends `97 µs/step` inside recorded L0 command lists; optional Hadamard-rotated W8A8 int8 XMX prefill `--prefill-backend l0-int8` giving `1.40–1.47×` prefill speedup).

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
  - **nxtlvlyt/b-line** (`#31` `bd82075a` 32-tile-pair Qwen4 MoE +10–11%, `#33` `c39904f1` `<=32 MiB` WSL2 pinned host cap), **Niluthon/Xenithium** (`17eaeff1` client-disconnect media abort), **avra-m3/c0ven** (`#323/#324` huge-page streamed `mmproj`), **urakozz/intel-arc-inference-server** (`1a602d28`, `0bc30ae1`), **rizagp/inferzero** (`fbb3cdb1` Windows DXGI `--ctx auto` budget).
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

## Source Hygiene Rules

- Prefer GitHub repos, PRs/issues, official docs, and local benchmark artifacts.
- Record exact file paths, URLs, commit IDs, and model revisions when known.
- For any performance claim, record batch/concurrency, prompt/output shape,
  quantization, hardware, graph mode, and whether correctness gates passed.
- Treat CUDA/HIP/Triton code as a pattern source, not a drop-in XPU solution.
