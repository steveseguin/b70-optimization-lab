// arcane/tests/test_ltx25_dit_prof_gpu.cpp — Wave-58 Track B Card-4 LTX 2.5 DiT single-block per-op profiler and
// ff_in / ff_out Vnni16 vs RowMajor GPU-event microbenchmark, using high-entropy PRNG BF16 synthetic weights
// (zero checkpoint, zero safetensors I/O, zero environment-variable reads, zero custom kernels of its own).
//
// Public APIs used (read-only headers, unmodified): ltx25_dit.hpp (Ltx25AvBlockConfig, Ltx25AvBlockWeights,
// Ltx25AvBlockInputs, Ltx25AvScratch, Ltx25AvLimits, Ltx25RopeHost/Views, Ltx25Timestep, Ltx25RopeView, Ltx25Linear,
// Ltx25AttnWeights, ltx25_av_block_tensors, ltx25_stored_elems, ltx25_av_block_elems, ltx25_align32,
// plan_ltx25_scratch, build_ltx25_rope, check_ltx25_inputs, check_ltx25_limits, Ltx25GpuOps, run_ltx25_av_block)
// and xe2_video_ops.hpp (vid::WeightLayout, vid::Bf16Weights, vid::Activation, vid::FrameParam, vid::launch_*,
// vid::choose_gemm_route, vid::cpu_pack_bf16_vnni).
// Ltx25AvBlockRunner is intentionally not instantiated because its constructor binds a SingleSafetensorsFile on disk;
// instead we mirror its exact device weight layout (`ltx25_stored_elems` slots on 32-element = 64-byte boundaries,
// `vid::cpu_pack_bf16_vnni` 16-row chunk packing into `weight_elements(Vnni16, first, K)` offsets, bounded host
// `ScopedHostStage` chunks) and run production `run_ltx25_av_block` with `Ltx25GpuOps` as the timing/parity oracle.
//
// Kernel budget: this TU submits ZERO parallel_for kernels of its own. It instantiates only `uint16_t` `vid::launch_*`
// entry points (reused by Ltx25GpuOps too), so `vid::launch_bf16_xmx_gemm` never sees a float `Out` instantiation:
//   XmxGemmKernel<uint16_t,{None,GeluTanh},{Vnni16,RowMajor}> = 4, SpmdGemmKernel<uint16_t,{Vnni16,RowMajor}> = 2,
//   BidirAttnKernel<{64,128},uint16_t,{true,false}> = 4, RopeKernel<uint16_t,uint16_t> = 1, RmsNormKernel<uint16_t> = 1,
//   AdaLnKernel<uint16_t,{true,false}> = 2, GatedAddKernel<uint16_t,{true,false}> = 2  -> 16 kernels total (< 25).
// (`make_ltx25_dit_config`, `Ltx25Clip` and `run_ltx25_block_op` do not exist in the current headers; the config is the
// default `Ltx25AvBlockConfig{}`: v_heads=32, v_head_dim=128, v_dim=4096, a_heads=32, a_head_dim=64, a_dim=2048,
// v_ff=16384, a_ff=8192, ff_bias=false, audio_ff_bias=true, 84 block tensors.)
// Clip geometry matches Ltx25E2eConfig defaults:
//   Stage A: 256x256 px, 145 frames -> latent 19x4x4 = 304 video tokens, 151 audio tokens, 1024 text context tokens.
//   Stage B: 256x256 px, 145 frames -> latent 19x8x8 = 1216 video tokens, 151 audio tokens, 1024 text context tokens.
// Projections multiply per-block ms by `48 * 8 = 384` (Stage A, 8 denoise steps x 48 blocks) and `48 * 3 = 144`
// (Stage B, 3 denoise steps x 48 blocks). `--ff-rows` defaults to 1024 (live E2E Ltx25E2eDitLimits default; at Stage B
// this chunks video FF into 1024 + 192 rows just like the live runner; `--ff-rows 4096` runs unchunked 1216 rows).
//
// Timing bases (never mixed in a speedup ratio):
//   - Per-op buckets: sum of `sycl::event` GPU timestamps (`command_end - command_start`) of every kernel in the
//     bucket per block, averaged over `--reps` timed reps on an `in_order` + `enable_profiling` queue.
//     `kernel_busy_sum_ms` is the sum of those 15 pure-kernel sums; `kernel_event_span_ms` is last kernel
//     `command_end` minus first kernel `command_start`; `inter_kernel_gap_ms` = span minus busy sum.
//   - `total_block_ms`: production `run_ltx25_av_block` with `Ltx25GpuOps` host wall time including `q.wait_and_throw()`
//     (input stream reset outside timer) — directly comparable to Wave-54's 6.613 / 15.053 ms/block numbers.
//     `profiled_wall_ms` is the same wall basis around `run_block_profiled` (the tagged mirror).
//   - Mirror equivalence gate: `run_block_profiled` output `vx`/`ax` must be bitwise equal to production
//     `run_ltx25_av_block` output on identical initial streams for BOTH layouts at BOTH shapes.
//
// Exact non-overlapping bucket partition of the 15 per-op buckets (every kernel in a block lands in exactly one):
//   v_sq        = video self-attn `attn1` to_q/to_k/to_v/to_out.0 GEMMs (4 launches)
//   txt_kv      = video text cross-attn `attn2` to_k/to_v GEMMs on text context (2 launches)
//   v_cross     = remaining video cross-attn projections: `attn2` to_q/to_out.0 (2) + AV cross-modality
//                 `audio_to_video` and `video_to_audio` to_q/to_k/to_v/to_out.0 (8) = 10 launches
//   ff_up       = video FF `ff_in` GEMMs (N=16384, K=4096, GeluTanh; `m` rows per ff_rows chunk)
//   ff_dn       = video FF `ff_out` GEMMs (N=4096, K=16384, None; `m` rows per ff_rows chunk)
//   gate        = all six `to_gate_logits` GEMMs (N=32, 6 launches)
//   audio_gemm  = all pure-audio linear layers: `audio_attn1` q/k/v/out, `audio_attn2` q/k/v/out,
//                 `audio_ff_in` and `audio_ff_out` GEMMs
//   attn_v_self = `launch_bidir_attn` for video self-attention (1 launch)
//   attn_v_txt  = `launch_bidir_attn` for video text cross-attention (1 launch)
//   attn_cross  = `launch_bidir_attn` for AV cross-modality attentions `audio_to_video` and `video_to_audio` (2 launches)
//   attn_audio  = `launch_bidir_attn` for pure-audio attentions `audio_attn1` and `audio_attn2` (2 launches)
//   adaln       = `launch_adaln_rms_modulate` (normalize=true and false variants, 12 launches)
//   rmsnorm     = `launch_rms_norm` Q/K norms (12 launches)
//   rope        = `launch_rope_split_half` (8 launches)
//   gated_add   = `launch_gated_residual_add` (round_product=true and false, 8 launches)
// In the JSON receipts, `bucket_ms` maps all 15 names PLUS `total_block_ms`; `projected_ms` maps all 15 names PLUS
// `total_block_ms` (all multiplied by `48*8` for Stage A and `48*3` for Stage B) plus `bucket_sum_ms`,
// `kernel_event_span_ms` and `profiled_wall_ms`. In JSON, per-stage `"vnni16"` and `"rowmajor"` are the two measured
// runs and `"primary"` duplicates `"vnni16"` (production `prepack=true` default) for direct consumption.
//
// Card safety & hygiene:
//   - Strict lowercase canonical 12-char PCI BDF gate BEFORE any sycl::context / queue / USM allocation (default
//     `--device 4 --expect-bdf 0000:a3:00.0`), re-verified on queue/context after creation.
//   - Explicit `sycl::async_handler` on both context and queue backed by `lx::AsyncErrorLatch`; zero recorded async
//     exceptions is a hard gate.
//   - `HostStaging` hygiene via `lx::ScopedHostStage` (drains all touching queues on destruction, leaks on drain
//     failure rather than freeing DMA-active memory), `lx::DevAlloc` (queue-draining USM destructor with leak-on-
//     drain-failure), `lx::QueueDrain`, and 20 ms post-free pauses after all device allocations are destroyed.
//   - `TOTAL_NEW_GPU_FAULTS` is counted by the external orchestrator's kernel-journal runner; this binary is
//     `TOTAL_NEW_GPU_FAULTS=0` friendly (fail-closed BDF gate, no restart loops, graceful drains before every free
//     and after teardown, zero hard process kills, zero power/sysfs/sysctl writes).
//   - Host `VmHWM` read from `/proc/self/status` (kernel peak RSS) gated fail-closed at `<= 2.5 GiB`.
//   - Free VRAM checked before and after teardown (`>= free_before - 512 MiB` L0 driver slab allowance) plus
//     `lx::require_free_vram` 2 GiB reserve before allocating.
//   - `--json` is never written when omitted, refuses `.safetensors` targets and aliasing `argv[0]`, and writes via
//     mkstemp + write loop + fsync + close + atomic rename.
//   - Exit codes: 0 = all gates PASS, 2 = CLI error, 3 = BDF gate mismatch/format failure, 1 = runtime or gate failure.
//
// Build (orchestrator runs this AFTER Track A lands; this test never compiles or runs itself):
//   icpx -fsycl -std=c++20 -O2 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option
//     -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel
//     -Iarcane/include -Iarcane/include/kernels/video -Iarcane/include/loaders -Iarcane/src/models
//     arcane/tests/test_ltx25_dit_prof_gpu.cpp -o /tmp/w58/test_ltx25_dit_prof_gpu -ldl
// Run:
//   /tmp/w58/test_ltx25_dit_prof_gpu --device 4 --expect-bdf 0000:a3:00.0 --json /tmp/w58/dit_prof.json

#include "ltx25_dit.hpp"

#include <sycl/sycl.hpp>

#if __has_include(<level_zero/ze_api.h>) && __has_include(<sycl/ext/oneapi/backend/level_zero.hpp>)
#include <level_zero/ze_api.h>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#define LTX25_DIT_PROF_HAS_L0 1
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include <unistd.h>

namespace {

namespace lx = b70::ltx25;
namespace vid = b70::kernels::video;

constexpr uint64_t kHwmCapBytes = 2684354560ULL;                  // 2.5 GiB exact host VmHWM cap
constexpr uint64_t kVramReserveBytes = uint64_t{2} << 30;         // 2 GiB free-VRAM reserve before allocations
constexpr uint64_t kVramSlabAllowanceBytes = uint64_t{512} << 20; // 512 MiB L0 driver slab retention allowance
constexpr uint64_t kHostChunkBytes = uint64_t{8} << 20;           // 8 MiB host staging per weight chunk
constexpr size_t kPlannedKernelBudget = 24;
static_assert(kPlannedKernelBudget < 25, "kernel budget must stay strictly below 25");

constexpr int kAudioTokens = 151;
constexpr int kContextTokens = 1024;
constexpr double kFps = 24.0;
constexpr int kBlocksPerStep = 48;
constexpr int kStageASteps = 8;
constexpr int kStageBSteps = 3;

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}

class CliError : public std::runtime_error {
public:
    explicit CliError(const std::string& m) : std::runtime_error(m) {}
};

class BdfFail : public std::runtime_error {
public:
    explicit BdfFail(const std::string& m) : std::runtime_error(m) {}
};

// ---------------------------------------------------------------------------------------------------------------------
// Self-contained FIPS 180-4 SHA-256 (receipt fingerprints)
// ---------------------------------------------------------------------------------------------------------------------
std::string sha256_hex(const void* data, size_t len) {
    static constexpr uint32_t kK[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    auto rotr = [](uint32_t x, unsigned n) { return (x >> n) | (x << (32 - n)); };
    uint32_t h[8] = {0x6a09e667u,0xbb67ae85u,0x3c6ef372u,0xa54ff53au,
                     0x510e527fu,0x9b05688cu,0x1f83d9abu,0x5be0cd19u};
    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    auto compress = [&](const uint8_t* block) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        }
        for (int t = 16; t < 64; ++t) {
            const uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            const uint32_t ch = (e & f) ^ (~e & g);
            const uint32_t t1 = hh + S1 + ch + kK[i] + w[i];
            const uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1; d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    while (len - off >= 64) {
        compress(p + off);
        off += 64;
    }
    uint8_t tail[128] = {};
    const size_t rem = len - off;
    if (rem) std::memcpy(tail, p + off, rem);
    tail[rem] = 0x80u;
    const size_t tail_len = (rem < 56) ? 64 : 128;
    const uint64_t bits = static_cast<uint64_t>(len) * 8ULL;
    for (int i = 0; i < 8; ++i) tail[tail_len - 1 - i] = static_cast<uint8_t>(bits >> (8 * i));
    compress(tail);
    if (tail_len == 128) compress(tail + 64);
    char hex[65];
    static constexpr char kHex[] = "0123456789abcdef";
    for (int i = 0; i < 8; ++i) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t byte = static_cast<uint8_t>(h[i] >> (24 - 8 * b));
            hex[i * 8 + b * 2] = kHex[byte >> 4];
            hex[i * 8 + b * 2 + 1] = kHex[byte & 0xf];
        }
    }
    hex[64] = '\0';
    return std::string(hex, 64);
}

// ---------------------------------------------------------------------------------------------------------------------
// High-entropy PRNG (SplitMix64 -> uniform floats -> BF16): incompressible, defeats FlatCCS 2x compression mirages.
// ---------------------------------------------------------------------------------------------------------------------
struct Prng {
    uint64_t state;

    explicit Prng(uint64_t seed) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    float uniform_signed() {
        // 24 random bits scaled into [-1, 1); no repeating period or constant patterns.
        const uint32_t bits = static_cast<uint32_t>(next_u64() >> 40);
        return static_cast<float>(bits) * (2.0f / 16777216.0f) - 1.0f;
    }

    uint16_t bf16(float scale) { return vid::f32_to_bf16(uniform_signed() * scale); }

    void fill(std::vector<uint16_t>& v, size_t n, float scale) {
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = bf16(scale);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Level-Zero PCI BDF query + strict lowercase canonical check (before ANY context/alloc)
// ---------------------------------------------------------------------------------------------------------------------
class ScopedDlHandle {
public:
    ScopedDlHandle() noexcept {
        h_ = dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!h_) h_ = dlopen("libze_loader.so", RTLD_NOW | RTLD_LOCAL);
    }
    ~ScopedDlHandle() { if (h_) { try { dlclose(h_); } catch (...) {} } }
    ScopedDlHandle(const ScopedDlHandle&) = delete;
    ScopedDlHandle& operator=(const ScopedDlHandle&) = delete;
    void* get() const noexcept { return h_; }

private:
    void* h_ = nullptr;
};

std::string pci_bdf_of(const sycl::device& dev) {
#if LTX25_DIT_PROF_HAS_L0
    try {
        if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return {};
        ScopedDlHandle ze_lib;
        if (!ze_lib.get()) return {};
        using Fn = ze_result_t(ZE_APICALL*)(ze_device_handle_t, ze_pci_ext_properties_t*);
        Fn fn = reinterpret_cast<Fn>(dlsym(ze_lib.get(), "zeDevicePciGetPropertiesExt"));
        if (!fn) return {};
        ze_pci_ext_properties_t props{};
        props.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
        props.pNext = nullptr;
        const auto ze_dev = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev);
        if (fn(ze_dev, &props) != ZE_RESULT_SUCCESS) return {};
        const auto& a = props.address;
        if (a.domain > 0xffff || a.bus > 0xff || a.device > 0x1f || a.function > 7) return {};
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", unsigned(a.domain), unsigned(a.bus),
                      unsigned(a.device), unsigned(a.function));
        return std::string(buf);
    } catch (...) {
        return {};
    }
#else
    (void)dev;
    return {};
#endif
}

bool is_strict_canonical_bdf(const std::string& s) {
    if (s.size() != 12) return false;
    if (s[4] != ':' || s[7] != ':' || s[10] != '.') return false;
    auto hex_lc = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
    };
    for (size_t i : {size_t{0}, size_t{1}, size_t{2}, size_t{3}, size_t{5}, size_t{6}, size_t{8}, size_t{9}})
        if (!hex_lc(s[i])) return false;
    if (s[11] < '0' || s[11] > '7') return false;
    const unsigned dev = unsigned(s[8] <= '9' ? s[8] - '0' : s[8] - 'a' + 10) * 16u +
                         unsigned(s[9] <= '9' ? s[9] - '0' : s[9] - 'a' + 10);
    return dev <= 0x1fu;
}

std::vector<sycl::device> enum_gpus() {
    auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
    std::vector<sycl::device> l0;
    for (const auto& d : all)
        if (d.get_backend() == sycl::backend::ext_oneapi_level_zero) l0.push_back(d);
    return l0.empty() ? all : l0;
}

uint64_t free_vram_bytes(const sycl::device& d) {
    try {
        if (!d.has(sycl::aspect::ext_intel_free_memory)) return 0;
        return static_cast<uint64_t>(d.get_info<sycl::ext::intel::info::device::free_memory>());
    } catch (...) {
        return 0;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// JSON helpers, atomic write, suffix/alias guards
// ---------------------------------------------------------------------------------------------------------------------
std::string json_escape(const std::string& s) {
    std::string out = "\"";
    for (char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default: {
                const unsigned char uc = static_cast<unsigned char>(c);
                if (uc < 0x20u) {
                    char buf[7];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(uc));
                    out += buf;
                } else {
                    out += c;
                }
                break;
            }
        }
    }
    out += '"';
    return out;
}

bool is_safetensors_path(const std::string& path) {
    std::string lower = path;
    std::transform(lower.begin(), lower.end(), lower.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return lower.size() >= 12 && lower.compare(lower.size() - 12, 12, ".safetensors") == 0;
}

bool paths_alias(const std::string& a, const std::string& b) {
    try {
        std::error_code ec_eq;
        const bool same_file = std::filesystem::equivalent(a, b, ec_eq);
        if (!ec_eq && same_file) return true;
        std::error_code ec_a, ec_b;
        auto ca = std::filesystem::weakly_canonical(std::filesystem::path(a), ec_a);
        auto cb = std::filesystem::weakly_canonical(std::filesystem::path(b), ec_b);
        if (ec_a) { ec_a.clear(); ca = std::filesystem::absolute(a, ec_a).lexically_normal(); }
        if (ec_b) { ec_b.clear(); cb = std::filesystem::absolute(b, ec_b).lexically_normal(); }
        return !ec_a && !ec_b && ca == cb;
    } catch (...) {
        return a == b;
    }
}

void write_json_atomic(const std::string& path, const std::string& text) {
    require(!path.empty(), "output JSON path must not be empty");
    require(!is_safetensors_path(path), "output JSON path must not target a .safetensors file");
    std::string tmpl = path + ".tmp.XXXXXX";
    std::vector<char> buf(tmpl.begin(), tmpl.end());
    buf.push_back('\0');
    const int raw_fd = ::mkstemp(buf.data());
    require(raw_fd >= 0, std::string("mkstemp failed for temporary output JSON: ") + std::strerror(errno));
    struct TmpGuard {
        int fd;
        const char* p;
        bool committed = false;
        ~TmpGuard() {
            if (fd >= 0) (void)::close(fd);
            if (!committed) (void)::unlink(p);
        }
    } g{raw_fd, buf.data(), false};
    size_t off = 0;
    while (off < text.size()) {
        const ssize_t n = ::write(g.fd, text.data() + off, text.size() - off);
        if (n < 0 && errno == EINTR) continue;
        require(n > 0, std::string("write failed for temporary output JSON: ") + g.p);
        off += static_cast<size_t>(n);
    }
    require(::fsync(g.fd) == 0, std::string("fsync failed for temporary output JSON: ") + g.p);
    const int crc = ::close(g.fd);
    g.fd = -1;
    require(crc == 0, std::string("close failed for temporary output JSON: ") + g.p);
    std::error_code ec;
    std::filesystem::rename(std::filesystem::path(g.p), std::filesystem::path(path), ec);
    require(!ec, "atomic rename of output JSON failed: " + ec.message());
    g.committed = true;
}

void write_failure_json_noexcept(const std::string& path, const std::string& argv0, const std::string& msg) noexcept {
    try {
        if (path.empty() || is_safetensors_path(path)) return;
        if (!argv0.empty() && paths_alias(path, argv0)) return;
        const std::string text = std::string("{\"ok\":false,\"mode\":\"ltx25_dit_block_prof_and_ff_layout_bench\",\"error\":") +
                                 json_escape(msg) + "}\n";
        write_json_atomic(path, text);
    } catch (...) {
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Host memory telemetry (/proc/self/status VmRSS + kernel-tracked peak VmHWM)
// ---------------------------------------------------------------------------------------------------------------------
struct RssSample {
    uint64_t rss_bytes = 0;
    uint64_t hwm_bytes = 0;
};

RssSample read_proc_status() {
    RssSample s;
    std::ifstream in("/proc/self/status");
    if (!in.is_open()) throw std::runtime_error("cannot open /proc/self/status for fail-closed VmHWM gate");
    std::string line;
    bool have_rss = false, have_hwm = false;
    while (std::getline(in, line)) {
        unsigned long long kb = 0;
        if (line.rfind("VmRSS:", 0) == 0) {
            if (std::sscanf(line.c_str() + 6, "%llu", &kb) == 1 && kb > 0) {
                s.rss_bytes = kb * 1024ULL;
                have_rss = true;
            }
        } else if (line.rfind("VmHWM:", 0) == 0) {
            if (std::sscanf(line.c_str() + 6, "%llu", &kb) == 1 && kb > 0) {
                s.hwm_bytes = kb * 1024ULL;
                have_hwm = true;
            }
        }
    }
    if (in.bad() || !have_rss || !have_hwm || s.rss_bytes == 0 || s.hwm_bytes == 0)
        throw std::runtime_error("failed to read nonzero VmRSS and VmHWM from /proc/self/status (fail closed)");
    return s;
}

// ---------------------------------------------------------------------------------------------------------------------
// Check log, statistics, diff metrics
// ---------------------------------------------------------------------------------------------------------------------
struct CheckEntry {
    std::string name;
    bool ok = false;
    std::string extra_json;
};

struct CheckLog {
    std::vector<CheckEntry> items;

    void add(const std::string& name, bool ok, const std::string& extra_json = "") {
        items.push_back({name, ok, extra_json});
        if (!ok) std::cerr << "CHECK FAIL: " << name << '\n';
    }

    size_t pass_count() const {
        size_t n = 0;
        for (const auto& c : items) if (c.ok) ++n;
        return n;
    }

    size_t fail_count() const { return items.size() - pass_count(); }
    bool all_ok() const { return fail_count() == 0; }

    std::string to_json() const {
        std::ostringstream os;
        os << '[';
        for (size_t i = 0; i < items.size(); ++i) {
            if (i) os << ',';
            os << "{\"name\":" << json_escape(items[i].name) << ",\"pass\":" << (items[i].ok ? "true" : "false");
            if (!items[i].extra_json.empty()) os << ',' << items[i].extra_json;
            os << '}';
        }
        os << ']';
        return os.str();
    }
};

bool positive_finite(double v) { return std::isfinite(v) && v > 0.0; }

struct MsSummary {
    double mean_ms = 0.0, median_ms = 0.0, min_ms = 0.0, p90_ms = 0.0, max_ms = 0.0, std_ms = 0.0;
};

MsSummary summarize_ms(std::vector<double> vals) {
    require(!vals.empty(), "summarize_ms on empty sample vector");
    MsSummary m;
    double sum = 0.0;
    for (double v : vals) sum += v;
    m.mean_ms = sum / static_cast<double>(vals.size());
    double var = 0.0;
    for (double v : vals) { const double d = v - m.mean_ms; var += d * d; }
    m.std_ms = std::sqrt(var / static_cast<double>(vals.size()));
    std::sort(vals.begin(), vals.end());
    m.min_ms = vals.front();
    m.max_ms = vals.back();
    const size_t mid = vals.size() / 2;
    m.median_ms = (vals.size() % 2 == 0) ? 0.5 * (vals[mid - 1] + vals[mid]) : vals[mid];
    const size_t p90 = std::min(vals.size() - 1, static_cast<size_t>(std::ceil(0.90 * vals.size())) - 1);
    m.p90_ms = vals[p90];
    return m;
}

std::string ms_summary_json(const MsSummary& m) {
    std::ostringstream os;
    os << std::setprecision(10)
       << "{\"mean_ms\":" << m.mean_ms << ",\"median_ms\":" << m.median_ms
       << ",\"min_ms\":" << m.min_ms << ",\"p90_ms\":" << m.p90_ms
       << ",\"max_ms\":" << m.max_ms << ",\"std_ms\":" << m.std_ms << '}';
    return os.str();
}

struct BitDiff {
    double rel_l2 = 0.0, max_abs = 0.0;
    uint64_t nonfinite = 0;
    bool bitwise_equal = false;
};

BitDiff compare_bf16_bits(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref) {
    BitDiff d;
    d.bitwise_equal = (got == ref);
    double err2 = 0.0, ref2 = 0.0;
    const size_t n = std::min(got.size(), ref.size());
    for (size_t i = 0; i < n; ++i) {
        const float a = vid::bf16_to_f32(got[i]), b = vid::bf16_to_f32(ref[i]);
        if (!std::isfinite(a) || !std::isfinite(b)) {
            ++d.nonfinite;
            continue;
        }
        const double e = static_cast<double>(a) - static_cast<double>(b);
        err2 += e * e;
        ref2 += static_cast<double>(b) * static_cast<double>(b);
        d.max_abs = std::max(d.max_abs, std::abs(e));
    }
    if (got.size() != ref.size()) {
        ++d.nonfinite;
        d.rel_l2 = std::numeric_limits<double>::infinity();
    } else {
        d.rel_l2 = std::sqrt(err2) / std::max(1e-30, std::sqrt(ref2));
    }
    return d;
}

std::vector<uint16_t> download_u16(sycl::queue& q, const uint16_t* p, size_t n) {
    lx::ScopedHostStage<uint16_t> stage(n, {&q});
    q.memcpy(stage.data(), p, n * sizeof(uint16_t)).wait_and_throw();
    return std::vector<uint16_t>(stage.data(), stage.data() + n);
}

lx::DevAlloc<uint16_t> upload_u16(sycl::queue& q, const std::vector<uint16_t>& h) {
    require(!h.empty(), "upload_u16 empty host vector");
    lx::DevAlloc<uint16_t> d(q, h.size());
    lx::ScopedHostStage<uint16_t> stage(h.size(), {&q});
    std::copy(h.begin(), h.end(), stage.data());
    q.memcpy(d.get(), stage.data(), h.size() * sizeof(uint16_t)).wait_and_throw();
    return d;
}

lx::DevAlloc<uint16_t> alloc_u16(sycl::queue& q, size_t n) {
    require(n > 0, "alloc_u16 zero size");
    return lx::DevAlloc<uint16_t>(q, n);
}

// ---------------------------------------------------------------------------------------------------------------------
// Per-op buckets and exact mirror of run_ltx25_av_block
// ---------------------------------------------------------------------------------------------------------------------
enum class Bucket : size_t {
    VSq = 0, TxtKv, VCross, FfUp, FfDn, Gate, AudioGemm,
    AttnVSelf, AttnVTxt, AttnCross, AttnAudio,
    Adaln, RmsNorm, Rope, GatedAdd, Count
};
constexpr size_t kNumBuckets = static_cast<size_t>(Bucket::Count);

constexpr const char* kBucketNames[kNumBuckets] = {
    "v_sq", "txt_kv", "v_cross", "ff_up", "ff_dn", "gate", "audio_gemm",
    "attn_v_self", "attn_v_txt", "attn_cross", "attn_audio",
    "adaln", "rmsnorm", "rope", "gated_add"
};

const char* layout_name(vid::WeightLayout l) {
    return l == vid::WeightLayout::Vnni16 ? "Vnni16" : "RowMajor";
}

uint64_t event_gpu_ns(const sycl::event& e) {
    const auto start = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    const auto end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return end >= start ? static_cast<uint64_t>(end - start) : uint64_t{0};
}

// Mirrors run_ltx25_av_block in ltx25_dit.hpp statement-for-statement (same ada, Site, attend, self_attention,
// text_attention, feed_forward lambdas and call order) while recording each launch's returned sycl::event into
// its mutually exclusive bucket. Verified bitwise against run_ltx25_av_block at runtime.
void run_block_profiled(sycl::queue& q, std::array<std::vector<sycl::event>, kNumBuckets>& ev,
                        const lx::Ltx25AvBlockConfig& c, const lx::Ltx25AvBlockWeights& w,
                        const lx::Ltx25AvBlockInputs& in, const lx::Ltx25RopeViews& rope,
                        const lx::Ltx25AvScratch& s) {
    const int V = c.v_dim(), A = c.a_dim();
    const auto gemm_to = [&](Bucket b, const uint16_t* a, const lx::Ltx25Linear& l, uint16_t* out, int m, int n, int k,
                             vid::Activation act, vid::WeightLayout layout) {
        ev[static_cast<size_t>(b)].push_back(
            vid::launch_bf16_xmx_gemm<uint16_t>(q, a, vid::Bf16Weights{l.w, layout}, l.b, out, m, n, k, act));
    };
    const auto adaln_to = [&](const uint16_t* x, uint16_t* out, const vid::FrameParam& scale,
                              const vid::FrameParam& shift, int tokens, int dim, float eps, bool normalize) {
        ev[static_cast<size_t>(Bucket::Adaln)].push_back(
            vid::launch_adaln_rms_modulate<uint16_t>(q, x, out, scale, shift, tokens, dim, eps, normalize));
    };
    const auto residual_to = [&](uint16_t* x, const uint16_t* y, const vid::FrameParam& gate, int tokens, int dim,
                                 bool round_product) {
        ev[static_cast<size_t>(Bucket::GatedAdd)].push_back(
            vid::launch_gated_residual_add<uint16_t>(q, x, y, gate, tokens, dim, round_product));
    };
    const auto ada = [](const uint16_t* table, int row, const lx::Ltx25Timestep& t, int param, int params, int dim) {
        const size_t d = static_cast<size_t>(dim);
        return vid::FrameParam{t.data + static_cast<size_t>(param) * d, table + static_cast<size_t>(row) * d,
                               static_cast<size_t>(params) * d, t.rows, t.tokens_per_row};
    };
    struct Site {
        const lx::Ltx25AttnWeights& w;
        int heads, head_dim;
        const lx::Ltx25RopeView *q_rope, *k_rope;
    };
    const auto attend = [&](const Site& site, uint16_t* x, int m, int x_dim, const uint16_t* y, int n, int y_dim,
                            Bucket b_q, Bucket b_kv, Bucket b_out, Bucket b_attn) {
        const lx::Ltx25AttnWeights& a = site.w;
        const int inner = site.heads * site.head_dim;
        constexpr auto None = vid::Activation::None;
        gemm_to(b_q, x, a.q, s.q, m, inner, x_dim, None, w.layout);
        gemm_to(Bucket::Gate, x, a.gate, s.gate, m, site.heads, x_dim, None, w.layout);
        gemm_to(b_kv, y, a.k, s.k, n, inner, y_dim, None, w.layout);
        gemm_to(b_kv, y, a.v, s.v, n, inner, y_dim, None, w.layout);
        ev[static_cast<size_t>(Bucket::RmsNorm)].push_back(
            vid::launch_rms_norm<uint16_t>(q, s.q, a.q_norm, s.q, m, inner, c.qk_eps));
        ev[static_cast<size_t>(Bucket::RmsNorm)].push_back(
            vid::launch_rms_norm<uint16_t>(q, s.k, a.k_norm, s.k, n, inner, c.qk_eps));
        if (site.q_rope)
            ev[static_cast<size_t>(Bucket::Rope)].push_back(
                vid::launch_rope_split_half<uint16_t, uint16_t>(q, s.q, site.q_rope->cos, site.q_rope->sin,
                                                               m, site.heads, site.head_dim));
        if (site.k_rope)
            ev[static_cast<size_t>(Bucket::Rope)].push_back(
                vid::launch_rope_split_half<uint16_t, uint16_t>(q, s.k, site.k_rope->cos, site.k_rope->sin,
                                                               n, site.heads, site.head_dim));
        ev[static_cast<size_t>(b_attn)].push_back(
            vid::launch_bidir_attn<uint16_t>(q, s.q, s.k, s.v, s.gate, s.attn, m, n, site.heads, site.head_dim, 2.0f));
        gemm_to(b_out, s.attn, a.out, x, m, x_dim, inner, None, w.layout);
    };
    const auto self_attention = [&](uint16_t* x, uint16_t* norm, int m, int dim, const Site& site,
                                    const uint16_t* table, const lx::Ltx25Timestep& t, Bucket b_gemm, Bucket b_attn) {
        adaln_to(x, norm, ada(table, 1, t, 1, 9, dim), ada(table, 0, t, 0, 9, dim), m, dim, c.ada_eps, true);
        attend(site, norm, m, dim, norm, m, dim, b_gemm, b_gemm, b_gemm, b_attn);
        residual_to(x, norm, ada(table, 2, t, 2, 9, dim), m, dim, false);
    };
    const auto text_attention = [&](uint16_t* x, uint16_t* norm, int m, int dim, const uint16_t* context, int n,
                                    int context_dim, const Site& site, const uint16_t* table, const lx::Ltx25Timestep& t,
                                    const uint16_t* prompt_table, const lx::Ltx25Timestep& prompt, bool video_site) {
        adaln_to(x, norm, ada(table, 7, t, 7, 9, dim), ada(table, 6, t, 6, 9, dim), m, dim, c.ada_eps, true);
        adaln_to(context, s.context, ada(prompt_table, 1, prompt, 1, 2, context_dim),
                 ada(prompt_table, 0, prompt, 0, 2, context_dim), n, context_dim, c.ada_eps, false);
        if (video_site)
            attend(site, norm, m, dim, s.context, n, context_dim,
                   Bucket::VCross, Bucket::TxtKv, Bucket::VCross, Bucket::AttnVTxt);
        else
            attend(site, norm, m, dim, s.context, n, context_dim,
                   Bucket::AudioGemm, Bucket::AudioGemm, Bucket::AudioGemm, Bucket::AttnAudio);
        residual_to(x, norm, ada(table, 8, t, 8, 9, dim), m, dim, true);
    };
    const auto feed_forward = [&](uint16_t* x, uint16_t* norm, int m, int dim, int hidden, const lx::Ltx25Linear& up,
                                  vid::WeightLayout up_layout, const lx::Ltx25Linear& down, const uint16_t* table,
                                  const lx::Ltx25Timestep& t, Bucket b_up, Bucket b_dn) {
        adaln_to(x, norm, ada(table, 4, t, 4, 9, dim), ada(table, 3, t, 3, 9, dim), m, dim, c.ada_eps, true);
        for (int first = 0; first < m; first += s.ff_rows) {
            const int rows = std::min(s.ff_rows, m - first);
            uint16_t* const part = norm + static_cast<size_t>(first) * static_cast<size_t>(dim);
            gemm_to(b_up, part, up, s.ff, rows, hidden, dim, vid::Activation::GeluTanh, up_layout);
            gemm_to(b_dn, s.ff, down, part, rows, dim, hidden, vid::Activation::None, w.layout);
        }
        residual_to(x, norm, ada(table, 5, t, 5, 9, dim), m, dim, false);
    };

    const bool audio = in.a_tokens > 0;
    const int mv = in.v_tokens, ma = in.a_tokens;
    self_attention(in.vx, s.v_norm, mv, V, {w.attn1, c.v_heads, c.v_head_dim, &rope.v_self, &rope.v_self},
                   w.scale_shift_table, in.v_time, Bucket::VSq, Bucket::AttnVSelf);
    text_attention(in.vx, s.v_norm, mv, V, in.v_context, in.v_context_tokens, c.v_context_dim,
                   {w.attn2, c.v_heads, c.v_head_dim, nullptr, nullptr}, w.scale_shift_table, in.v_time,
                   w.prompt_scale_shift_table, in.v_prompt, true);
    if (audio) {
        self_attention(in.ax, s.a_norm, ma, A,
                       {w.audio_attn1, c.a_heads, c.a_head_dim, &rope.a_self, &rope.a_self},
                       w.audio_scale_shift_table, in.a_time, Bucket::AudioGemm, Bucket::AttnAudio);
        text_attention(in.ax, s.a_norm, ma, A, in.a_context, in.a_context_tokens, c.a_context_dim,
                       {w.audio_attn2, c.a_heads, c.a_head_dim, nullptr, nullptr}, w.audio_scale_shift_table, in.a_time,
                       w.audio_prompt_scale_shift_table, in.a_prompt, false);
        const auto modulate_pair = [&](int first) {
            adaln_to(in.vx, s.v_norm, ada(w.ca_video_table, first, in.v_cross, first, 4, V),
                     ada(w.ca_video_table, first + 1, in.v_cross, first + 1, 4, V), mv, V, c.ada_eps, true);
            adaln_to(in.ax, s.a_norm, ada(w.ca_audio_table, first, in.a_cross, first, 4, A),
                     ada(w.ca_audio_table, first + 1, in.a_cross, first + 1, 4, A), ma, A, c.ada_eps, true);
        };
        if (in.audio_to_video) {
            modulate_pair(0);
            attend({w.audio_to_video, c.a_heads, c.a_head_dim, &rope.v_cross, &rope.a_cross}, s.v_norm, mv, V,
                   s.a_norm, ma, A, Bucket::VCross, Bucket::VCross, Bucket::VCross, Bucket::AttnCross);
            residual_to(in.vx, s.v_norm, ada(w.ca_video_table, 4, in.v_cross_gate, 0, 1, V), mv, V, false);
        }
        if (in.video_to_audio) {
            modulate_pair(2);
            attend({w.video_to_audio, c.a_heads, c.a_head_dim, &rope.a_cross, &rope.v_cross}, s.a_norm, ma, A,
                   s.v_norm, mv, V, Bucket::VCross, Bucket::VCross, Bucket::VCross, Bucket::AttnCross);
            residual_to(in.ax, s.a_norm, ada(w.ca_audio_table, 4, in.a_cross_gate, 0, 1, A), ma, A, false);
        }
    }
    feed_forward(in.vx, s.v_norm, mv, V, c.v_ff(), w.ff_in, lx::ltx25_ff_in_layout(c, w.layout), w.ff_out,
                 w.scale_shift_table, in.v_time, Bucket::FfUp, Bucket::FfDn);
    if (audio) feed_forward(in.ax, s.a_norm, ma, A, c.a_ff(), w.audio_ff_in, w.layout, w.audio_ff_out,
                            w.audio_scale_shift_table, in.a_time, Bucket::AudioGemm, Bucket::AudioGemm);
}

std::string bucket_defs_json() {
    return std::string("{")
        + "\"v_sq\":\"attn1 to_q/to_k/to_v/to_out.0 GEMMs (4)\","
        + "\"txt_kv\":\"attn2 text-context to_k/to_v GEMMs (2)\","
        + "\"v_cross\":\"attn2 to_q/to_out.0 (2) plus audio_to_video & video_to_audio q/k/v/out (8)\","
        + "\"ff_up\":\"video ff_in N=16384 K=4096 GeluTanh GEMMs per ff_rows chunk\","
        + "\"ff_dn\":\"video ff_out N=4096 K=16384 None GEMMs per ff_rows chunk\","
        + "\"gate\":\"all six to_gate_logits N=32 GEMMs\","
        + "\"audio_gemm\":\"audio_attn1 q/k/v/out + audio_attn2 q/k/v/out + audio_ff_in/out GEMMs\","
        + "\"attn_v_self\":\"launch_bidir_attn video self-attention (1)\","
        + "\"attn_v_txt\":\"launch_bidir_attn video text cross-attention (1)\","
        + "\"attn_cross\":\"launch_bidir_attn AV cross attentions audio_to_video & video_to_audio (2)\","
        + "\"attn_audio\":\"launch_bidir_attn audio self & audio text attentions (2)\","
        + "\"adaln\":\"launch_adaln_rms_modulate normalize true/false (12)\","
        + "\"rmsnorm\":\"launch_rms_norm q_norm & k_norm (12)\","
        + "\"rope\":\"launch_rope_split_half (8)\","
        + "\"gated_add\":\"launch_gated_residual_add round_product false/true (8)\","
        + "\"total_block_ms\":\"production run_ltx25_av_block with Ltx25GpuOps per-rep host wall including q.wait_and_throw() (ms)\""
        + "}";
}

// ---------------------------------------------------------------------------------------------------------------------
// Synthetic weight upload into BOTH Vnni16 and RowMajor device blocks with one PRNG pass per chunk
// ---------------------------------------------------------------------------------------------------------------------
struct DeviceBlockWeights {
    lx::DevAlloc<uint16_t> mem;
    lx::DevAlloc<uint16_t> ff_in_vnni_bench;         // true Vnni16 ff_in copy for the standalone layout microbench only
    lx::Ltx25AvBlockWeights w{};
    uint64_t stored_elems = 0;
    uint64_t device_bytes = 0;
    size_t tensor_count = 0;
};

void upload_synthetic_block_weights_both(sycl::queue& q, const lx::Ltx25AvBlockConfig& cfg, uint64_t seed,
                                         DeviceBlockWeights& out_vnni, DeviceBlockWeights& out_rm) {
    cfg.validate();
    out_vnni.w.layout = vid::WeightLayout::Vnni16;
    out_rm.w.layout = vid::WeightLayout::RowMajor;
    const std::vector<lx::Ltx25BlockTensor> want_vnni = lx::ltx25_av_block_tensors(cfg, out_vnni.w);
    const std::vector<lx::Ltx25BlockTensor> want_rm = lx::ltx25_av_block_tensors(cfg, out_rm.w);
    require(want_vnni.size() == 84 && want_rm.size() == 84,
            "default Ltx25AvBlockConfig must describe exactly 84 block tensors");
    out_vnni.tensor_count = want_vnni.size();
    out_rm.tensor_count = want_rm.size();
    out_vnni.stored_elems = lx::ltx25_av_block_elems(cfg, vid::WeightLayout::Vnni16);
    out_rm.stored_elems = lx::ltx25_av_block_elems(cfg, vid::WeightLayout::RowMajor);
    require(out_vnni.stored_elems == out_rm.stored_elems,
            "all matrix dims are multiples of 16 so Vnni16 and RowMajor stored element counts match");
    out_vnni.device_bytes = out_vnni.stored_elems * sizeof(uint16_t);
    out_rm.device_bytes = out_rm.stored_elems * sizeof(uint16_t);

    lx::require_free_vram(q, out_vnni.device_bytes + out_rm.device_bytes + uint64_t{384} * 1024 * 1024 + 134217728ULL,
                          kVramReserveBytes);
    out_vnni.mem = lx::DevAlloc<uint16_t>(q, static_cast<size_t>(out_vnni.stored_elems));
    out_rm.mem = lx::DevAlloc<uint16_t>(q, static_cast<size_t>(out_rm.stored_elems));
    out_vnni.ff_in_vnni_bench = lx::DevAlloc<uint16_t>(q, static_cast<size_t>(cfg.v_ff()) * cfg.v_dim());

    // Bounded anonymous host staging; ScopedHostStage drains queue and leaks on drain failure. Both are declared
    // BEFORE staging_drain so staging_drain runs first on destruction, draining all DMA before host stages free.
    const size_t max_chunk_elems = static_cast<size_t>(kHostChunkBytes / sizeof(uint16_t));
    lx::ScopedHostStage<uint16_t> h_rows(max_chunk_elems, {&q});
    lx::ScopedHostStage<uint16_t> h_packed(max_chunk_elems, {&q});
    const lx::QueueDrain staging_drain(q);
    Prng rng(seed);
    uint64_t off_vnni = 0, off_rm = 0;

    for (size_t i = 0; i < want_vnni.size(); ++i) {
        const lx::Ltx25BlockTensor& ev = want_vnni[i];
        const lx::Ltx25BlockTensor& er = want_rm[i];
        require(ev.name == er.name && ev.rows == er.rows && ev.cols == er.cols, "layout tensor plan mismatch");
        require(*ev.slot == nullptr && *er.slot == nullptr, "unexpected pre-populated weight slot");

        const size_t cols = static_cast<size_t>(ev.cols);
        const size_t rows = static_cast<size_t>(ev.rows);
        const vid::WeightLayout store_v = lx::ltx25_stored_layout(ev, vid::WeightLayout::Vnni16);
        const bool is_ff_in = ev.kind == lx::Ltx25TensorKind::Matrix && store_v == vid::WeightLayout::RowMajor &&
                              ev.packed != vid::WeightLayout::Vnni16;
        uint16_t* const dst_v = out_vnni.mem.get() + off_vnni;
        uint16_t* const dst_r = out_rm.mem.get() + off_rm;

        if (ev.kind != lx::Ltx25TensorKind::Matrix) {
            const size_t n = rows * cols;
            const size_t stored = static_cast<size_t>(lx::ltx25_stored_elems(ev, vid::WeightLayout::RowMajor));
            require(stored == n, "non-matrix stored element count must equal rows*cols for default config");
            const bool is_norm = (ev.kind == lx::Ltx25TensorKind::Vector &&
                                  ev.name.find("norm.weight") != std::string::npos);
            for (size_t done = 0; done < n; done += max_chunk_elems) {
                const size_t chunk = std::min(max_chunk_elems, n - done);
                for (size_t j = 0; j < chunk; ++j) {
                    const float u = rng.uniform_signed();
                    if (is_norm)
                        h_rows.vec()[j] = vid::f32_to_bf16(std::max(0.5f, 1.0f + 0.1f * u));
                    else
                        h_rows.vec()[j] = vid::f32_to_bf16(u * (ev.kind == lx::Ltx25TensorKind::Table ? 0.02f : 0.05f));
                }
                q.memcpy(dst_r + done, h_rows.data(), chunk * sizeof(uint16_t)).wait_and_throw();
                q.memcpy(dst_v + done, h_rows.data(), chunk * sizeof(uint16_t)).wait_and_throw();
            }
        } else {
            require(rows % 16 == 0 && cols % 16 == 0, "matrix rows/cols must be multiples of 16 for chunked VNNI pack");
            const size_t rows_per_chunk = std::max(size_t{16}, std::min(rows, (max_chunk_elems / cols) / 16 * 16));
            require(rows_per_chunk % 16 == 0 && rows_per_chunk * cols <= max_chunk_elems, "bad rows_per_chunk");
            const float w_scale = 0.7f / std::sqrt(static_cast<float>(ev.cols));
            for (size_t first = 0; first < rows; first += rows_per_chunk) {
                const size_t count = std::min(rows_per_chunk, rows - first);
                require(count % 16 == 0 && count * cols <= max_chunk_elems, "bad chunk row count");
                for (size_t j = 0; j < count * cols; ++j) h_rows.vec()[j] = rng.bf16(w_scale);
                q.memcpy(dst_r + first * cols, h_rows.data(), count * cols * sizeof(uint16_t)).wait_and_throw();
                if (store_v == vid::WeightLayout::RowMajor) {
                    // Video ff_in: production stores RowMajor even in a Vnni16 block (ltx25_stored_layout / t.packed).
                    q.memcpy(dst_v + first * cols, h_rows.data(), count * cols * sizeof(uint16_t)).wait_and_throw();
                    if (is_ff_in) {
                        vid::cpu_pack_bf16_vnni(h_rows.data(), h_packed.data(), static_cast<int>(count), ev.cols);
                        uint16_t* const bench_dst = out_vnni.ff_in_vnni_bench.get() + first * cols;
                        q.memcpy(bench_dst, h_packed.data(), count * cols * sizeof(uint16_t)).wait_and_throw();
                    }
                } else {
                    vid::cpu_pack_bf16_vnni(h_rows.data(), h_packed.data(), static_cast<int>(count), ev.cols);
                    const size_t packed_elems = vid::weight_elements(vid::WeightLayout::Vnni16, static_cast<int>(count), ev.cols);
                    require(packed_elems == count * cols, "unexpected packed chunk element count");
                    const size_t tile_off = vid::weight_elements(vid::WeightLayout::Vnni16, static_cast<int>(first), ev.cols);
                    q.memcpy(dst_v + tile_off, h_packed.data(), packed_elems * sizeof(uint16_t)).wait_and_throw();
                }
            }
        }
        *ev.slot = dst_v;
        *er.slot = dst_r;
        off_vnni += static_cast<uint64_t>(lx::ltx25_stored_elems(ev, vid::WeightLayout::Vnni16));
        off_rm += static_cast<uint64_t>(lx::ltx25_stored_elems(er, vid::WeightLayout::RowMajor));
    }
    q.wait_and_throw();
    require(off_vnni == out_vnni.stored_elems && off_rm == out_rm.stored_elems, "weight slot offsets did not close");
    require(lx::QueueDrain::drain(q), "queue drain after weight upload failed");
}

// ---------------------------------------------------------------------------------------------------------------------
// Device scratch, RoPE tables and input streams for one max-limit reservation shared by Stage A and Stage B
// ---------------------------------------------------------------------------------------------------------------------
struct HostInputStorage {
    std::vector<uint16_t> vx, ax, v_context, a_context;
    std::vector<uint16_t> v_time, a_time, v_prompt, a_prompt, v_cross, a_cross, v_cross_gate, a_cross_gate;
};

void fill_host_inputs(const lx::Ltx25AvBlockConfig& cfg, int frames, int height, int width, int a_tokens,
                      int vc_tokens, int ac_tokens, uint64_t seed, HostInputStorage& s, lx::Ltx25AvBlockInputs& in) {
    cfg.validate();
    require(a_tokens > 0 && frames > 0 && height > 0 && width > 0 && vc_tokens > 0 && ac_tokens > 0,
            "fill_host_inputs requires positive token counts");
    const int ppf = height * width;
    const int v_tokens = frames * ppf;
    const int V = cfg.v_dim(), A = cfg.a_dim(), VC = cfg.v_context_dim, AC = cfg.a_context_dim;
    Prng rng(seed);
    rng.fill(s.vx, static_cast<size_t>(v_tokens) * V, 1.0f);
    rng.fill(s.ax, static_cast<size_t>(a_tokens) * A, 1.0f);
    rng.fill(s.v_context, static_cast<size_t>(vc_tokens) * VC, 1.0f);
    rng.fill(s.a_context, static_cast<size_t>(ac_tokens) * AC, 1.0f);
    rng.fill(s.v_time, static_cast<size_t>(frames) * 9 * V, 0.05f);
    rng.fill(s.a_time, static_cast<size_t>(a_tokens) * 9 * A, 0.05f);
    rng.fill(s.v_prompt, static_cast<size_t>(2) * VC, 0.05f);
    rng.fill(s.a_prompt, static_cast<size_t>(2) * AC, 0.05f);
    rng.fill(s.v_cross, static_cast<size_t>(frames) * 4 * V, 0.05f);
    rng.fill(s.a_cross, static_cast<size_t>(a_tokens) * 4 * A, 0.05f);
    rng.fill(s.v_cross_gate, static_cast<size_t>(frames) * V, 0.05f);
    rng.fill(s.a_cross_gate, static_cast<size_t>(a_tokens) * A, 0.05f);

    in = {};
    in.v_tokens = v_tokens;
    in.a_tokens = a_tokens;
    in.v_context_tokens = vc_tokens;
    in.a_context_tokens = ac_tokens;
    in.vx = s.vx.data();
    in.ax = s.ax.data();
    in.v_context = s.v_context.data();
    in.a_context = s.a_context.data();
    in.v_time = {s.v_time.data(), frames, ppf};
    in.a_time = {s.a_time.data(), a_tokens, 1};
    in.v_prompt = {s.v_prompt.data(), 1, vc_tokens};
    in.a_prompt = {s.a_prompt.data(), 1, ac_tokens};
    in.v_cross = {s.v_cross.data(), frames, ppf};
    in.a_cross = {s.a_cross.data(), a_tokens, 1};
    in.v_cross_gate = {s.v_cross_gate.data(), frames, ppf};
    in.a_cross_gate = {s.a_cross_gate.data(), a_tokens, 1};
    in.audio_to_video = true;
    in.video_to_audio = true;
    lx::check_ltx25_inputs(in);
}

struct BlockDeviceState {
    lx::Ltx25AvLimits limits{};
    lx::Ltx25AvScratch scratch{};
    lx::DevAlloc<uint16_t> scratch_mem, rope_mem;
    lx::Ltx25RopeViews rope{};

    lx::DevAlloc<uint16_t> vx_init, ax_init, vx, ax, v_context, a_context;
    lx::DevAlloc<uint16_t> v_time, a_time, v_prompt, a_prompt, v_cross, a_cross, v_cross_gate, a_cross_gate;

    lx::Ltx25Timestep v_time_h{}, a_time_h{}, v_prompt_h{}, a_prompt_h{}, v_cross_h{}, a_cross_h{}, v_cross_gate_h{}, a_cross_gate_h{};

    uint64_t rope_v_self_cap_ = 0, rope_v_cross_cap_ = 0, rope_a_self_cap_ = 0, rope_a_cross_cap_ = 0;
    int rope_v_dim_ = 0, rope_a_dim_ = 0;

    void allocate_all(sycl::queue& q, const lx::Ltx25AvBlockConfig& cfg, const lx::Ltx25AvLimits& lim) {
        limits = lim;
        lx::check_ltx25_limits(limits);
        rope_v_dim_ = cfg.v_dim();
        rope_a_dim_ = cfg.a_dim();
        const uint64_t scratch_elems = lx::plan_ltx25_scratch(cfg, limits, nullptr, scratch);
        lx::require_free_vram(q, scratch_elems * 2 + uint64_t{64} * 1024 * 1024, kVramReserveBytes);
        scratch_mem = lx::DevAlloc<uint16_t>(q, static_cast<size_t>(scratch_elems));
        lx::plan_ltx25_scratch(cfg, limits, scratch_mem.get(), scratch);

        const uint64_t vt = static_cast<uint64_t>(limits.v_tokens);
        const uint64_t at = static_cast<uint64_t>(limits.a_tokens);
        const uint64_t v_half = static_cast<uint64_t>(cfg.v_dim() / 2);
        const uint64_t a_half = static_cast<uint64_t>(cfg.a_dim() / 2);
        rope_v_self_cap_ = vt * v_half;
        rope_v_cross_cap_ = at ? vt * a_half : 0;
        rope_a_self_cap_ = at * a_half;
        rope_a_cross_cap_ = at * a_half;
        uint64_t rope_total = 0;
        const auto reserve_pair = [&](uint64_t elems) { rope_total += lx::ltx25_align32(elems) * 2; };
        reserve_pair(rope_v_self_cap_);
        if (at > 0) {
            reserve_pair(rope_v_cross_cap_);
            reserve_pair(rope_a_self_cap_);
            reserve_pair(rope_a_cross_cap_);
        }
        rope_mem = lx::DevAlloc<uint16_t>(q, static_cast<size_t>(rope_total));
        uint64_t off = 0;
        const auto place_pair = [&](lx::Ltx25RopeView& view, uint64_t elems) {
            view.cos = rope_mem.get() + off;
            off += lx::ltx25_align32(elems);
            view.sin = rope_mem.get() + off;
            off += lx::ltx25_align32(elems);
        };
        place_pair(rope.v_self, rope_v_self_cap_);
        if (at > 0) {
            place_pair(rope.v_cross, rope_v_cross_cap_);
            place_pair(rope.a_self, rope_a_self_cap_);
            place_pair(rope.a_cross, rope_a_cross_cap_);
        }
    }

    void upload_rope(sycl::queue& q, const lx::Ltx25RopeHost& r) {
        const lx::QueueDrain drain(q);
        const auto put = [&](const vid::RopeTable<uint16_t>& t, const lx::Ltx25RopeView& v, uint64_t cap, int dim) {
            require(t.tokens > 0 && t.half == dim / 2, "RoPE host table shape mismatch");
            const size_t expected = static_cast<size_t>(t.tokens) * static_cast<size_t>(t.half);
            require(t.cos.size() == expected && t.sin.size() == expected && expected <= cap,
                    "RoPE host table size mismatch or exceeds device slot capacity");
            lx::ScopedHostStage<uint16_t> stage(expected, {&q});
            std::copy(t.cos.begin(), t.cos.end(), stage.data());
            q.memcpy(const_cast<uint16_t*>(v.cos), stage.data(), expected * sizeof(uint16_t)).wait_and_throw();
            std::copy(t.sin.begin(), t.sin.end(), stage.data());
            q.memcpy(const_cast<uint16_t*>(v.sin), stage.data(), expected * sizeof(uint16_t)).wait_and_throw();
        };
        put(r.v_self, rope.v_self, rope_v_self_cap_, rope_v_dim_);
        if (limits.a_tokens > 0) {
            put(r.v_cross, rope.v_cross, rope_v_cross_cap_, rope_a_dim_);
            put(r.a_self, rope.a_self, rope_a_self_cap_, rope_a_dim_);
            put(r.a_cross, rope.a_cross, rope_a_cross_cap_, rope_a_dim_);
        }
        q.wait_and_throw();
    }

    void upload_inputs(sycl::queue& q, const lx::Ltx25AvBlockInputs& h, int V, int A, int VC, int AC) {
        const size_t v_tokens = static_cast<size_t>(h.v_tokens), a_tokens = static_cast<size_t>(h.a_tokens);
        const size_t vc_tokens = static_cast<size_t>(h.v_context_tokens), ac_tokens = static_cast<size_t>(h.a_context_tokens);
        auto vec_of = [](const uint16_t* p, size_t n) { return std::vector<uint16_t>(p, p + n); };
        vx_init = upload_u16(q, vec_of(h.vx, v_tokens * static_cast<size_t>(V)));
        vx = upload_u16(q, vec_of(h.vx, v_tokens * static_cast<size_t>(V)));
        v_context = upload_u16(q, vec_of(h.v_context, vc_tokens * static_cast<size_t>(VC)));
        v_time_h = h.v_time;
        v_time = upload_u16(q, vec_of(h.v_time.data, static_cast<size_t>(h.v_time.rows) * 9 * static_cast<size_t>(V)));
        v_prompt_h = h.v_prompt;
        v_prompt = upload_u16(q, vec_of(h.v_prompt.data, static_cast<size_t>(h.v_prompt.rows) * 2 * static_cast<size_t>(VC)));

        if (a_tokens > 0) {
            ax_init = upload_u16(q, vec_of(h.ax, a_tokens * static_cast<size_t>(A)));
            ax = upload_u16(q, vec_of(h.ax, a_tokens * static_cast<size_t>(A)));
            a_context = upload_u16(q, vec_of(h.a_context, ac_tokens * static_cast<size_t>(AC)));
            a_time_h = h.a_time;
            a_time = upload_u16(q, vec_of(h.a_time.data, static_cast<size_t>(h.a_time.rows) * 9 * static_cast<size_t>(A)));
            a_prompt_h = h.a_prompt;
            a_prompt = upload_u16(q, vec_of(h.a_prompt.data, static_cast<size_t>(h.a_prompt.rows) * 2 * static_cast<size_t>(AC)));
            v_cross_h = h.v_cross;
            v_cross = upload_u16(q, vec_of(h.v_cross.data, static_cast<size_t>(h.v_cross.rows) * 4 * static_cast<size_t>(V)));
            a_cross_h = h.a_cross;
            a_cross = upload_u16(q, vec_of(h.a_cross.data, static_cast<size_t>(h.a_cross.rows) * 4 * static_cast<size_t>(A)));
            v_cross_gate_h = h.v_cross_gate;
            v_cross_gate = upload_u16(q, vec_of(h.v_cross_gate.data, static_cast<size_t>(h.v_cross_gate.rows) * static_cast<size_t>(V)));
            a_cross_gate_h = h.a_cross_gate;
            a_cross_gate = upload_u16(q, vec_of(h.a_cross_gate.data, static_cast<size_t>(h.a_cross_gate.rows) * static_cast<size_t>(A)));
        }
        q.wait_and_throw();
    }

    lx::Ltx25AvBlockInputs make_dev_inputs(int v_tokens, int a_tokens, int vc_tokens, int ac_tokens) const {
        lx::Ltx25AvBlockInputs in{};
        in.v_tokens = v_tokens;
        in.a_tokens = a_tokens;
        in.v_context_tokens = vc_tokens;
        in.a_context_tokens = ac_tokens;
        in.vx = vx.get();
        in.ax = ax.get();
        in.v_context = v_context.get();
        in.a_context = a_context.get();
        in.v_time = {v_time.get(), v_time_h.rows, v_time_h.tokens_per_row};
        in.a_time = {a_time.get(), a_time_h.rows, a_time_h.tokens_per_row};
        in.v_prompt = {v_prompt.get(), v_prompt_h.rows, v_prompt_h.tokens_per_row};
        in.a_prompt = {a_prompt.get(), a_prompt_h.rows, a_prompt_h.tokens_per_row};
        in.v_cross = {v_cross.get(), v_cross_h.rows, v_cross_h.tokens_per_row};
        in.a_cross = {a_cross.get(), a_cross_h.rows, a_cross_h.tokens_per_row};
        in.v_cross_gate = {v_cross_gate.get(), v_cross_gate_h.rows, v_cross_gate_h.tokens_per_row};
        in.a_cross_gate = {a_cross_gate.get(), a_cross_gate_h.rows, a_cross_gate_h.tokens_per_row};
        in.audio_to_video = true;
        in.video_to_audio = true;
        return in;
    }

    void reset_streams(sycl::queue& q, size_t v_elems, size_t a_elems) {
        require(vx_init.size() == v_elems && vx.size() == v_elems, "reset_streams video element count mismatch");
        if (a_elems > 0) require(ax_init.size() == a_elems && ax.size() == a_elems, "reset_streams audio count mismatch");
        q.memcpy(vx.get(), vx_init.get(), v_elems * sizeof(uint16_t));
        if (a_elems > 0) q.memcpy(ax.get(), ax_init.get(), a_elems * sizeof(uint16_t));
        q.wait_and_throw();
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// One block profile: parity gates, production total_block_ms and per-op GPU-event bucket ms
// ---------------------------------------------------------------------------------------------------------------------
struct BlockProfileResult {
    std::string json;
    bool gates_ok = false;
    MsSummary prod_wall{};
    std::array<double, kNumBuckets> bucket_mean_ms{};
    double busy_mean_ms = 0.0, span_mean_ms = 0.0, gap_mean_ms = 0.0, prof_wall_mean_ms = 0.0;
    int proj_mult = 0;
};

BlockProfileResult profile_one_block(sycl::queue& q, const lx::Ltx25AvBlockConfig& cfg,
                                     const lx::Ltx25AvBlockWeights& w, const lx::Ltx25RopeHost& rope_host,
                                     const HostInputStorage& st, const lx::Ltx25AvBlockInputs& h_in,
                                     BlockDeviceState& env, const std::string& stage_label, int warmup, int reps,
                                     int proj_mult, int steps) {
    const int mv = h_in.v_tokens, ma = h_in.a_tokens;
    const size_t v_elems = st.vx.size(), a_elems = st.ax.size();
    require(h_in.v_tokens == mv && st.vx.size() == static_cast<size_t>(mv) * static_cast<size_t>(cfg.v_dim()),
            "profile_one_block stage input size mismatch");

    env.upload_rope(q, rope_host);
    env.upload_inputs(q, h_in, cfg.v_dim(), cfg.a_dim(), cfg.v_context_dim, cfg.a_context_dim);
    lx::Ltx25AvBlockInputs d_in = env.make_dev_inputs(mv, ma, h_in.v_context_tokens, h_in.a_context_tokens);
    lx::check_ltx25_inputs(d_in);

    // (1) Parity gate: tagged mirror vs production run_ltx25_av_block with Ltx25GpuOps, exact repeat across passes.
    lx::Ltx25GpuOps prod_ops{q};
    env.reset_streams(q, v_elems, a_elems);
    lx::run_ltx25_av_block(prod_ops, cfg, w, d_in, env.rope, env.scratch);
    q.wait_and_throw();
    const auto prod_v1 = download_u16(q, d_in.vx, v_elems);
    const auto prod_a1 = download_u16(q, d_in.ax, a_elems);

    env.reset_streams(q, v_elems, a_elems);
    lx::run_ltx25_av_block(prod_ops, cfg, w, d_in, env.rope, env.scratch);
    q.wait_and_throw();
    const auto prod_v2 = download_u16(q, d_in.vx, v_elems);
    const auto prod_a2 = download_u16(q, d_in.ax, a_elems);

    std::array<std::vector<sycl::event>, kNumBuckets> ev;
    for (auto& v : ev) v.reserve(160);

    env.reset_streams(q, v_elems, a_elems);
    run_block_profiled(q, ev, cfg, w, d_in, env.rope, env.scratch);
    q.wait_and_throw();
    const auto mir_v1 = download_u16(q, d_in.vx, v_elems);
    const auto mir_a1 = download_u16(q, d_in.ax, a_elems);

    const BitDiff dv = compare_bf16_bits(mir_v1, prod_v1);
    const BitDiff da = compare_bf16_bits(mir_a1, prod_a1);
    const bool mirror_bitwise = dv.bitwise_equal && da.bitwise_equal;
    const bool repeat_bitwise = (prod_v1 == prod_v2 && prod_a1 == prod_a2);

    // (2) Production block wall time (`total_block_ms`, Wave-54 comparable timing basis).
    for (int i = 0; i < warmup; ++i) {
        env.reset_streams(q, v_elems, a_elems);
        lx::run_ltx25_av_block(prod_ops, cfg, w, d_in, env.rope, env.scratch);
        q.wait_and_throw();
    }
    std::vector<double> prod_ms;
    prod_ms.reserve(static_cast<size_t>(reps));
    for (int r = 0; r < reps; ++r) {
        env.reset_streams(q, v_elems, a_elems);
        const auto t0 = std::chrono::steady_clock::now();
        lx::run_ltx25_av_block(prod_ops, cfg, w, d_in, env.rope, env.scratch);
        q.wait_and_throw();
        const auto t1 = std::chrono::steady_clock::now();
        prod_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    }
    const MsSummary prod_sum = summarize_ms(prod_ms);

    // (3) Per-op GPU-event bucket durations from run_block_profiled.
    const int prof_warm = std::max(2, std::min(warmup, 5));
    for (int i = 0; i < prof_warm; ++i) {
        env.reset_streams(q, v_elems, a_elems);
        for (auto& v : ev) v.clear();
        run_block_profiled(q, ev, cfg, w, d_in, env.rope, env.scratch);
        q.wait_and_throw();
    }

    std::array<double, kNumBuckets> bucket_total_ms{};
    std::vector<double> prof_wall_ms, span_ms_list, busy_ms_list;
    prof_wall_ms.reserve(static_cast<size_t>(reps));
    span_ms_list.reserve(static_cast<size_t>(reps));
    busy_ms_list.reserve(static_cast<size_t>(reps));
    std::array<size_t, kNumBuckets> bucket_counts{};
    size_t kernel_launches_per_block = 0;

    for (int r = 0; r < reps; ++r) {
        env.reset_streams(q, v_elems, a_elems);
        for (auto& v : ev) v.clear();
        const auto t0 = std::chrono::steady_clock::now();
        run_block_profiled(q, ev, cfg, w, d_in, env.rope, env.scratch);
        q.wait_and_throw();
        const auto t1 = std::chrono::steady_clock::now();
        prof_wall_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        uint64_t min_start = std::numeric_limits<uint64_t>::max(), max_end = 0;
        double rep_busy_ms = 0.0;
        for (size_t b = 0; b < kNumBuckets; ++b) {
            require(!ev[b].empty(), std::string("empty profiled bucket: ") + kBucketNames[b]);
            double b_ms = 0.0;
            for (const sycl::event& e : ev[b]) {
                const auto start = e.get_profiling_info<sycl::info::event_profiling::command_start>();
                const auto end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
                min_start = std::min(min_start, static_cast<uint64_t>(start));
                max_end = std::max(max_end, static_cast<uint64_t>(end));
                b_ms += static_cast<double>(end >= start ? end - start : 0) * 1e-6;
            }
            bucket_total_ms[b] += b_ms;
            rep_busy_ms += b_ms;
            if (r == 0) {
                bucket_counts[b] = ev[b].size();
                kernel_launches_per_block += ev[b].size();
            }
        }
        span_ms_list.push_back(static_cast<double>(max_end >= min_start ? max_end - min_start : 0) * 1e-6);
        busy_ms_list.push_back(rep_busy_ms);
    }
    q.wait_and_throw();
    const MsSummary prof_wall_sum = summarize_ms(prof_wall_ms);
    const MsSummary span_sum = summarize_ms(span_ms_list);
    const MsSummary busy_sum = summarize_ms(busy_ms_list);

    std::array<double, kNumBuckets> bucket_mean_ms{};
    bool all_buckets_positive = true;
    double bucket_sum_mean_ms = 0.0;
    for (size_t b = 0; b < kNumBuckets; ++b) {
        bucket_mean_ms[b] = bucket_total_ms[b] / static_cast<double>(reps);
        bucket_sum_mean_ms += bucket_mean_ms[b];
        if (!(bucket_mean_ms[b] > 0.0)) all_buckets_positive = false;
    }

    const auto count_nonfinite = [](const std::vector<uint16_t>& bits) {
        uint64_t n = 0;
        for (uint16_t b : bits) if ((b & 0x7F80u) == 0x7F80u) ++n;
        return n;
    };
    const uint64_t nonfinite = count_nonfinite(prod_v1) + count_nonfinite(prod_a1) + dv.nonfinite + da.nonfinite;
    const double gap_mean_ms = span_sum.mean_ms - busy_sum.mean_ms;
    const bool ok = mirror_bitwise && repeat_bitwise && nonfinite == 0 && all_buckets_positive &&
                    positive_finite(prod_sum.mean_ms) && positive_finite(busy_sum.mean_ms) &&
                    positive_finite(span_sum.mean_ms) && span_sum.mean_ms >= busy_sum.mean_ms - 0.05;

    const double mult = static_cast<double>(proj_mult);
    std::ostringstream os;
    os << std::setprecision(10)
       << "{\"stage\":" << json_escape(stage_label)
       << ",\"weight_layout\":" << json_escape(layout_name(w.layout))
       << ",\"v_tokens\":" << mv << ",\"audio_tokens\":" << ma
       << ",\"text_context_tokens\":" << h_in.v_context_tokens
       << ",\"tokens\":{\"v\":" << mv << ",\"a\":" << ma
       << ",\"v_context\":" << h_in.v_context_tokens << ",\"a_context\":" << h_in.a_context_tokens << '}'
       << ",\"warmup_reps\":" << warmup << ",\"timed_reps\":" << reps
       << ",\"ff_rows\":" << env.scratch.ff_rows
       << ",\"kernel_launches_per_block\":" << kernel_launches_per_block
       << ",\"bucket_ms_basis\":\"per_rep_sum_of_gpu_event(command_end-command_start)_ms_averaged_over_reps\""
       << ",\"total_block_ms_basis\":\"production_run_ltx25_av_block_host_wall_including_queue_wait_ms\""
       << ",\"projection_multiplier\":" << proj_mult
       << ",\"projection_formula\":\"per_block_mean_ms * " << kBlocksPerStep << " * " << steps << '"';

    os << ",\"bucket_ms\":{";
    for (size_t b = 0; b < kNumBuckets; ++b) {
        if (b) os << ',';
        os << json_escape(kBucketNames[b]) << ':' << bucket_mean_ms[b];
    }
    os << ",\"total_block_ms\":" << prod_sum.mean_ms << '}';

    os << ",\"bucket_counts\":{";
    for (size_t b = 0; b < kNumBuckets; ++b) {
        if (b) os << ',';
        os << json_escape(kBucketNames[b]) << ':' << bucket_counts[b];
    }
    os << '}';

    os << ",\"projected_ms\":{";
    for (size_t b = 0; b < kNumBuckets; ++b) {
        if (b) os << ',';
        os << json_escape(kBucketNames[b]) << ':' << (bucket_mean_ms[b] * mult);
    }
    os << ",\"total_block_ms\":" << (prod_sum.mean_ms * mult)
       << ",\"bucket_sum_ms\":" << (bucket_sum_mean_ms * mult)
       << ",\"kernel_busy_sum_ms\":" << (busy_sum.mean_ms * mult)
       << ",\"kernel_event_span_ms\":" << (span_sum.mean_ms * mult)
       << ",\"inter_kernel_gap_ms\":" << (gap_mean_ms * mult)
       << ",\"profiled_wall_ms\":" << (prof_wall_sum.mean_ms * mult)
       << '}';

    os << ",\"total_block_ms\":" << ms_summary_json(prod_sum)
       << ",\"profiled_wall_ms\":" << ms_summary_json(prof_wall_sum)
       << ",\"kernel_busy_sum_ms\":" << ms_summary_json(busy_sum)
       << ",\"kernel_event_span_ms\":" << ms_summary_json(span_sum)
       << ",\"inter_kernel_gap_ms_mean\":" << gap_mean_ms
       << ",\"bucket_sum_mean_ms\":" << bucket_sum_mean_ms
       << ",\"mirror_matches_production_bitwise\":" << (mirror_bitwise ? "true" : "false")
       << ",\"exact_repeat_bitwise\":" << (repeat_bitwise ? "true" : "false")
       << ",\"nan_inf_count\":" << nonfinite
       << ",\"mirror_vs_production_video_rel_l2\":" << dv.rel_l2
       << ",\"mirror_vs_production_audio_rel_l2\":" << da.rel_l2
       << ",\"outputs_sha256\":{\"video\":" << json_escape(sha256_hex(prod_v1.data(), prod_v1.size() * 2))
       << ",\"audio\":" << json_escape(sha256_hex(prod_a1.data(), prod_a1.size() * 2)) << '}'
       << ",\"pass\":" << (ok ? "true" : "false") << '}';

    BlockProfileResult res;
    res.json = os.str();
    res.gates_ok = ok;
    res.prod_wall = prod_sum;
    res.bucket_mean_ms = bucket_mean_ms;
    res.busy_mean_ms = busy_sum.mean_ms;
    res.span_mean_ms = span_sum.mean_ms;
    res.gap_mean_ms = gap_mean_ms;
    res.prof_wall_mean_ms = prof_wall_sum.mean_ms;
    res.proj_mult = proj_mult;
    return res;
}

void print_layout_delta_table(const BlockProfileResult& a_vnni, const BlockProfileResult& a_rm,
                              const BlockProfileResult& b_vnni, const BlockProfileResult& b_rm) {
    std::cout << "\n=== Vnni16 vs RowMajor per-bucket projected ms delta (RowMajor - Vnni16; <0 = RowMajor faster) ===\n";
    std::cout << std::left << std::setw(18) << "bucket"
              << std::right << std::fixed << std::setprecision(3)
              << std::setw(12) << "A_vnni_ms" << std::setw(12) << "A_rm_ms" << std::setw(12) << "A_delta_ms"
              << std::setw(12) << "B_vnni_ms" << std::setw(12) << "B_rm_ms" << std::setw(12) << "B_delta_ms"
              << "  B_prefers\n";
    const auto row = [&](const char* name, double av, double ar, double bv, double br) {
        const double da = ar - av, db = br - bv;
        std::cout << std::left << std::setw(18) << name
                  << std::right << std::fixed << std::setprecision(3)
                  << std::setw(12) << av << std::setw(12) << ar << std::setw(12) << da
                  << std::setw(12) << bv << std::setw(12) << br << std::setw(12) << db
                  << "  " << (std::abs(db) < 0.05 ? "tie" : (db < 0 ? "RowMajor" : "Vnni16")) << '\n';
    };
    for (size_t b = 0; b < kNumBuckets; ++b)
        row(kBucketNames[b], a_vnni.bucket_mean_ms[b] * a_vnni.proj_mult, a_rm.bucket_mean_ms[b] * a_rm.proj_mult,
            b_vnni.bucket_mean_ms[b] * b_vnni.proj_mult, b_rm.bucket_mean_ms[b] * b_rm.proj_mult);
    row("total_block_ms", a_vnni.prod_wall.mean_ms * a_vnni.proj_mult, a_rm.prod_wall.mean_ms * a_rm.proj_mult,
        b_vnni.prod_wall.mean_ms * b_vnni.proj_mult, b_rm.prod_wall.mean_ms * b_rm.proj_mult);
    std::cout << std::fixed << std::setprecision(4);
}

void print_stage_table(const std::string& title, const BlockProfileResult& r, int steps) {
    std::cout << "\n=== " << title << " (proj_mult = " << kBlocksPerStep << "*" << steps << " = " << r.proj_mult << ") ===\n";
    std::cout << std::left << std::setw(18) << "bucket"
              << std::right << std::fixed << std::setprecision(4)
              << std::setw(14) << "block_ms"
              << std::setw(16) << "projected_ms" << '\n';
    for (size_t b = 0; b < kNumBuckets; ++b) {
        std::cout << std::left << std::setw(18) << kBucketNames[b]
                  << std::right << std::fixed << std::setprecision(4)
                  << std::setw(14) << r.bucket_mean_ms[b]
                  << std::setw(16) << (r.bucket_mean_ms[b] * r.proj_mult) << '\n';
    }
    std::cout << std::left << std::setw(18) << "bucket_sum"
              << std::right << std::fixed << std::setprecision(4)
              << std::setw(14) << r.busy_mean_ms
              << std::setw(16) << (r.busy_mean_ms * r.proj_mult) << '\n';
    std::cout << std::left << std::setw(18) << "kernel_event_span"
              << std::right << std::fixed << std::setprecision(4)
              << std::setw(14) << r.span_mean_ms
              << std::setw(16) << (r.span_mean_ms * r.proj_mult) << '\n';
    std::cout << std::left << std::setw(18) << "total_block_ms"
              << std::right << std::fixed << std::setprecision(4)
              << std::setw(14) << r.prod_wall.mean_ms
              << std::setw(16) << (r.prod_wall.mean_ms * r.proj_mult) << '\n';
    std::cout << "total_block_ms median=" << r.prod_wall.median_ms
              << " min=" << r.prod_wall.min_ms << " max=" << r.prod_wall.max_ms
              << " profiled_wall_mean=" << r.prof_wall_mean_ms
              << " mirror_bitwise_and_pass=" << (r.gates_ok ? 1 : 0) << '\n';
}

// ---------------------------------------------------------------------------------------------------------------------
// Isolated ff_in / ff_out Vnni16 vs RowMajor GEMM benchmark with sycl::event GPU timestamps
// ---------------------------------------------------------------------------------------------------------------------
struct FfBenchResult {
    std::string json;
    bool ok = false;
    double ro_speedup = 0.0, vnni_tflops = 0.0, rm_tflops = 0.0, vnni_ms = 0.0, rm_ms = 0.0;
    int M = 0, N = 0, K = 0;
    std::string stage, op;
};

FfBenchResult bench_ff_layout(sycl::queue& q, const std::string& stage_label, const std::string& op_label,
                              const lx::Ltx25Linear& l_vnni, const lx::Ltx25Linear& l_rm, int M, int N, int K,
                              vid::Activation act, const uint16_t* d_a, int warmup, int reps) {
    require(M > 0 && N > 0 && K > 0, "bench_ff_layout non-positive dims");
    const auto layout_pair = std::array<vid::WeightLayout, 2>{vid::WeightLayout::Vnni16, vid::WeightLayout::RowMajor};
    lx::DevAlloc<uint16_t> d_out_v = alloc_u16(q, static_cast<size_t>(M) * N);
    lx::DevAlloc<uint16_t> d_out_r = alloc_u16(q, static_cast<size_t>(M) * N);

    std::array<MsSummary, 2> sums{};
    std::array<std::vector<uint16_t>, 2> out_bits;

    for (size_t idx = 0; idx < 2; ++idx) {
        const vid::WeightLayout layout = layout_pair[idx];
        const lx::Ltx25Linear& lin = (layout == vid::WeightLayout::Vnni16) ? l_vnni : l_rm;
        uint16_t* const d_out = (idx == 0) ? d_out_v.get() : d_out_r.get();
        const vid::Bf16Weights bw{lin.w, layout};
        const bool route_xmx = (vid::choose_gemm_route(reinterpret_cast<uintptr_t>(d_a), reinterpret_cast<uintptr_t>(lin.w),
                                                       reinterpret_cast<uintptr_t>(lin.b), reinterpret_cast<uintptr_t>(d_out),
                                                       layout, M, N, K) == vid::GemmRoute::Xmx);
        require(route_xmx, std::string("FF layout benchmark refused XMX route for ") + layout_name(layout));
        for (int i = 0; i < warmup; ++i)
            vid::launch_bf16_xmx_gemm<uint16_t>(q, d_a, bw, lin.b, d_out, M, N, K, act);
        q.wait_and_throw();

        std::vector<sycl::event> evs;
        evs.reserve(static_cast<size_t>(reps));
        for (int r = 0; r < reps; ++r)
            evs.push_back(vid::launch_bf16_xmx_gemm<uint16_t>(q, d_a, bw, lin.b, d_out, M, N, K, act));
        q.wait_and_throw();
        std::vector<double> gpu_ms;
        gpu_ms.reserve(static_cast<size_t>(reps));
        for (const sycl::event& e : evs) {
            const uint64_t ns = event_gpu_ns(e);
            require(ns > 0, "non-positive sycl::event GPU timestamp interval on FF GEMM");
            gpu_ms.push_back(static_cast<double>(ns) * 1e-6);
        }
        sums[idx] = summarize_ms(gpu_ms);
        out_bits[idx] = download_u16(q, d_out, static_cast<size_t>(M) * N);
    }

    const BitDiff bd = compare_bf16_bits(out_bits[0], out_bits[1]);
    const bool parity_ok = bd.nonfinite == 0 && bd.bitwise_equal &&
                           sums[0].median_ms > 0.0 && sums[1].median_ms > 0.0;
    const double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    const double tflops_v = sums[0].median_ms > 0.0 ? flops / (sums[0].median_ms * 1.0e9) : 0.0;
    const double tflops_r = sums[1].median_ms > 0.0 ? flops / (sums[1].median_ms * 1.0e9) : 0.0;
    const double ro_speedup = sums[0].median_ms / sums[1].median_ms;  // Vnni16 ms / RowMajor ms (>1 = RowMajor faster)

    std::ostringstream os;
    os << std::setprecision(10)
       << "{\"stage\":" << json_escape(stage_label) << ",\"op\":" << json_escape(op_label)
       << ",\"M\":" << M << ",\"N\":" << N << ",\"K\":" << K
       << ",\"act\":" << json_escape(act == vid::Activation::GeluTanh ? "GeluTanh" : "None")
       << ",\"bias_included\":" << (l_vnni.b ? "true" : "false")
       << ",\"gemm_route\":\"Xmx\",\"timing_basis\":\"sycl::event command_end-command_start GPU timestamps (burst-submitted, then queue wait)\""
       << ",\"warmup_reps\":" << warmup << ",\"timed_reps\":" << reps
       << ",\"vnni16\":{\"latency_ms\":" << ms_summary_json(sums[0]) << ",\"tflops_median\":" << tflops_v << '}'
       << ",\"rowmajor\":{\"latency_ms\":" << ms_summary_json(sums[1]) << ",\"tflops_median\":" << tflops_r << '}'
       << ",\"rowmajor_speedup_vs_vnni16\":" << ro_speedup
       << ",\"rowmajor_speedup_definition\":\"Vnni16 median GPU ms / RowMajor median GPU ms (>1 means RowMajor faster)\""
       << ",\"layouts_output_rel_l2\":" << bd.rel_l2 << ",\"layouts_output_max_abs\":" << bd.max_abs
       << ",\"layouts_output_bitwise_equal\":" << (bd.bitwise_equal ? "true" : "false")
       << ",\"nan_inf_count\":" << bd.nonfinite
       << ",\"pass\":" << (parity_ok ? "true" : "false") << '}';

    FfBenchResult res;
    res.json = os.str();
    res.ok = parity_ok;
    res.ro_speedup = ro_speedup;
    res.vnni_tflops = tflops_v;
    res.rm_tflops = tflops_r;
    res.vnni_ms = sums[0].median_ms;
    res.rm_ms = sums[1].median_ms;
    res.M = M;
    res.N = N;
    res.K = K;
    res.stage = stage_label;
    res.op = op_label;
    return res;
}

// ---------------------------------------------------------------------------------------------------------------------
// CLI
// ---------------------------------------------------------------------------------------------------------------------
struct CliConfig {
    bool help = false;
    int device = 4;
    std::string expect_bdf = "0000:a3:00.0";
    std::string json_out;
    uint64_t seed = 20261228ULL;
    int warmup = 10;
    int reps = 20;
    int ff_rows = 1216;   // matches live E2E Ltx25E2eDitLimits default (1216, unchunked Stage B); pass 1024 to probe chunked FF
};

long long parse_i64_strict(const std::string& s) {
    if (s.empty()) throw CliError("empty integer argument");
    long long v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v, 10);
    if (res.ec != std::errc() || res.ptr != s.data() + s.size()) throw CliError("invalid integer argument: " + s);
    return v;
}

uint64_t parse_u64_strict(const std::string& s) {
    if (s.empty() || s.front() == '-') throw CliError("invalid unsigned integer argument: " + s);
    uint64_t v = 0;
    const auto res = std::from_chars(s.data(), s.data() + s.size(), v, 10);
    if (res.ec != std::errc() || res.ptr != s.data() + s.size()) throw CliError("invalid unsigned integer argument: " + s);
    return v;
}

std::string usage_text() {
    return
        "Usage\n"
        "  test_ltx25_dit_prof_gpu [--device 4] [--expect-bdf 0000:a3:00.0] [--json out.json]\n"
        "                         [--seed N] [--warmup 10] [--reps 20] [--ff-rows 1024]\n"
        "Runs one synthetic PRNG-weight LTX 2.5 AV DiT block (Stage A 19x4x4=304v/151a, Stage B 19x8x8=1216v/151a,\n"
        "text context 1024) on Card 4 with per-op GPU-event buckets, projected 48*8 / 48*3 ms breakdowns, and\n"
        "ff_in (N=16384,K=4096) / ff_out (N=4096,K=16384) Vnni16 vs RowMajor sycl::event GPU-timestamp benchmarks.\n"
        "Exit codes: 0 pass, 2 CLI error, 3 BDF gate failure, 1 runtime/gate failure.\n";
}

CliConfig parse_and_validate_cli(int argc, char** argv) {
    CliConfig cfg;
    bool seen_device = false, seen_bdf = false, seen_json = false, seen_seed = false, seen_warmup = false;
    bool seen_reps = false, seen_ff_rows = false, seen_help = false;
    const std::string argv0 = (argc > 0 && argv && argv[0]) ? std::string(argv[0]) : std::string();

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) throw CliError(std::string("missing value after ") + flag);
            return std::string(argv[++i]);
        };
        if (a == "--help" || a == "-h") {
            if (seen_help) throw CliError("duplicate --help flag");
            seen_help = true;
            cfg.help = true;
        } else if (a == "--device") {
            if (seen_device) throw CliError("duplicate --device flag");
            seen_device = true;
            const long long v = parse_i64_strict(next("--device"));
            if (v < 0 || v > std::numeric_limits<int>::max()) throw CliError("--device out of range");
            cfg.device = static_cast<int>(v);
        } else if (a == "--expect-bdf") {
            if (seen_bdf) throw CliError("duplicate --expect-bdf flag");
            seen_bdf = true;
            cfg.expect_bdf = next("--expect-bdf");
        } else if (a == "--json") {
            if (seen_json) throw CliError("duplicate --json flag");
            seen_json = true;
            cfg.json_out = next("--json");
        } else if (a == "--seed") {
            if (seen_seed) throw CliError("duplicate --seed flag");
            seen_seed = true;
            cfg.seed = parse_u64_strict(next("--seed"));
        } else if (a == "--warmup") {
            if (seen_warmup) throw CliError("duplicate --warmup flag");
            seen_warmup = true;
            const long long v = parse_i64_strict(next("--warmup"));
            if (v < 1 || v > 100) throw CliError("--warmup must be in [1, 100]");
            cfg.warmup = static_cast<int>(v);
        } else if (a == "--reps") {
            if (seen_reps) throw CliError("duplicate --reps flag");
            seen_reps = true;
            const long long v = parse_i64_strict(next("--reps"));
            if (v < 5 || v > 200) throw CliError("--reps must be in [5, 200]");
            cfg.reps = static_cast<int>(v);
        } else if (a == "--ff-rows") {
            if (seen_ff_rows) throw CliError("duplicate --ff-rows flag");
            seen_ff_rows = true;
            const long long v = parse_i64_strict(next("--ff-rows"));
            if (v < 1 || v > 4096) throw CliError("--ff-rows must be in [1, 4096]");
            cfg.ff_rows = static_cast<int>(v);
        } else {
            throw CliError("unknown argument: " + a);
        }
    }
    if (cfg.help) return cfg;

    if (seen_json && cfg.json_out.empty()) throw CliError("--json path must not be empty");
    if (cfg.expect_bdf.empty()) throw CliError("--expect-bdf must not be empty");
    if (!is_strict_canonical_bdf(cfg.expect_bdf))
        throw BdfFail("--expect-bdf is not strict lowercase canonical dddd:bb:dd.f form: " + cfg.expect_bdf);

    if (!cfg.json_out.empty()) {
        if (is_safetensors_path(cfg.json_out)) throw CliError("--json must not target a .safetensors file");
        if (!argv0.empty() && paths_alias(cfg.json_out, argv0)) throw CliError("--json must not alias argv[0]");
    }
    return cfg;
}

// ---------------------------------------------------------------------------------------------------------------------
// GPU suite (context created only after strict BDF gate in main)
// ---------------------------------------------------------------------------------------------------------------------
int run_suite(const sycl::device& dev, int device_idx, const std::string& actual_bdf, const CliConfig& cli) {
    const RssSample rss_start = read_proc_status();
    const uint64_t free_before = free_vram_bytes(dev);
    require(free_before > 0, "device does not report positive free VRAM before suite");

    auto latch = std::make_shared<lx::AsyncErrorLatch>();
    const sycl::async_handler handler = lx::make_ltx25_async_handler(latch);

    lx::Ltx25AvBlockConfig cfg;   // default: v_dim=4096 (32x128), a_dim=2048 (32x64), ff_bias=false, audio_ff_bias=true
    cfg.validate();

    CheckLog logs;
    logs.add("bdf_matches_expected_canonical", is_strict_canonical_bdf(actual_bdf) && actual_bdf == cli.expect_bdf,
             "\"expected_bdf\":" + json_escape(cli.expect_bdf) + ",\"actual_bdf\":" + json_escape(actual_bdf));
    logs.add("kernel_budget_under_25", kPlannedKernelBudget < 25,
             "\"planned_kernel_budget\":" + std::to_string(kPlannedKernelBudget) + ",\"expected_instantiated_kernels\":18");

    std::string stage_a_json, stage_b_json;
    BlockProfileResult r_a_vnni, r_a_rm, r_b_vnni, r_b_rm;
    std::vector<FfBenchResult> ff_results;
    uint64_t free_during_weights = 0, free_after_teardown = 0;
    const uint64_t drain_failures_before = lx::g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
    size_t tensor_count = 0;
    uint64_t weight_device_bytes_per_layout = 0;
    bool all_block_gates_ok = true, all_ff_gates_ok = true;

    {
        sycl::context ctx(dev, handler);
        require(ctx.get_devices().size() == 1, "dedicated context must contain exactly one device");
        require(pci_bdf_of(ctx.get_devices().at(0)) == actual_bdf, "context device BDF mismatch");
        sycl::queue q(ctx, dev, handler, sycl::property_list{sycl::property::queue::in_order{},
                                                            sycl::property::queue::enable_profiling{}});
        require(q.is_in_order(), "queue must be in-order");
        require(pci_bdf_of(q.get_device()) == actual_bdf, "post-context queue BDF mismatch");
        lx::PostFreeDrain post_free;
        post_free.armed = true;

        {
            DeviceBlockWeights w_vnni, w_rm;
            upload_synthetic_block_weights_both(q, cfg, cli.seed ^ 0xD1F00D5A11ULL, w_vnni, w_rm);
            tensor_count = w_vnni.tensor_count;
            weight_device_bytes_per_layout = w_vnni.device_bytes;
            free_during_weights = free_vram_bytes(dev);

            // Max-limit state sized for Stage B video tokens (1216); Stage A (304) fits every slot. RoPE and inputs
            // are uploaded fresh per stage by profile_one_block so every stage's stream and table sizes are exact.
            BlockDeviceState env;
            env.allocate_all(q, cfg, lx::Ltx25AvLimits{1216, kAudioTokens, kContextTokens, kContextTokens, cli.ff_rows});

            const lx::Ltx25RopeHost rope_a = lx::build_ltx25_rope(cfg, 19, 4, 4, kAudioTokens, kFps);
            const lx::Ltx25RopeHost rope_b = lx::build_ltx25_rope(cfg, 19, 8, 8, kAudioTokens, kFps);

            HostInputStorage st_a, st_b;
            lx::Ltx25AvBlockInputs h_in_a{}, h_in_b{};
            fill_host_inputs(cfg, 19, 4, 4, kAudioTokens, kContextTokens, kContextTokens, cli.seed ^ 0xA001ULL, st_a, h_in_a);
            fill_host_inputs(cfg, 19, 8, 8, kAudioTokens, kContextTokens, kContextTokens, cli.seed ^ 0xB002ULL, st_b, h_in_b);
            require(h_in_a.v_tokens == 304 && h_in_b.v_tokens == 1216, "stage video token counts must be 304 and 1216");

            r_a_vnni = profile_one_block(q, cfg, w_vnni.w, rope_a, st_a, h_in_a, env, "stage_a", cli.warmup, cli.reps,
                                         kBlocksPerStep * kStageASteps, kStageASteps);
            r_a_rm = profile_one_block(q, cfg, w_rm.w, rope_a, st_a, h_in_a, env, "stage_a", cli.warmup, cli.reps,
                                       kBlocksPerStep * kStageASteps, kStageASteps);
            r_b_vnni = profile_one_block(q, cfg, w_vnni.w, rope_b, st_b, h_in_b, env, "stage_b", cli.warmup, cli.reps,
                                         kBlocksPerStep * kStageBSteps, kStageBSteps);
            r_b_rm = profile_one_block(q, cfg, w_rm.w, rope_b, st_b, h_in_b, env, "stage_b", cli.warmup, cli.reps,
                                       kBlocksPerStep * kStageBSteps, kStageBSteps);
            all_block_gates_ok = r_a_vnni.gates_ok && r_a_rm.gates_ok && r_b_vnni.gates_ok && r_b_rm.gates_ok;

            // Isolated ff_in (N=16384, K=4096) and ff_out (N=4096, K=16384) layout microbenchmarks, GPU timestamps.
            const int ff_reps = std::max(cli.reps, 30);
            for (const auto& s : {std::pair<const char*, int>{"stage_a", 304}, std::pair<const char*, int>{"stage_b", 1216}}) {
                Prng prng_in(cli.seed ^ (s.second == 304 ? 0xFF1A304ULL : 0xFF1B1216ULL));
                Prng prng_out(cli.seed ^ (s.second == 304 ? 0xFF2A304ULL : 0xFF2B1216ULL));
                std::vector<uint16_t> h_a_in, h_a_out;
                prng_in.fill(h_a_in, static_cast<size_t>(s.second) * 4096, 1.0f);
                prng_out.fill(h_a_out, static_cast<size_t>(s.second) * 16384, 0.5f);
                lx::DevAlloc<uint16_t> d_a_in = upload_u16(q, h_a_in);
                lx::DevAlloc<uint16_t> d_a_out = upload_u16(q, h_a_out);
                const lx::Ltx25Linear ff_in_vnni_bench{w_vnni.ff_in_vnni_bench.get(), w_vnni.w.ff_in.b};
                ff_results.push_back(bench_ff_layout(q, s.first, "ff_in", ff_in_vnni_bench, w_rm.w.ff_in,
                                                    s.second, 16384, 4096, vid::Activation::GeluTanh,
                                                    d_a_in.get(), cli.warmup, ff_reps));
                ff_results.push_back(bench_ff_layout(q, s.first, "ff_out", w_vnni.w.ff_out, w_rm.w.ff_out,
                                                    s.second, 4096, 16384, vid::Activation::None,
                                                    d_a_out.get(), cli.warmup, ff_reps));
            }
            for (const auto& f : ff_results) all_ff_gates_ok = all_ff_gates_ok && f.ok;
            q.wait_and_throw();
        } // all device allocations (weights, scratch, inputs, FF buffers) destroyed here

        require(lx::QueueDrain::drain(q), "queue drain after device allocations freed failed");
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
        require(lx::QueueDrain::drain(q), "queue drain after 20ms post-free pause failed");
    } // post_free (extra 20ms), queue and context destroyed

    free_after_teardown = free_vram_bytes(dev);
    const RssSample rss_end = read_proc_status();
    const uint64_t drain_failures_after = lx::g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);
    const uint64_t drain_fail_delta = drain_failures_after >= drain_failures_before
                                      ? drain_failures_after - drain_failures_before : 1;

    logs.add("all_84_synthetic_block_tensors_uploaded", tensor_count == 84 && weight_device_bytes_per_layout > (700ULL << 20),
             "\"tensor_count\":" + std::to_string(tensor_count) +
             ",\"device_weight_bytes_per_layout\":" + std::to_string(weight_device_bytes_per_layout));
    logs.add("block_profiles_and_mirror_bitwise_parity_all_pass", all_block_gates_ok);
    logs.add("ff_layout_gemm_bench_all_pass", all_ff_gates_ok && ff_results.size() == 4,
             "\"ff_bench_count\":" + std::to_string(ff_results.size()));
    logs.add("async_handler_zero_exceptions", !latch->has_error(),
             "\"async_error\":" + json_escape(latch->has_error() ? latch->error_message() : std::string("none")));
    logs.add("queue_drain_and_free_failures_zero_delta", drain_fail_delta == 0,
             "\"drain_or_free_failures_delta\":" + std::to_string(drain_fail_delta));
    logs.add("vmhwm_within_2_5gib_cap", rss_end.hwm_bytes > 0 && rss_end.hwm_bytes <= kHwmCapBytes &&
             rss_end.hwm_bytes >= rss_start.hwm_bytes,
             "\"vmhwm_bytes\":" + std::to_string(rss_end.hwm_bytes) + ",\"vmhwm_cap_bytes\":" + std::to_string(kHwmCapBytes));
    logs.add("vram_released_after_teardown",
             free_after_teardown > 0 && free_after_teardown + kVramSlabAllowanceBytes >= free_before,
             "\"free_before_bytes\":" + std::to_string(free_before) +
             ",\"free_after_teardown_bytes\":" + std::to_string(free_after_teardown));

    // Human-readable stdout tables (all 15 buckets + total_block_ms, Stage A and Stage B projections).
    print_stage_table("Stage A primary Vnni16 (304v = 19x4x4, 151a, 1024 txt)", r_a_vnni, kStageASteps);
    print_stage_table("Stage A RowMajor (304v, 151a, 1024 txt)", r_a_rm, kStageASteps);
    print_stage_table("Stage B primary Vnni16 (1216v = 19x8x8, 151a, 1024 txt; ff_in RowMajor per ltx25_ff_in_layout)", r_b_vnni, kStageBSteps);
    print_stage_table("Stage B RowMajor (1216v, 151a, 1024 txt; ff_in RowMajor per ltx25_ff_in_layout)", r_b_rm, kStageBSteps);
    print_layout_delta_table(r_a_vnni, r_a_rm, r_b_vnni, r_b_rm);

    std::cout << "\nFF GEMM layout microbenchmarks (sycl::event GPU timestamps, median ms / TFLOP/s):\n";
    std::cout << std::fixed << std::setprecision(4);
    for (const auto& f : ff_results) {
        std::cout << f.stage << " " << f.op << " M=" << f.M << " N=" << f.N << " K=" << f.K
                  << " Vnni16=" << f.vnni_ms << " ms (" << f.vnni_tflops << " TF/s)"
                  << " RowMajor=" << f.rm_ms << " ms (" << f.rm_tflops << " TF/s)"
                  << " RowMajor speedup vs Vnni16=" << f.ro_speedup << "x"
                  << " pass=" << (f.ok ? 1 : 0) << '\n';
    }

    std::string ff_json = "[";
    for (size_t i = 0; i < ff_results.size(); ++i) {
        if (i) ff_json += ',';
        ff_json += ff_results[i].json;
    }
    ff_json += ']';

    const auto stage_json = [](int steps, int frames, int h, int w, int mult, const BlockProfileResult& vnni,
                               const BlockProfileResult& rm) {
        std::ostringstream clean;
        clean << std::setprecision(10)
              << "{\"steps\":" << steps << ",\"blocks_per_step\":" << kBlocksPerStep << ",\"projection_mult\":" << mult
              << ",\"pixel_width\":256,\"pixel_height\":256,\"pixel_frames\":145,\"fps\":" << kFps
              << ",\"latent_grid\":[" << frames << ',' << h << ',' << w << ']'
              << ",\"video_tokens\":" << (frames * h * w) << ",\"audio_tokens\":" << kAudioTokens
              << ",\"text_context_tokens\":" << kContextTokens
              << ",\"primary_weight_layout\":\"Vnni16\""
              << ",\"primary\":" << vnni.json
              << ",\"vnni16\":" << vnni.json
              << ",\"rowmajor\":" << rm.json << '}';
        return clean.str();
    };

    stage_a_json = stage_json(kStageASteps, 19, 4, 4, kBlocksPerStep * kStageASteps, r_a_vnni, r_a_rm);
    stage_b_json = stage_json(kStageBSteps, 19, 8, 8, kBlocksPerStep * kStageBSteps, r_b_vnni, r_b_rm);

    const bool overall_ok = logs.all_ok() && all_block_gates_ok && all_ff_gates_ok;
    std::ostringstream os;
    os << std::setprecision(10)
       << "{\"ok\":" << (overall_ok ? "true" : "false")
       << ",\"mode\":\"ltx25_dit_block_prof_and_ff_layout_bench\""
       << ",\"device\":" << device_idx << ",\"bdf\":" << json_escape(actual_bdf)
       << ",\"pci_bdf\":" << json_escape(actual_bdf)
       << ",\"topology\":\"card" << device_idx << '_' << actual_bdf << '"'
       << ",\"weight_source\":\"high_entropy_prng_bf16_synthetic_zero_checkpoint\""
       << ",\"weights_checkpoint_used\":false"
       << ",\"environment_reads\":0"
       << ",\"custom_parallel_for_kernels_in_test_tu\":0"
       << ",\"planned_kernel_budget\":" << kPlannedKernelBudget << ",\"expected_instantiated_kernels\":18"
       << ",\"seed\":" << cli.seed << ",\"ff_rows\":" << cli.ff_rows
       << ",\"stage_a_steps\":" << kStageASteps << ",\"stage_b_steps\":" << kStageBSteps
       << ",\"blocks_per_step\":" << kBlocksPerStep
       << ",\"tensor_count\":" << tensor_count
       << ",\"device_weight_bytes_per_layout\":" << weight_device_bytes_per_layout
       << ",\"total_weight_device_bytes\":" << (weight_device_bytes_per_layout * 2)
       << ",\"config\":{\"v_heads\":" << cfg.v_heads << ",\"v_head_dim\":" << cfg.v_head_dim
       << ",\"v_dim\":" << cfg.v_dim() << ",\"a_heads\":" << cfg.a_heads << ",\"a_head_dim\":" << cfg.a_head_dim
       << ",\"a_dim\":" << cfg.a_dim() << ",\"v_context_dim\":" << cfg.v_context_dim
       << ",\"a_context_dim\":" << cfg.a_context_dim << ",\"v_ff\":" << cfg.v_ff() << ",\"a_ff\":" << cfg.a_ff()
       << ",\"ff_bias\":" << (cfg.ff_bias ? "true" : "false") << ",\"audio_ff_bias\":" << (cfg.audio_ff_bias ? "true" : "false")
       << '}'
       << ",\"bucket_definitions\":" << bucket_defs_json()
       << ",\"stage_a\":" << stage_a_json
       << ",\"stage_b\":" << stage_b_json
       << ",\"ff_gemm_layout_bench\":" << ff_json
       << ",\"memory\":{\"free_vram_before_bytes\":" << free_before
       << ",\"free_vram_during_weights_bytes\":" << free_during_weights
       << ",\"free_vram_after_teardown_bytes\":" << free_after_teardown
       << ",\"vmhwm_start_bytes\":" << rss_start.hwm_bytes << ",\"vmhwm_bytes\":" << rss_end.hwm_bytes
       << ",\"vmhwm_cap_bytes\":" << kHwmCapBytes << '}'
       << ",\"checks_pass\":" << logs.pass_count() << ",\"checks_fail\":" << logs.fail_count()
       << ",\"checks\":" << logs.to_json() << "}\n";

    if (!cli.json_out.empty()) write_json_atomic(cli.json_out, os.str());

    std::cout << "\nRESULT ok=" << (overall_ok ? 1 : 0)
              << " checks=" << logs.pass_count() << " pass / " << logs.fail_count() << " fail"
              << " total_block_ms StageA(Vnni16)=" << r_a_vnni.prod_wall.mean_ms
              << " (x384 = " << (r_a_vnni.prod_wall.mean_ms * kBlocksPerStep * kStageASteps) << " ms)"
              << " StageB(Vnni16)=" << r_b_vnni.prod_wall.mean_ms
              << " (x144 = " << (r_b_vnni.prod_wall.mean_ms * kBlocksPerStep * kStageBSteps) << " ms)"
              << " StageB(RowMajor)=" << r_b_rm.prod_wall.mean_ms
              << " (x144 = " << (r_b_rm.prod_wall.mean_ms * kBlocksPerStep * kStageBSteps) << " ms)"
              << " VmHWM_MiB=" << (static_cast<double>(rss_end.hwm_bytes) / (1024.0 * 1024.0))
              << " TOTAL_NEW_GPU_FAULTS_checked_by_external_journal_runner=1\n";
    return overall_ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
    std::string json_out;
    const std::string argv0 = (argc > 0 && argv && argv[0]) ? std::string(argv[0]) : std::string();
    bool safe_to_write_failure = false;
    try {
        CliConfig cli = parse_and_validate_cli(argc, argv);
        if (cli.help) {
            std::cout << usage_text();
            return 0;
        }
        json_out = cli.json_out;
        // Failure JSON is enabled ONLY after full CLI structural, BDF-format and suffix/alias validation passed.
        safe_to_write_failure = !json_out.empty();

        // Strict canonical PCI BDF gate BEFORE any sycl::context / queue / USM allocation.
        if (!is_strict_canonical_bdf(cli.expect_bdf))
            throw BdfFail("expected PCI BDF is not strict lowercase canonical: " + cli.expect_bdf);
        const auto gpus = enum_gpus();
        if (gpus.empty()) throw BdfFail("no SYCL GPU devices found");
        if (cli.device < 0 || cli.device >= static_cast<int>(gpus.size()))
            throw BdfFail("device index out of range before allocation: " + std::to_string(cli.device));
        const sycl::device dev = gpus[static_cast<size_t>(cli.device)];
        const std::string actual_bdf = pci_bdf_of(dev);
        if (actual_bdf.size() != 12 || actual_bdf != cli.expect_bdf || !is_strict_canonical_bdf(actual_bdf)) {
            throw BdfFail("fail-closed PCI BDF mismatch BEFORE allocation: device_index=" +
                          std::to_string(cli.device) + " actual=" + actual_bdf + " expected=" + cli.expect_bdf);
        }

        return run_suite(dev, cli.device, actual_bdf, cli);
    } catch (const CliError& e) {
        std::cerr << "test_ltx25_dit_prof_gpu CLI FAIL (exit 2): " << e.what() << '\n';
        return 2;
    } catch (const BdfFail& e) {
        std::cerr << "test_ltx25_dit_prof_gpu BDF FAIL (exit 3): " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, argv0, e.what());
        return 3;
    } catch (const std::exception& e) {
        std::cerr << "test_ltx25_dit_prof_gpu FAIL (exit 1): " << e.what() << '\n';
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, argv0, e.what());
        return 1;
    } catch (...) {
        std::cerr << "test_ltx25_dit_prof_gpu unknown failure (exit 1)\n";
        if (safe_to_write_failure) write_failure_json_noexcept(json_out, argv0, "unknown non-std exception");
        return 1;
    }
}
