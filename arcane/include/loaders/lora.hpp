// SPDX-License-Identifier: MIT-0
#pragma once
// loaders/lora.hpp — GGUF LoRA adapters (--lora <path>[:scale]).
//   Host part (plain C++20, no SYCL): LoraSpec, parse_lora_spec() and LoraAdapterSet, which reads and checks the files.
//   Device part (SYCL translation units only): LoraRuntime, which adds the low-rank deltas
//       y[r, j] += eff_scale * sum_k (sum_i x[r, i] * A[k, i]) * B[j, k]
//   behind a base projection, in FP32. The arithmetic of a row does not depend on M or on the other rows, so plain decode,
//   prefill chunks and speculative verify add the same bits.
// LoraRuntime::apply() requires exclusive serial submission on the initialization queue: every launch shares one scratch
// buffer, and only that queue orders them and is drained before the device memory is freed.
// Include it only from the translation units that use it, never from a header that every model family shares.

// gguf.hpp pulls in SYCL unless it is told not to. A plain host compiler reads the host-only half.
#if !defined(SYCL_LANGUAGE_VERSION) && !defined(B70_SHARED_HOST_ONLY) && !defined(B70_GGUF_METADATA_ONLY)
#define B70_SHARED_HOST_ONLY
#include "gguf.hpp"
#undef B70_SHARED_HOST_ONLY
#else
#include "gguf.hpp"
#endif

#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <utility>
#include <vector>
#include <stdlib.h>   // unsetenv (POSIX) / _putenv_s (Windows CRT)

// The CLI compiles with B70_GGUF_METADATA_ONLY: it must not instantiate or even see a device kernel.
#if defined(SYCL_LANGUAGE_VERSION) && !defined(B70_SHARED_HOST_ONLY) && !defined(B70_GGUF_METADATA_ONLY)
#define B70_LORA_HAS_RUNTIME 1
#include <algorithm>
#include <cstdio>
#include <list>
#include <memory>
#include <type_traits>
#include <sycl/sycl.hpp>
#include "../runtime/dma_quarantine.hpp"
#endif

namespace b70::lora {

struct LoraSpec {
    std::string path;
    float scale = 1.0f;
};

// "<path>" or "<path>:<scale>". Only a ':' behind the last '/' and '\\' separates a scale, so directory names and drive
// letters may hold one. Returns "" or the reason; out is set only on success.
inline std::string parse_lora_spec(std::string_view arg, LoraSpec& out) {
    if (arg.empty()) return "empty LoRA path";
    const size_t slash = arg.find_last_of("/\\");
    const size_t colon = arg.rfind(':');
    std::string_view path = arg;
    float scale = 1.0f;
    if (colon != std::string_view::npos && (slash == std::string_view::npos || colon > slash)) {
        path = arg.substr(0, colon);
        std::string_view text = arg.substr(colon + 1);
        const std::string shown(text);
        if (text.empty()) return "missing LoRA scale after ':' in '" + std::string(arg) + "'";
        if (text.size() > 1 && text[0] == '+' && text[1] != '-' && text[1] != '+') text.remove_prefix(1);
        const auto [end, ec] = std::from_chars(text.data(), text.data() + text.size(), scale);
        if (ec != std::errc{} || end != text.data() + text.size())
            return "invalid LoRA scale '" + shown + "' in '" + std::string(arg) + "'";
        if (!std::isfinite(scale)) return "LoRA scale '" + shown + "' is not finite in '" + std::string(arg) + "'";
    }
    if (path.empty()) return "empty LoRA path in '" + std::string(arg) + "'";
    out.path.assign(path);
    out.scale = scale;
    return {};
}

// "<path>:<scale>" with a scale that reads back to the same float: parse_lora_spec() accepts it for every path.
inline std::string format_lora_spec(const LoraSpec& s) {
    char buf[32];
    const auto [end, ec] = std::to_chars(buf, buf + sizeof(buf), s.scale);
    return s.path + ":" + (ec == std::errc{} ? std::string(buf, end) : std::string("nan"));
}

// The private handoff from the CLI to the model factory, like the --vision path: one format_lora_spec() per line. Not a
// user setting: the CLI clears an inherited value. The graph clears it once the adapters are in place; the CLI takes a value
// that is still set after the load as a model pack that does not know --lora.
inline constexpr char kSpecsEnv[] = "B70_QWEN35_LORA";
inline void clear_specs_env() noexcept {
#ifdef _WIN32
    (void)::_putenv_s(kSpecsEnv, "");
#else
    (void)::unsetenv(kSpecsEnv);
#endif
}
// Returns "" or the reason; no variable means no adapters.
inline std::string specs_from_env(std::vector<LoraSpec>& out) {
    const char* env = std::getenv(kSpecsEnv);
    std::string_view text = env ? env : "";
    std::vector<LoraSpec> specs;
    while (!text.empty()) {
        const size_t nl = text.find('\n');
        if (std::string err = parse_lora_spec(text.substr(0, nl), specs.emplace_back()); !err.empty())
            return std::string(kSpecsEnv) + ": " + err;
        text = nl == std::string_view::npos ? std::string_view() : text.substr(nl + 1);
    }
    out = std::move(specs);
    return {};
}

struct LoraTensorHost {
    std::string name;          // base tensor name, e.g. "blk.0.attn_qkv.weight"
    uint32_t in_dim = 0;
    uint32_t out_dim = 0;
    uint32_t rank = 0;
    float eff_scale = 0.0f;    // user scale * (alpha / rank); the user scale alone when the adapter says alpha = 0
    std::vector<float> a;      // row-major [rank, in_dim]  (GGML dims [in_dim, rank])
    std::vector<float> b;      // row-major [out_dim, rank] (GGML dims [rank, out_dim])
};

namespace detail {

inline float half_to_float(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu;
    if (exp == 0) {   // zero and subnormals: man * 2^-24 is exact
        const float v = static_cast<float>(man) * 0x1p-24f;
        return sign ? -v : v;
    }
    const uint32_t bits = exp == 31 ? (sign | 0x7f800000u | (man << 13)) : (sign | ((exp + 112u) << 23) | (man << 13));
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}
inline float bfloat16_to_float(uint16_t h) noexcept {
    const uint32_t bits = uint32_t(h) << 16;
    float f;
    std::memcpy(&f, &bits, sizeof(f));
    return f;
}

// The F32 / F16 / BF16 values of a tensor as floats. The source may be unaligned. Returns "" or the reason.
inline std::string read_floats(const TensorInfo& t, std::vector<float>& out) {
    const size_t elem = t.type == GGML_F32 ? 4 : (t.type == GGML_F16 || t.type == GGML_BF16) ? 2 : 0;
    if (elem == 0)
        return "tensor " + t.name + " has unsupported type " + ggml_type_name(t.type) + " (" + std::to_string(t.type) +
               "); expected F32, F16 or BF16";
    size_t n = 1;
    for (uint64_t d : t.ne) {
        if (d == 0 || d > std::numeric_limits<size_t>::max() / sizeof(float) / n)
            return "tensor " + t.name + " has invalid dimensions";
        n *= static_cast<size_t>(d);
    }
    if (!t.host_ptr || t.nbytes != n * elem)
        return "tensor " + t.name + " holds " + std::to_string(t.nbytes) + " bytes, expected " + std::to_string(n * elem);
    out.resize(n);
    if (elem == 4) {
        std::memcpy(out.data(), t.host_ptr, n * elem);
        return {};
    }
    for (size_t i = 0; i < n; ++i) {
        uint16_t h;
        std::memcpy(&h, t.host_ptr + i * elem, elem);
        out[i] = t.type == GGML_F16 ? half_to_float(h) : bfloat16_to_float(h);
    }
    return {};
}

// GGUF wire types of the fields an adapter is checked for.
enum : uint32_t { KV_UINT32 = 4, KV_F32 = 6, KV_BOOL = 7, KV_STRING = 8, KV_ARRAY = 9, KV_F64 = 12 };

// The wire type of every metadata field. GGUFFile::meta_* leave out the fields no model needs (string and float arrays, long
// arrays and strings), and an adapter field that was left out must not pass for a missing one. Throws on a duplicate field.
inline std::unordered_map<std::string, uint32_t> field_types(const MappedFile& f) {
    size_t pos = 8;   // magic, version
    const auto skip = [&](uint64_t n) {
        if (pos > f.size || n > f.size - pos) throw std::runtime_error("GGUF metadata truncated");
        pos += static_cast<size_t>(n);
    };
    const auto pod = [&]<typename T>(T v) {
        const size_t at = pos;
        skip(sizeof(T));
        std::memcpy(&v, f.data + at, sizeof(T));
        return v;
    };
    const auto skip_values = [&](uint32_t type, uint64_t n) {
        static constexpr uint8_t SIZE[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        if (type == KV_STRING) {
            for (; n > 0; --n) skip(pod(uint64_t{}));
            return;
        }
        if (type >= sizeof(SIZE) || SIZE[type] == 0) throw std::runtime_error("unknown GGUF metadata type");
        if (n > f.size / SIZE[type]) throw std::runtime_error("GGUF metadata truncated");
        skip(n * SIZE[type]);
    };
    skip(sizeof(uint64_t));   // tensor count
    std::unordered_map<std::string, uint32_t> types;
    for (uint64_t n = pod(uint64_t{}); n > 0; --n) {
        const uint64_t len = pod(uint64_t{});
        const size_t at = pos;
        skip(len);
        std::string key(reinterpret_cast<const char*>(f.data + at), static_cast<size_t>(len));
        const uint32_t type = pod(uint32_t{});
        if (type == KV_ARRAY) {
            const uint32_t elem = pod(uint32_t{});
            skip_values(elem, pod(uint64_t{}));
        } else {
            skip_values(type, 1);
        }
        if (!types.emplace(key, type).second) throw std::runtime_error("duplicate GGUF field: " + key);
    }
    return types;
}

// One adapter file, its tensors in name order. Returns "" or the reason (without the path).
inline std::string read_adapter(const LoraSpec& spec, std::string_view expected_arch, std::vector<LoraTensorHost>& out,
                                std::string& arch) {
    if (!std::isfinite(spec.scale)) return "the scale is not finite";
    // SingleFileOnly: an adapter has no model hyper-parameters, and no split shards.
    const GGUFFile g(spec.path, GGUFFile::SingleFileOnly{});
    const auto types = field_types(g.file);
    const auto text = [&](const char* key) {
        const auto it = g.meta_s.find(key);
        return it == g.meta_s.end() ? std::string() : it->second;
    };
    // alpha is a float field, as in llama.cpp. Any other type is an error, never "no alpha".
    // Keep F64 precision through eff_scale computation so small nonzero F64 alphas don't underflow to the 0 sentinel.
    const auto read_alpha = [&](const std::string& key, std::optional<double>& alpha) -> std::string {
        const auto it = types.find(key);
        if (it == types.end()) return {};
        if (it->second != KV_F32 && it->second != KV_F64)
            return "metadata field " + key + " has GGUF type " + std::to_string(it->second) + ", expected a float";
        alpha = g.meta_f.at(key);
        return {};
    };
    if (const auto it = types.find("general.alignment"); it != types.end() && it->second != KV_UINT32)
        return "general.alignment has GGUF type " + std::to_string(it->second) + ", expected UINT32";
    if (const auto v = text("general.type"); v != "adapter")
        return "general.type is '" + v + "', expected 'adapter'";
    if (const auto v = text("adapter.type"); v != "lora")
        return "adapter.type is '" + v + "', expected 'lora'";
    arch = text("general.architecture");
    if (const auto it = types.find("general.architecture"); it != types.end() && it->second != KV_STRING)
        return "general.architecture is not a string";
    if (!expected_arch.empty() && arch.empty())
        return "the adapter has no general.architecture, the model is '" + std::string(expected_arch) + "'";
    if (!expected_arch.empty() && arch != expected_arch)
        return "the adapter is for architecture '" + arch + "', the model is '" + std::string(expected_arch) + "'";
    if (types.count("adapter.alora.invocation_tokens"))
        return "activated LoRA (adapter.alora.invocation_tokens) is not supported";
    if (const auto it = types.find("split.count"); it != types.end()) {
        const auto n = g.meta_i.find("split.count");
        if (n == g.meta_i.end() || it->second == KV_BOOL) return "split.count is not an integer";
        if (n->second < 0 || n->second > 1) return "split adapters are not supported, merge the files first";
    }

    struct Parts {
        const TensorInfo *a = nullptr, *b = nullptr, *alpha = nullptr;
    };
    std::map<std::string, Parts> parts;
    for (const auto& [name, t] : g.tensors) {   // GGUFFile has refused duplicate names
        const size_t dot = name.rfind('.');
        const std::string_view suffix = dot == std::string::npos ? std::string_view() : std::string_view(name).substr(dot);
        const TensorInfo* Parts::*slot = nullptr;
        if (suffix == ".lora_a") slot = &Parts::a;
        else if (suffix == ".lora_b") slot = &Parts::b;
        else if (suffix == ".alpha") slot = &Parts::alpha;
        else return "unexpected tensor '" + name + "' (only <base>.lora_a, <base>.lora_b and <base>.alpha)";
        if (dot == 0) return "tensor '" + name + "' has an empty base name";
        parts[name.substr(0, dot)].*slot = &t;
    }
    if (parts.empty()) return "the adapter has no tensors";

    std::optional<double> file_alpha;
    if (std::string err = read_alpha("adapter.lora.alpha", file_alpha); !err.empty()) return err;
    out.reserve(out.size() + parts.size());
    for (const auto& [base, p] : parts) {
        if (!p.a || !p.b)
            return (p.a ? base + ".lora_a has no matching .lora_b" : p.b ? base + ".lora_b has no matching .lora_a"
                                                                        : base + ".alpha has no LoRA tensors");
        for (const TensorInfo* t : {p.a, p.b}) {
            if (t->n_dims != 2)
                return "tensor " + t->name + " has " + std::to_string(t->n_dims) + " dimensions, expected 2";
            for (int d = 0; d < 2; ++d)
                if (t->ne[d] == 0 || t->ne[d] > uint64_t(std::numeric_limits<int32_t>::max()))
                    return "tensor " + t->name + " has invalid dimensions";
        }
        if (p.a->ne[1] != p.b->ne[0])
            return "rank mismatch for " + base + ": lora_a has " + std::to_string(p.a->ne[1]) + ", lora_b has " +
                   std::to_string(p.b->ne[0]);
        LoraTensorHost t;
        t.name = base;
        t.in_dim = static_cast<uint32_t>(p.a->ne[0]);
        t.rank = static_cast<uint32_t>(p.a->ne[1]);
        t.out_dim = static_cast<uint32_t>(p.b->ne[1]);

        // The tensor, then the tensor's own field, then the file's. Without any, alpha is the rank.
        std::optional<double> alpha = file_alpha;
        if (std::string err = read_alpha(base + ".alpha", alpha); !err.empty()) return err;
        if (p.alpha) {
            std::vector<float> v;
            if (std::string err = read_floats(*p.alpha, v); !err.empty()) return err;
            if (v.size() != 1) return "tensor " + p.alpha->name + " is not a scalar";
            alpha = static_cast<double>(v[0]);
        }
        const double al = alpha.value_or(static_cast<double>(t.rank));
        if (!std::isfinite(al)) return "alpha is not finite for " + base;
        // alpha = 0 means unscaled, as in llama.cpp (llama_adapter_lora_weight::get_scale).
        const double eff_d = al == 0.0 ? static_cast<double>(spec.scale)
                                       : static_cast<double>(spec.scale) * (al / static_cast<double>(t.rank));
        t.eff_scale = static_cast<float>(eff_d);
        if (!std::isfinite(eff_d) || !std::isfinite(t.eff_scale))
            return "the effective scale is not finite for " + base;

        if (std::string err = read_floats(*p.a, t.a); !err.empty()) return err;
        if (std::string err = read_floats(*p.b, t.b); !err.empty()) return err;
        for (const auto& [v, ti] : {std::pair{&t.a, p.a}, std::pair{&t.b, p.b}})
            for (size_t i = 0; i < v->size(); ++i)
                if (!std::isfinite((*v)[i]))
                    return "tensor " + ti->name + " has a value that is not finite (element " + std::to_string(i) + ")";
        out.push_back(std::move(t));
    }
    return {};
}

} // namespace detail

struct LoraAdapterSet {
    std::vector<LoraTensorHost> tensors;   // every adapter's tensors, in the order of the specs
    std::vector<std::string> archs;        // general.architecture of each adapter ("" when the file has none)

    // Replaces the set. Adapters may share base tensors: their deltas add up. Returns "" or the reason; on an error the
    // set keeps what it held.
    std::string load(const std::vector<LoraSpec>& specs, std::string_view expected_arch = {}) {
        std::vector<LoraTensorHost> t;
        std::vector<std::string> archs_in;
        for (const auto& spec : specs) {
            std::string arch, err;
            try {
                err = detail::read_adapter(spec, expected_arch, t, arch);
            } catch (const std::bad_alloc&) {
                throw;   // the host is out of memory: not the file's fault
            } catch (const std::exception& e) {
                err = e.what();
            }
            if (!err.empty()) return "LoRA adapter " + spec.path + ": " + err;
            archs_in.push_back(std::move(arch));
        }
        tensors = std::move(t);
        archs = std::move(archs_in);
        return {};
    }
};

// What LoraRuntime::init() puts on the device, worked out on the host: an adapter that does not fit is refused, and its size
// is known, before any device allocation.
struct LoraPlan {
    // Bounds that keep every launch range inside int.
    static constexpr int MAX_ROWS = 4096, MAX_RANK = 4096, MAX_DIM = 1 << 20;
    static constexpr int RANK_STEP = 4;    // A is padded to whole groups of this many ranks (DownKernel::RANKS)
    static constexpr int SUM_ROWS = 64;    // rows of the FP32 sum behind a half output of stacked adapters

    struct Slot {
        std::string name;
        int in_dim = 0, out_dim = 0;
        int entries = 0;                   // stacked adapters without the scale-0 ones: with 0, nothing is ever launched
    };
    std::vector<Slot> slots;               // one per base tensor, in the order of first appearance = LoraRuntime slot ids
    std::unordered_map<std::string, int> index;
    int max_m = 1;                         // rows per launch
    size_t scratch_floats = 0;             // [max_m, largest padded rank]
    size_t sum_floats = 0;                 // [min(max_m, SUM_ROWS), widest stacked out_dim], 0 when nothing is stacked
    size_t stage_floats = 0;               // the largest single upload
    size_t device_bytes = 0;               // everything together

    int find(std::string_view name) const {
        const auto it = index.find(std::string(name));
        return it == index.end() ? -1 : it->second;
    }
    static constexpr int round_up(int v, int step) noexcept { return (v + step - 1) / step * step; }
};

// Throws std::invalid_argument when the set cannot be used.
inline LoraPlan plan_adapters(const LoraAdapterSet& set, int max_m = 512) {
    LoraPlan p;
    p.max_m = max_m < 1 ? 1 : max_m > LoraPlan::MAX_ROWS ? LoraPlan::MAX_ROWS : max_m;
    size_t floats = 0, max_rank = 0, stacked_out = 0;
    for (const auto& t : set.tensors) {
        if (t.name.empty()) throw std::invalid_argument("LoRA: a tensor has no name");
        if (t.in_dim == 0 || t.in_dim > uint32_t(LoraPlan::MAX_DIM) || t.out_dim == 0 ||
            t.out_dim > uint32_t(LoraPlan::MAX_DIM) || t.rank == 0 || t.rank > uint32_t(LoraPlan::MAX_RANK))
            throw std::invalid_argument("LoRA: unsupported dimensions for " + t.name + " (in " + std::to_string(t.in_dim) +
                                        ", out " + std::to_string(t.out_dim) + ", rank " + std::to_string(t.rank) + ")");
        const size_t in = t.in_dim, out = t.out_dim, rank = t.rank;
        if (t.a.size() != rank * in || t.b.size() != out * rank)
            throw std::invalid_argument("LoRA: wrong matrix size for " + t.name);
        if (!std::isfinite(t.eff_scale)) throw std::invalid_argument("LoRA: the scale is not finite for " + t.name);

        const auto [it, added] = p.index.try_emplace(t.name, static_cast<int>(p.slots.size()));
        if (added) p.slots.push_back({t.name, int(t.in_dim), int(t.out_dim), 0});
        LoraPlan::Slot& s = p.slots[static_cast<size_t>(it->second)];
        if (s.in_dim != int(t.in_dim) || s.out_dim != int(t.out_dim))
            throw std::invalid_argument("LoRA: stacked adapters disagree on the shape of " + t.name);
        if (t.eff_scale == 0.0f) continue;

        const size_t padded = static_cast<size_t>(LoraPlan::round_up(int(t.rank), LoraPlan::RANK_STEP));
        floats += padded * in + rank * out;
        max_rank = padded > max_rank ? padded : max_rank;
        for (const size_t n : {padded * in, rank * out}) p.stage_floats = n > p.stage_floats ? n : p.stage_floats;
        if (++s.entries > 1 && out > stacked_out) stacked_out = out;
    }
    p.scratch_floats = size_t(p.max_m) * max_rank;
    p.sum_floats = size_t(p.max_m < LoraPlan::SUM_ROWS ? p.max_m : LoraPlan::SUM_ROWS) * stacked_out;
    p.device_bytes = (floats + p.scratch_floats + p.sum_floats) * sizeof(float);
    return p;
}

#ifdef B70_LORA_HAS_RUNTIME

namespace detail {

struct KernelProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

// h[r, k] = sum_i x[r, i] * A[k, i]. One work-group per row and four ranks: each work-item sums every WG-th column, then
// the sub-groups, then the work-group, in an order that only WG fixes.
template <typename X>
struct DownKernel : KernelProps {
    static constexpr int WG = 256, SG = 16, RANKS = 4;
    const X* x;
    const float* a;      // [rank rounded up to RANKS, in_dim], zero rows at the end
    float* h;            // [rows, rank rounded up to RANKS]
    size_t x_stride;
    int in_dim, h_stride;
    sycl::local_accessor<sycl::float4, 1> part;   // one per sub-group

    DownKernel(const X* x_, const float* a_, float* h_, size_t xs, int in, int hs, sycl::local_accessor<sycl::float4, 1> p)
        : x(x_), a(a_), h(h_), x_stride(xs), in_dim(in), h_stride(hs), part(p) {}

    void operator()(sycl::nd_item<2> it) const {
        const size_t r = it.get_group(0), k = it.get_group(1) * size_t(RANKS);
        const int lid = static_cast<int>(it.get_local_id(1));
        const X* xr = x + r * x_stride;
        const float* a0 = a + k * size_t(in_dim);
        const float* a1 = a0 + in_dim;
        const float* a2 = a1 + in_dim;
        const float* a3 = a2 + in_dim;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int i = lid; i < in_dim; i += WG) {
            const float v = static_cast<float>(xr[i]);
            s0 = sycl::fma(v, a0[i], s0);
            s1 = sycl::fma(v, a1[i], s1);
            s2 = sycl::fma(v, a2[i], s2);
            s3 = sycl::fma(v, a3[i], s3);
        }
        const auto sg = it.get_sub_group();
        s0 = sycl::reduce_over_group(sg, s0, sycl::plus<float>());
        s1 = sycl::reduce_over_group(sg, s1, sycl::plus<float>());
        s2 = sycl::reduce_over_group(sg, s2, sycl::plus<float>());
        s3 = sycl::reduce_over_group(sg, s3, sycl::plus<float>());
        if (sg.get_local_linear_id() == 0) part[sg.get_group_linear_id()] = sycl::float4(s0, s1, s2, s3);
        sycl::group_barrier(it.get_group());
        if (lid == 0) {
            sycl::float4 t = part[0];
            for (int g = 1; g < WG / SG; ++g) t += part[g];
            float* out = h + r * size_t(h_stride) + k;
            out[0] = t.x();
            out[1] = t.y();
            out[2] = t.z();
            out[3] = t.w();
        }
    }
};

// y[r, j] += scale * sum_k h[r, k] * B[j, k]. A work-item owns one column of up to four rows, which share the reads of B.
template <typename Y>
struct UpKernel : KernelProps {
    static constexpr int WG = 64, ROWS = 4;
    const float* h;
    const float* bt;     // B transposed: [rank, out_dim]
    Y* y;
    size_t y_stride;
    int rows, out_dim, rank, h_stride;
    float scale;

    UpKernel(const float* h_, const float* bt_, Y* y_, size_t ys, int m, int out, int rk, int hs, float s)
        : h(h_), bt(bt_), y(y_), y_stride(ys), rows(m), out_dim(out), rank(rk), h_stride(hs), scale(s) {}

    void add(Y* p, float s) const { *p = static_cast<Y>(static_cast<float>(*p) + scale * s); }

    void operator()(sycl::nd_item<2> it) const {
        const int j = static_cast<int>(it.get_global_id(1));
        if (j >= out_dim) return;
        // Behind the last row: read the last row again (written by DownKernel) and store nothing.
        const int r0 = static_cast<int>(it.get_group(0)) * ROWS, last = rows - 1;
        const float* h0 = h + size_t(r0) * size_t(h_stride);
        const float* h1 = h + size_t(sycl::min(r0 + 1, last)) * size_t(h_stride);
        const float* h2 = h + size_t(sycl::min(r0 + 2, last)) * size_t(h_stride);
        const float* h3 = h + size_t(sycl::min(r0 + 3, last)) * size_t(h_stride);
        const float* b = bt + j;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        for (int k = 0; k < rank; ++k) {
            const float w = b[size_t(k) * size_t(out_dim)];
            s0 = sycl::fma(h0[k], w, s0);
            s1 = sycl::fma(h1[k], w, s1);
            s2 = sycl::fma(h2[k], w, s2);
            s3 = sycl::fma(h3[k], w, s3);
        }
        Y* p = y + size_t(r0) * y_stride + size_t(j);
        add(p, s0);
        if (r0 + 1 < rows) add(p + y_stride, s1);
        if (r0 + 2 < rows) add(p + 2 * y_stride, s2);
        if (r0 + 3 < rows) add(p + 3 * y_stride, s3);
    }
};

// y[r, j] = half(y[r, j] + sum[r, j]): the one rounding of a half output behind stacked adapters.
struct SumToHalfKernel : KernelProps {
    static constexpr int WG = 64;
    const float* sum;    // [rows, out_dim]
    sycl::half* y;
    size_t y_stride;
    int out_dim;

    SumToHalfKernel(const float* s, sycl::half* y_, size_t ys, int out) : sum(s), y(y_), y_stride(ys), out_dim(out) {}

    void operator()(sycl::nd_item<2> it) const {
        const size_t r = it.get_global_id(0), j = it.get_global_id(1);
        if (j >= size_t(out_dim)) return;
        sycl::half* p = y + r * y_stride + j;
        *p = static_cast<sycl::half>(static_cast<float>(*p) + sum[r * size_t(out_dim) + j]);
    }
};

} // namespace detail

// The adapters on one device. Entries of the same base tensor share a slot and are added one after the other; into a half
// output their FP32 sum is added, so the result is rounded once.
//
// apply() requires exclusive serial submission on the initialization queue: it throws std::invalid_argument for any other
// queue, and two threads must never be inside it at the same time. All launches share the scratch rows h_ and sum_, which
// only the order of that one queue protects, and release() drains only that queue before it frees the memory.
// On an in-order queue apply() returns without waiting; on an out-of-order queue it waits for all prior work and its own.
//
// Device memory is freed only after the queue has drained. When that fails, or a free fails, the pointers go to
// b70::dma::DmaQuarantine::global() for the rest of the process, like those of DeviceContext::release_allocs_safe().
class LoraRuntime {
public:
    using ProfHook = sycl::event (*)(sycl::event);

    LoraRuntime() = default;
    LoraRuntime(const LoraRuntime&) = delete;
    LoraRuntime& operator=(const LoraRuntime&) = delete;
    LoraRuntime(LoraRuntime&& o) noexcept { swap(o); }
    LoraRuntime& operator=(LoraRuntime&& o) noexcept {
        if (this != &o) {
            release();
            swap(o);
        }
        return *this;
    }
    ~LoraRuntime() { release(); }

    // Replaces the adapters. An adapter that cannot be used is std::invalid_argument, thrown before anything is allocated.
    // Returns "" or why the device failed (out of memory, a failed copy). After any error the runtime is empty.
    std::string init(sycl::queue& q, const LoraAdapterSet& set, int max_m = 512) {
        release();
        const LoraPlan plan = plan_adapters(set, max_m);
        if (plan.slots.empty()) return {};
        std::string err;
        try {
            init_q_.emplace(q);
            quarantine_ctx_id_ = ::b70::dma::next_context_id();
            err = upload(set, plan);
        } catch (const std::exception& e) {
            err = std::string("LoRA: ") + e.what();
        }
        if (!err.empty()) release();
        return err;
    }

    void release() noexcept {
        if (init_q_ && !allocs_.empty()) {
            const auto res = ::b70::dma::release_device_allocs_safe(
                allocs_, spare_nodes_, quarantine_ctx_id_, dma_completion_unknown_,
                [&] {
                    // After a drain has failed once, a later wait that returns proves nothing.
                    if (dma_completion_unknown_) throw std::runtime_error("LoRA: DMA completion unknown");
                    init_q_->wait();
                },
                [&](void* p) { sycl::free(p, *init_q_); }, ::b70::dma::DmaQuarantine::global(), /*retire_on_fail=*/true);
            if (const size_t kept = res.quarantined_now + res.lost_on_oom; kept > 0)
                std::fprintf(stderr, "[arcane] LoRA WARN: %s; keeping %zu device allocation(s) until the process exits\n",
                             res.synced ? "sycl::free failed" : "queue wait failed during teardown", kept);
        }
        allocs_.clear();
        spare_nodes_.clear();
        slots_.clear();
        names_.clear();
        index_.clear();
        h_ = nullptr;
        sum_ = nullptr;
        max_m_ = 1;
        bytes_ = 0;
        dma_completion_unknown_ = false;
        init_q_.reset();
    }

    bool active() const noexcept { return !slots_.empty(); }
    int find_tensor(std::string_view base_name) const {
        const auto it = index_.find(std::string(base_name));
        return it == index_.end() ? -1 : it->second;
    }
    bool has_tensor(std::string_view base_name) const { return find_tensor(base_name) >= 0; }
    size_t slot_count() const noexcept { return slots_.size(); }
    const std::vector<std::string>& slot_names() const noexcept { return names_; }
    int in_dim(int slot_id) const { return slot(slot_id).in_dim; }
    int out_dim(int slot_id) const { return slot(slot_id).out_dim; }
    // False: every entry has scale 0, and apply() launches nothing.
    bool has_nonzero(int slot_id) const { return !slot(slot_id).entries.empty(); }
    size_t device_bytes() const noexcept { return bytes_; }
    void set_prof_hook(ProfHook hook) noexcept { prof_ = hook; }

    void mark_claimed(int slot_id) {
        (void)slot(slot_id);
        slots_[static_cast<size_t>(slot_id)].claimed = true;
    }
    std::vector<std::string> unclaimed_names() const {
        std::vector<std::string> out;
        for (size_t i = 0; i < slots_.size(); ++i)
            if (!slots_[i].claimed) out.push_back(names_[i]);
        return out;
    }

    // y[r * y_stride + y_col_offset + j] += delta[r, j] for M rows. A stride of 0 means packed rows. slot_id < 0 (no such
    // tensor) is a no-op. x and y must not overlap.
    template <typename X, typename Y>
    void apply(sycl::queue& q, int slot_id, const X* x, Y* y, int M, int x_stride = 0, int y_stride = 0,
               int y_col_offset = 0) const {
        static_assert(std::is_same_v<X, float> || std::is_same_v<X, sycl::half>, "LoRA input must be float or half");
        static_assert(std::is_same_v<Y, float> || std::is_same_v<Y, sycl::half>, "LoRA output must be float or half");
        if (slot_id < 0) return;
        const Slot& s = slot(slot_id);
        if (!init_q_ || q != *init_q_)
            throw std::invalid_argument("LoRA: apply() on another queue than init() for " + names_[static_cast<size_t>(slot_id)]);
        if (M <= 0 || s.entries.empty()) return;
        const int64_t xs = x_stride ? x_stride : s.in_dim, ys = y_stride ? y_stride : s.out_dim;
        if (!x || !y) throw std::invalid_argument("LoRA: null buffer for " + names_[static_cast<size_t>(slot_id)]);
        if (xs < 0 || ys < 0 || y_col_offset < 0 ||
            (M > 1 && (xs < s.in_dim || ys < int64_t(y_col_offset) + s.out_dim)))
            throw std::invalid_argument("LoRA: rows overlap for " + names_[static_cast<size_t>(slot_id)]);

        const bool ordered = q.is_in_order();
        if (!ordered) q.wait_and_throw();
        const auto emit = [&](sycl::event ev) {
            if (prof_) prof_(ev);
            if (!ordered) q.wait_and_throw();
        };
        // One entry on `rows` rows: h_ = x * A^T, then out += scale * h_ * B^T.
        const auto add_entry = [&]<typename O>(const Entry& e, const X* xr, O* out, size_t out_stride, int rows) {
            const int h_stride = LoraPlan::round_up(e.rank, LoraPlan::RANK_STEP);
            emit(q.submit([&](sycl::handler& h) {
                using K = detail::DownKernel<X>;
                static_assert(K::RANKS == LoraPlan::RANK_STEP);
                sycl::local_accessor<sycl::float4, 1> part(K::WG / K::SG, h);
                h.parallel_for(sycl::nd_range<2>({size_t(rows), size_t(h_stride / K::RANKS) * K::WG}, {1, size_t(K::WG)}),
                               K(xr, e.a, h_, size_t(xs), s.in_dim, h_stride, part));
            }));
            using K = detail::UpKernel<O>;
            emit(q.parallel_for(sycl::nd_range<2>({size_t((rows + K::ROWS - 1) / K::ROWS),
                                                   size_t(LoraPlan::round_up(s.out_dim, K::WG))}, {1, size_t(K::WG)}),
                                K(h_, e.bt, out, out_stride, rows, s.out_dim, e.rank, h_stride, e.scale)));
        };
        const auto x_row = [&](int r) { return x + size_t(r) * size_t(xs); };
        const auto y_row = [&](int r) { return y + size_t(r) * size_t(ys) + size_t(y_col_offset); };

        if constexpr (std::is_same_v<Y, sycl::half>) {
            if (s.entries.size() > 1) {
                // Adding entry by entry would round to half every time: +d and -d would not cancel.
                using K = detail::SumToHalfKernel;
                const int step = std::min(max_m_, LoraPlan::SUM_ROWS);
                for (int row0 = 0; row0 < M; row0 += step) {
                    const int rows = std::min(step, M - row0);
                    emit(q.memset(sum_, 0, size_t(rows) * size_t(s.out_dim) * sizeof(float)));
                    for (const Entry& e : s.entries) add_entry(e, x_row(row0), sum_, size_t(s.out_dim), rows);
                    emit(q.parallel_for(sycl::nd_range<2>({size_t(rows), size_t(LoraPlan::round_up(s.out_dim, K::WG))},
                                                          {1, size_t(K::WG)}),
                                        K(sum_, y_row(row0), size_t(ys), s.out_dim)));
                }
                return;
            }
        }
        for (const Entry& e : s.entries)
            for (int row0 = 0; row0 < M; row0 += max_m_)
                add_entry(e, x_row(row0), y_row(row0), size_t(ys), std::min(max_m_, M - row0));
    }

    template <typename X, typename Y>
    void apply_by_name(sycl::queue& q, std::string_view base_name, const X* x, Y* y, int M, int x_stride = 0,
                       int y_stride = 0, int y_col_offset = 0) const {
        apply(q, find_tensor(base_name), x, y, M, x_stride, y_stride, y_col_offset);
    }

private:
    struct Entry {
        const float* a = nullptr;    // [round_up(rank, 4), in_dim]
        const float* bt = nullptr;   // [rank, out_dim]
        int rank = 0;
        float scale = 0.0f;
    };
    struct Slot {
        int in_dim = 0, out_dim = 0;
        bool claimed = false;
        std::vector<Entry> entries;   // without the scale-0 ones
    };

    // The queue of init(), empty while there are no adapters: a plain sycl::queue member would open the default device.
    std::optional<sycl::queue> init_q_;
    std::vector<void*> allocs_;
    std::list<::b70::dma::QuarantineEntry> spare_nodes_;   // one per allocation, so that quarantining never allocates
    uint64_t quarantine_ctx_id_ = ::b70::dma::kAnyHostContextId;
    bool dma_completion_unknown_ = false;
    std::vector<Slot> slots_;
    std::vector<std::string> names_;
    std::unordered_map<std::string, int> index_;
    float* h_ = nullptr;             // [max_m_, largest padded rank] scratch between the two kernels
    float* sum_ = nullptr;           // [min(max_m_, SUM_ROWS), widest stacked out_dim], null when nothing is stacked
    int max_m_ = 1;
    size_t bytes_ = 0;
    ProfHook prof_ = nullptr;

    void swap(LoraRuntime& o) noexcept {
        std::swap(init_q_, o.init_q_);
        std::swap(allocs_, o.allocs_);
        std::swap(spare_nodes_, o.spare_nodes_);
        std::swap(quarantine_ctx_id_, o.quarantine_ctx_id_);
        std::swap(dma_completion_unknown_, o.dma_completion_unknown_);
        std::swap(slots_, o.slots_);
        std::swap(names_, o.names_);
        std::swap(index_, o.index_);
        std::swap(h_, o.h_);
        std::swap(sum_, o.sum_);
        std::swap(max_m_, o.max_m_);
        std::swap(bytes_, o.bytes_);
        std::swap(prof_, o.prof_);
    }

    const Slot& slot(int id) const {
        if (id < 0 || static_cast<size_t>(id) >= slots_.size())
            throw std::out_of_range("LoRA: no slot " + std::to_string(id));
        return slots_[static_cast<size_t>(id)];
    }

    // nullptr when the device is out of memory.
    float* alloc(size_t count) {
        ::b70::dma::reserve_alloc_tracking_slots(allocs_, spare_nodes_);
        float* p = sycl::malloc_device<float>(count, *init_q_);
        if (!p) return nullptr;
        allocs_.push_back(p);
        bytes_ += count * sizeof(float);
        return p;
    }

    std::string upload(const LoraAdapterSet& set, const LoraPlan& plan) {
        sycl::queue& q = *init_q_;
        max_m_ = plan.max_m;
        index_ = plan.index;
        for (const auto& s : plan.slots) {
            names_.push_back(s.name);
            slots_.push_back({s.in_dim, s.out_dim, false, {}});
        }
        if (plan.stage_floats == 0) return {};   // every scale is 0

        // The staging memory has an owner that can outlive this call: when a copy fails and the queue does not drain, the
        // device may still be reading it. Its quarantine ticket is allocated before the first copy.
        const auto stage = std::make_shared<std::vector<float>>(plan.stage_floats);
        auto ticket = ::b70::dma::DmaQuarantine::prepare_host_owner(stage, quarantine_ctx_id_);
        float* host = stage->data();
        try {
            for (const auto& t : set.tensors) {
                if (t.eff_scale == 0.0f) continue;   // the slot can be claimed, but nothing is ever launched for it
                const size_t in = t.in_dim, out = t.out_dim, rank = t.rank;
                const size_t a_floats = size_t(LoraPlan::round_up(int(t.rank), LoraPlan::RANK_STEP)) * in;
                float* a = alloc(a_floats);
                float* bt = a ? alloc(rank * out) : nullptr;
                if (!bt) return "LoRA: out of device memory for " + t.name;
                std::fill(std::copy(t.a.begin(), t.a.end(), host), host + a_floats, 0.0f);
                q.memcpy(a, host, a_floats * sizeof(float)).wait_and_throw();
                for (size_t j = 0; j < out; ++j)
                    for (size_t k = 0; k < rank; ++k) host[k * out + j] = t.b[j * rank + k];
                q.memcpy(bt, host, rank * out * sizeof(float)).wait_and_throw();
                slots_[static_cast<size_t>(index_.at(t.name))].entries.push_back({a, bt, int(t.rank), t.eff_scale});
            }
        } catch (...) {
            try {
                q.wait();
            } catch (...) {
                dma_completion_unknown_ = true;   // release() quarantines the device side
                ::b70::dma::DmaQuarantine::global().commit_host_owner_noexcept(ticket);
                std::fprintf(stderr, "[arcane] LoRA WARN: queue wait failed during the upload; keeping the staging memory\n");
            }
            throw;
        }
        h_ = alloc(plan.scratch_floats);
        if (!h_) return "LoRA: out of device memory for the scratch rows";
        if (plan.sum_floats > 0) {
            sum_ = alloc(plan.sum_floats);
            if (!sum_) return "LoRA: out of device memory for the stacked rows";
        }
        return {};
    }
};

#endif // B70_LORA_HAS_RUNTIME

} // namespace b70::lora
