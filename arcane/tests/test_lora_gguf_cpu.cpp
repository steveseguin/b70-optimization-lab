// Pure host C++20 unit tests for GGUF LoRA spec parsing and adapter loading.
// Build and run (one command line):
//   g++ -O2 -std=c++20 -Wall -Wextra -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders
//       arcane/tests/test_lora_gguf_cpu.cpp -o /tmp/test_lora_gguf_cpu && /tmp/test_lora_gguf_cpu

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY
#endif
#ifndef B70_GGUF_METADATA_ONLY
#define B70_GGUF_METADATA_ONLY
#endif
#include "lora.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_WIN32)
#include <process.h>
static int test_pid() { return _getpid(); }
#else
#include <unistd.h>
static int test_pid() { return static_cast<int>(getpid()); }
#endif

namespace {

int g_checks = 0;

void check_impl(bool cond, const char* expr, int line) {
    ++g_checks;
    if (!cond) {
        throw std::runtime_error(std::string("CHECK failed at line ") + std::to_string(line) + ": " + expr);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

struct TempDir {
    std::filesystem::path path;
    TempDir() {
        path = std::filesystem::temp_directory_path() /
               ("arcane_lora_gguf_test_" + std::to_string(test_pid()));
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
        std::filesystem::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

template <typename T>
void append_pod(std::vector<uint8_t>& buf, const T& val) {
    const auto* p = reinterpret_cast<const uint8_t*>(&val);
    buf.insert(buf.end(), p, p + sizeof(T));
}

void append_str(std::vector<uint8_t>& buf, const std::string& s) {
    append_pod<uint64_t>(buf, static_cast<uint64_t>(s.size()));
    buf.insert(buf.end(), s.begin(), s.end());
}

// Exact IEEE-754 binary32 -> binary16 (round-to-nearest-even) and back.
uint16_t f32_to_f16_bits(float value) {
    uint32_t x = 0;
    std::memcpy(&x, &value, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp = (x >> 23) & 0xFFu;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp == 0xFFu) return static_cast<uint16_t>(sign | 0x7C00u);
    const int new_exp = static_cast<int>(exp) - 127 + 15;
    if (new_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (new_exp <= 0) {
        if (new_exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x800000u;
        const int shift = 14 - new_exp;
        uint32_t hm = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (hm & 1u))) ++hm;
        return static_cast<uint16_t>(sign | hm);
    }
    uint32_t half = sign | (static_cast<uint32_t>(new_exp) << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (half & 1u))) ++half;
    return static_cast<uint16_t>(half);
}

float f16_bits_to_f32(uint16_t h) {
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x3FFu;
    float val = 0.0f;
    if (exp == 0) {
        val = std::ldexp(static_cast<float>(mant), -24);
    } else if (exp == 31) {
        val = mant ? std::numeric_limits<float>::quiet_NaN()
                   : std::numeric_limits<float>::infinity();
    } else {
        val = std::ldexp(static_cast<float>(1024u + mant), static_cast<int>(exp) - 25);
    }
    return (h & 0x8000u) ? -val : val;
}

uint16_t f32_to_bf16_bits(float value) {
    uint32_t u = 0;
    std::memcpy(&u, &value, sizeof(u));
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float bf16_bits_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

// GGML tensor types and GGUF metadata value types (canonical GGUF v3 IDs).
constexpr uint32_t TYPE_F32 = 0;
constexpr uint32_t TYPE_F16 = 1;
constexpr uint32_t TYPE_Q4_0 = 2;
constexpr uint32_t TYPE_BF16 = 30;

constexpr uint32_t KV_UINT32 = 4;
constexpr uint32_t KV_FLOAT32 = 6;
constexpr uint32_t KV_STRING = 8;
constexpr uint32_t KV_ARRAY = 9;
constexpr uint32_t KV_FLOAT64 = 12;

struct KvBuilder {
    std::vector<uint8_t> body;
    uint64_t count = 0;

    void put_str(const std::string& key, const std::string& val) {
        append_str(body, key);
        append_pod<uint32_t>(body, KV_STRING);
        append_str(body, val);
        ++count;
    }
    void put_f32(const std::string& key, float val) {
        append_str(body, key);
        append_pod<uint32_t>(body, KV_FLOAT32);
        append_pod<float>(body, val);
        ++count;
    }
    void put_u32(const std::string& key, uint32_t val) {
        append_str(body, key);
        append_pod<uint32_t>(body, KV_UINT32);
        append_pod<uint32_t>(body, val);
        ++count;
    }
    void put_f64(const std::string& key, double val) {
        append_str(body, key);
        append_pod<uint32_t>(body, KV_FLOAT64);
        append_pod<double>(body, val);
        ++count;
    }
    template <typename T>
    void put_array(const std::string& key, uint32_t elem_type, const std::vector<T>& vals) {
        append_str(body, key);
        append_pod<uint32_t>(body, KV_ARRAY);
        append_pod<uint32_t>(body, elem_type);
        append_pod<uint64_t>(body, vals.size());
        for (const T& v : vals) {
            if constexpr (std::is_same_v<T, std::string>) append_str(body, v);
            else append_pod<T>(body, v);
        }
        ++count;
    }
};

struct TensorDef {
    std::string name;
    std::vector<uint64_t> ne; // GGUF dimensions: ne[0] is contiguous/fastest
    uint32_t type = TYPE_F32;
    std::vector<uint8_t> data;

    uint64_t numel() const {
        uint64_t n = 1;
        for (uint64_t d : ne) n *= d;
        return n;
    }
};

std::vector<uint8_t> encode_floats(const std::vector<float>& vals, uint32_t type) {
    std::vector<uint8_t> out;
    if (type == TYPE_F32) {
        out.reserve(vals.size() * sizeof(float));
        for (float v : vals) append_pod<float>(out, v);
    } else if (type == TYPE_F16 || type == TYPE_BF16) {
        out.reserve(vals.size() * sizeof(uint16_t));
        for (float v : vals) {
            const uint16_t bits = (type == TYPE_F16) ? f32_to_f16_bits(v) : f32_to_bf16_bits(v);
            append_pod<uint16_t>(out, bits);
        }
    } else {
        throw std::runtime_error("encode_floats only handles F32/F16/BF16");
    }
    return out;
}

TensorDef make_float_tensor(const std::string& name, std::vector<uint64_t> ne, uint32_t type,
                            const std::vector<float>& vals) {
    TensorDef t;
    t.name = name;
    t.ne = std::move(ne);
    t.type = type;
    uint64_t n = 1;
    for (uint64_t d : t.ne) n *= d;
    if (type == TYPE_Q4_0) {
        // Plausible Q4_0 payload (18-byte blocks of 32 values) with arbitrary bytes.
        t.data.assign(((n + 31) / 32) * 18, 0x3C);
    } else {
        CHECK(vals.size() == n);
        t.data = encode_floats(vals, type);
    }
    return t;
}

std::vector<float> pattern_vals(size_t n, float amp, float phase) {
    std::vector<float> out(n);
    for (size_t i = 0; i < n; ++i) {
        const int r = static_cast<int>((i * 73 + 19) % 211) - 105; // -105..105, non-symmetric
        out[i] = amp * (static_cast<float>(r) / 105.0f + 0.001f * phase);
    }
    return out;
}

void add_lora_pair(std::vector<TensorDef>& tensors, const std::string& base,
                   uint64_t in_dim, uint64_t out_dim, uint64_t rank,
                   uint32_t type = TYPE_F32, float phase = 0.0f) {
    const std::vector<float> a = pattern_vals(static_cast<size_t>(rank * in_dim), 0.25f, phase);
    const std::vector<float> b = pattern_vals(static_cast<size_t>(out_dim * rank), 0.25f, phase + 7.5f);
    // GGUF ne order: lora_a is [in_dim, rank] (row-major [rank, in_dim]),
    // lora_b is [rank, out_dim] (row-major [out_dim, rank]).
    tensors.push_back(make_float_tensor(base + ".lora_a", {in_dim, rank}, type, a));
    tensors.push_back(make_float_tensor(base + ".lora_b", {rank, out_dim}, type, b));
}

struct AdapterFileOpts {
    std::string arch = "qwen35";
    std::string general_type = "adapter";
    std::string adapter_type = "lora";
    std::optional<float> alpha = 64.0f;
    std::map<std::string, float> per_tensor_alpha; // key = metadata key (e.g. "<base>.alpha")
    uint32_t alignment = 32;
    std::function<void(KvBuilder&)> extra = {};    // more metadata fields
};

std::vector<uint8_t> build_gguf_bytes(std::vector<TensorDef> tensors, const AdapterFileOpts& opts) {
    KvBuilder kv;
    kv.put_str("general.type", opts.general_type);
    kv.put_str("adapter.type", opts.adapter_type);
    if (!opts.arch.empty()) kv.put_str("general.architecture", opts.arch);
    if (opts.alpha.has_value()) kv.put_f32("adapter.lora.alpha", *opts.alpha);
    for (const auto& [k, v] : opts.per_tensor_alpha) kv.put_f32(k, v);
    kv.put_u32("general.alignment", opts.alignment);
    if (opts.extra) opts.extra(kv);

    std::vector<uint64_t> offsets;
    std::vector<uint8_t> ti_body;
    uint64_t running = 0;
    const uint64_t align = opts.alignment ? opts.alignment : 32u;
    for (const auto& t : tensors) {
        running = ((running + align - 1) / align) * align;
        offsets.push_back(running);
        running += static_cast<uint64_t>(t.data.size());
        append_str(ti_body, t.name);
        append_pod<uint32_t>(ti_body, static_cast<uint32_t>(t.ne.size()));
        for (uint64_t d : t.ne) append_pod<uint64_t>(ti_body, d);
        append_pod<uint32_t>(ti_body, t.type);
        append_pod<uint64_t>(ti_body, offsets.back());
    }

    std::vector<uint8_t> out;
    out.insert(out.end(), {'G', 'G', 'U', 'F'});
    append_pod<uint32_t>(out, 3u);
    append_pod<uint64_t>(out, static_cast<uint64_t>(tensors.size()));
    append_pod<uint64_t>(out, kv.count);
    out.insert(out.end(), kv.body.begin(), kv.body.end());
    out.insert(out.end(), ti_body.begin(), ti_body.end());
    while (out.size() % align != 0) out.push_back(0);
    const size_t data_start = out.size();
    for (size_t i = 0; i < tensors.size(); ++i) {
        const uint64_t target = data_start + offsets[i];
        while (out.size() < target) out.push_back(0);
        CHECK(out.size() == target);
        out.insert(out.end(), tensors[i].data.begin(), tensors[i].data.end());
    }
    return out;
}

std::filesystem::path write_gguf(const TempDir& dir, const std::string& filename,
                                 std::vector<TensorDef> tensors,
                                 const AdapterFileOpts& opts = {}) {
    const auto path = dir.path / filename;
    const auto bytes = build_gguf_bytes(std::move(tensors), opts);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) throw std::runtime_error("Cannot open for writing: " + path.string());
    f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    f.close();
    if (!f) throw std::runtime_error("Write failed: " + path.string());
    return path;
}

const b70::lora::LoraTensorHost& find_host_tensor(const b70::lora::LoraAdapterSet& set,
                                                  const std::string& name) {
    for (const auto& t : set.tensors) {
        if (t.name == name) return t;
    }
    throw std::runtime_error("Tensor not found in LoraAdapterSet: " + name);
}

void check_near(float a, float b, float tol, const char* what) {
    ++g_checks;
    if (!(std::fabs(a - b) <= tol)) {
        throw std::runtime_error(std::string("Mismatch in ") + what + ": got " + std::to_string(a)
                                 + " expected " + std::to_string(b) + " (tol " + std::to_string(tol) + ")");
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

void test_parse_lora_spec() {
    struct OkCase { std::string in, path; float scale; };
    const std::vector<OkCase> ok_cases = {
        {"adapter.gguf", "adapter.gguf", 1.0f},
        {"/models/lora/my.gguf", "/models/lora/my.gguf", 1.0f},
        {"adapter.gguf:0.5", "adapter.gguf", 0.5f},
        {"adapter.gguf:0.0", "adapter.gguf", 0.0f},
        {"adapter.gguf:-1.5", "adapter.gguf", -1.5f},
        {"adapter.gguf:2.0", "adapter.gguf", 2.0f},
        {"/tmp/dir:sub/adapter.gguf", "/tmp/dir:sub/adapter.gguf", 1.0f},
        {"/tmp/dir:sub/adapter.gguf:0.75", "/tmp/dir:sub/adapter.gguf", 0.75f},
        {"C:\\dir:sub\\adapter.gguf", "C:\\dir:sub\\adapter.gguf", 1.0f},
        {"C:\\dir:sub\\adapter.gguf:-0.25", "C:\\dir:sub\\adapter.gguf", -0.25f},
    };
    for (const auto& c : ok_cases) {
        b70::lora::LoraSpec out{};
        const std::string err = b70::lora::parse_lora_spec(c.in, out);
        CHECK(err.empty());
        CHECK(out.path == c.path);
        check_near(out.scale, c.scale, 1e-6f, "parse_lora_spec scale");
    }

    const std::vector<std::string> bad_cases = {
        "", ":1.0", "adapter.gguf:", "adapter.gguf:nan", "adapter.gguf:inf",
        "adapter.gguf:-inf", "adapter.gguf:abc", "adapter.gguf:NaN", "adapter.gguf:+inf",
    };
    for (const auto& in : bad_cases) {
        b70::lora::LoraSpec out{};
        const std::string err = b70::lora::parse_lora_spec(in, out);
        CHECK(!err.empty());
    }
}

void test_valid_f32_and_scales(const TempDir& dir) {
    // Small rank-4 adapter plus a rank-32 pair of tensors.
    std::vector<TensorDef> tensors_small;
    add_lora_pair(tensors_small, "blk.0.attn_q.weight", 6, 5, 4, TYPE_F32);
    AdapterFileOpts opts_small;
    opts_small.alpha = 16.0f; // alpha/rank = 4.0
    const auto path_small = write_gguf(dir, "valid_rank4.gguf", tensors_small, opts_small);

    b70::lora::LoraAdapterSet s1;
    const std::string e1 = s1.load({{path_small.string(), 1.0f}}, "qwen35");
    CHECK(e1.empty());
    CHECK(s1.tensors.size() == 1);
    CHECK(!s1.archs.empty());
    for (const auto& a : s1.archs) CHECK(a == "qwen35");
    const auto& t1 = s1.tensors.at(0);
    CHECK(t1.name == "blk.0.attn_q.weight");
    CHECK(t1.in_dim == 6u && t1.out_dim == 5u && t1.rank == 4u);
    check_near(t1.eff_scale, 4.0f, 1e-5f, "rank4 eff_scale default user scale");

    b70::lora::LoraAdapterSet s2;
    const std::string e2 = s2.load({{path_small.string(), 0.25f}});
    CHECK(e2.empty());
    check_near(s2.tensors.at(0).eff_scale, 1.0f, 1e-5f, "rank4 eff_scale user_scale=0.25");

    // Verify exact row-major values of a [rank, in_dim] and b [out_dim, rank].
    const auto exp_a = pattern_vals(4 * 6, 0.25f, 0.0f);
    const auto exp_b = pattern_vals(5 * 4, 0.25f, 7.5f);
    CHECK(t1.a.size() == exp_a.size() && t1.b.size() == exp_b.size());
    for (size_t i = 0; i < exp_a.size(); ++i) check_near(t1.a[i], exp_a[i], 1e-6f, "a row-major");
    for (size_t i = 0; i < exp_b.size(); ++i) check_near(t1.b[i], exp_b[i], 1e-6f, "b row-major");

    // Rank 32 case with two named tensors in one file.
    std::vector<TensorDef> tensors32;
    add_lora_pair(tensors32, "blk.0.attn_q.weight", 64, 40, 32, TYPE_F32, 1.0f);
    add_lora_pair(tensors32, "blk.0.ffn_down.weight", 48, 72, 32, TYPE_F32, 3.0f);
    AdapterFileOpts opts32;
    opts32.alpha = 64.0f; // alpha/rank = 2.0
    const auto path32 = write_gguf(dir, "valid_rank32.gguf", tensors32, opts32);

    b70::lora::LoraAdapterSet s32;
    CHECK(s32.load({{path32.string(), 0.5f}}).empty());
    CHECK(s32.tensors.size() == 2);
    for (const auto& t : s32.tensors) {
        CHECK(t.rank == 32u);
        check_near(t.eff_scale, 1.0f, 1e-6f, "rank32 eff_scale = 0.5 * (64/32)");
        CHECK(t.a.size() == static_cast<size_t>(t.rank) * t.in_dim);
        CHECK(t.b.size() == static_cast<size_t>(t.out_dim) * t.rank);
    }
    const b70::lora::LoraTensorHost tq = find_host_tensor(s32, "blk.0.attn_q.weight");
    const auto eq_a = pattern_vals(32 * 64, 0.25f, 1.0f);
    const auto eq_b = pattern_vals(40 * 32, 0.25f, 8.5f);
    for (size_t i = 0; i < eq_a.size(); ++i) check_near(tq.a[i], eq_a[i], 1e-6f, "rank32 a values");
    for (size_t i = 0; i < eq_b.size(); ++i) check_near(tq.b[i], eq_b[i], 1e-6f, "rank32 b values");
}

void test_f16_and_bf16(const TempDir& dir) {
    for (uint32_t type : {TYPE_F16, TYPE_BF16}) {
        const uint64_t in_dim = 12, out_dim = 10, rank = 4;
        const auto a_raw = pattern_vals(rank * in_dim, 0.4f, 0.3f);
        const auto b_raw = pattern_vals(out_dim * rank, 0.4f, 2.1f);
        std::vector<TensorDef> tensors;
        tensors.push_back(make_float_tensor("blk.1.mlp.w.lora_a", {in_dim, rank}, type, a_raw));
        tensors.push_back(make_float_tensor("blk.1.mlp.w.lora_b", {rank, out_dim}, type, b_raw));
        AdapterFileOpts opts;
        opts.alpha = 8.0f; // alpha/rank = 2.0
        const std::string fname = type == TYPE_F16 ? "lora_f16.gguf" : "lora_bf16.gguf";
        const auto path = write_gguf(dir, fname, tensors, opts);

        b70::lora::LoraAdapterSet set;
        const std::string err = set.load({{path.string(), 1.5f}});
        CHECK(err.empty());
        CHECK(set.tensors.size() == 1);
        const auto& t = set.tensors.at(0);
        CHECK(t.in_dim == in_dim && t.out_dim == out_dim && t.rank == rank);
        check_near(t.eff_scale, 3.0f, 1e-5f, "f16/bf16 eff_scale");

        std::vector<float> a_exp(a_raw.size()), b_exp(b_raw.size());
        for (size_t i = 0; i < a_raw.size(); ++i) {
            a_exp[i] = type == TYPE_F16 ? f16_bits_to_f32(f32_to_f16_bits(a_raw[i]))
                                        : bf16_bits_to_f32(f32_to_bf16_bits(a_raw[i]));
        }
        for (size_t i = 0; i < b_raw.size(); ++i) {
            b_exp[i] = type == TYPE_F16 ? f16_bits_to_f32(f32_to_f16_bits(b_raw[i]))
                                        : bf16_bits_to_f32(f32_to_bf16_bits(b_raw[i]));
        }
        for (size_t i = 0; i < a_exp.size(); ++i) check_near(t.a[i], a_exp[i], 1e-4f, "f16/bf16 a convert");
        for (size_t i = 0; i < b_exp.size(); ++i) check_near(t.b[i], b_exp[i], 1e-4f, "f16/bf16 b convert");
    }
}

void test_per_tensor_alpha(const TempDir& dir) {
    std::vector<TensorDef> tensors;
    add_lora_pair(tensors, "blk.0.attn_q.weight", 16, 12, 8, TYPE_F32);
    add_lora_pair(tensors, "blk.0.ffn_down.weight", 16, 12, 8, TYPE_F32, 5.0f);
    AdapterFileOpts opts;
    opts.alpha = 64.0f;
    // Per-tensor key overrides the file-level adapter.lora.alpha.
    opts.per_tensor_alpha["blk.0.ffn_down.weight.alpha"] = 16.0f;
    const auto path = write_gguf(dir, "per_tensor_alpha.gguf", tensors, opts);

    b70::lora::LoraAdapterSet set;
    CHECK(set.load({{path.string(), 0.25f}}).empty());
    CHECK(set.tensors.size() == 2);
    check_near(find_host_tensor(set, "blk.0.attn_q.weight").eff_scale, 2.0f, 1e-5f, "global alpha");
    check_near(find_host_tensor(set, "blk.0.ffn_down.weight").eff_scale, 0.5f, 1e-5f, "per-tensor alpha override");
}

void test_stacked_adapters(const TempDir& dir) {
    std::vector<TensorDef> t_a, t_b;
    add_lora_pair(t_a, "blk.0.attn_q.weight", 16, 12, 4, TYPE_F32, 0.0f);
    add_lora_pair(t_b, "blk.0.attn_q.weight", 16, 12, 4, TYPE_F32, 11.0f);
    AdapterFileOpts o_a, o_b;
    o_a.alpha = 8.0f;
    o_b.alpha = 16.0f;
    const auto pa = write_gguf(dir, "stack_a.gguf", t_a, o_a);
    const auto pb = write_gguf(dir, "stack_b.gguf", t_b, o_b);

    b70::lora::LoraAdapterSet set;
    CHECK(set.load({{pa.string(), 0.5f}, {pb.string(), -1.25f}}).empty());
    CHECK(set.tensors.size() == 2);

    // Both entries must be preserved (same stripped base name, distinct eff_scale/a/b).
    bool found_a = false, found_b = false;
    const auto a_vals_a = pattern_vals(4 * 16, 0.25f, 0.0f);
    const auto a_vals_b = pattern_vals(4 * 16, 0.25f, 11.0f);
    for (const auto& t : set.tensors) {
        CHECK(t.name == "blk.0.attn_q.weight");
        if (std::fabs(t.eff_scale - 0.5f * (8.0f / 4.0f)) < 1e-5f) {
            found_a = true;
            for (size_t i = 0; i < a_vals_a.size(); ++i) check_near(t.a[i], a_vals_a[i], 1e-6f, "stack a");
        } else if (std::fabs(t.eff_scale - (-1.25f) * (16.0f / 4.0f)) < 1e-5f) {
            found_b = true;
            for (size_t i = 0; i < a_vals_b.size(); ++i) check_near(t.a[i], a_vals_b[i], 1e-6f, "stack b");
        }
    }
    CHECK(found_a && found_b);
}

void expect_load_error(const std::vector<TensorDef>& tensors, const AdapterFileOpts& opts,
                       const std::filesystem::path& path, const TempDir& dir, const std::string& tag,
                       std::string_view expected_arch = {}) {
    const auto p = write_gguf(dir, path.filename().string() + "_" + tag + ".gguf", tensors, opts);
    b70::lora::LoraAdapterSet set;
    const std::string err = set.load({{p.string(), 1.0f}}, expected_arch);
    CHECK(!err.empty());
}

void test_error_cases(const TempDir& dir) {
    // Missing file
    {
        b70::lora::LoraAdapterSet set;
        const std::string err = set.load({{(dir.path / "missing_lora_file.gguf").string(), 1.0f}});
        CHECK(!err.empty());
    }

    AdapterFileOpts base_opts;
    base_opts.alpha = 16.0f;

    // Wrong general.type
    {
        auto opts = base_opts;
        opts.general_type = "model";
        std::vector<TensorDef> ts;
        add_lora_pair(ts, "blk.0.attn_q.weight", 8, 8, 4);
        expect_load_error(ts, opts, "wrong_general_type.gguf", dir, "gtype", "qwen35");
    }
    // Wrong adapter.type
    {
        auto opts = base_opts;
        opts.adapter_type = "full";
        std::vector<TensorDef> ts;
        add_lora_pair(ts, "blk.0.attn_q.weight", 8, 8, 4);
        expect_load_error(ts, opts, "wrong_adapter_type.gguf", dir, "atype", "qwen35");
    }
    // Arch mismatch
    {
        std::vector<TensorDef> ts;
        add_lora_pair(ts, "blk.0.attn_q.weight", 8, 8, 4);
        const auto p = write_gguf(dir, "arch_mismatch.gguf", ts, base_opts);
        b70::lora::LoraAdapterSet set;
        CHECK(!set.load({{p.string(), 1.0f}}, "gemma4").empty());
        // Matching expected_arch and empty expected_arch succeed.
        CHECK(set.load({{p.string(), 1.0f}}, "qwen35").empty());
        CHECK(set.load({{p.string(), 1.0f}}).empty());
    }
    // Orphaned .lora_a without .lora_b (and reverse)
    {
        std::vector<TensorDef> ts;
        add_lora_pair(ts, "blk.0.attn_q.weight", 8, 8, 4);
        ts.pop_back(); // drop .lora_b
        expect_load_error(ts, base_opts, "orphan_a.gguf", dir, "oa", "qwen35");

        std::vector<TensorDef> ts2;
        add_lora_pair(ts2, "blk.0.attn_q.weight", 8, 8, 4);
        ts2.erase(ts2.begin()); // drop .lora_a
        expect_load_error(ts2, base_opts, "orphan_b.gguf", dir, "ob", "qwen35");
    }
    // Rank mismatch between A (rank 4) and B (rank 8)
    {
        const auto a = pattern_vals(4 * 8, 0.2f, 0.0f);
        const auto b = pattern_vals(8 * 8, 0.2f, 1.0f);
        std::vector<TensorDef> ts = {
            make_float_tensor("blk.0.attn_q.weight.lora_a", {8, 4}, TYPE_F32, a),
            make_float_tensor("blk.0.attn_q.weight.lora_b", {8, 8}, TYPE_F32, b),
        };
        expect_load_error(ts, base_opts, "rank_mismatch.gguf", dir, "rm", "qwen35");
    }
    // Duplicate tensor name within a single file (two .lora_a with same name)
    {
        std::vector<TensorDef> ts;
        add_lora_pair(ts, "blk.0.attn_q.weight", 8, 8, 4);
        ts.push_back(ts.at(0)); // duplicate .lora_a entry
        expect_load_error(ts, base_opts, "dup_tensor.gguf", dir, "dup", "qwen35");
    }
    // Unsupported tensor type (Q4_0 = 2)
    {
        std::vector<TensorDef> ts;
        add_lora_pair(ts, "blk.0.attn_q.weight", 64, 8, 4, TYPE_F32);
        ts.at(0).type = TYPE_Q4_0;
        ts.at(0).data.assign(4 * 64 / 32 * 18, 0x12);
        expect_load_error(ts, base_opts, "q4_type.gguf", dir, "q4", "qwen35");
    }
    // Non-2D tensors (1D and 3D)
    {
        const auto vals = pattern_vals(32, 0.2f, 0.0f);
        std::vector<TensorDef> ts1 = {
            make_float_tensor("blk.0.attn_q.weight.lora_a", {32}, TYPE_F32, vals),
            make_float_tensor("blk.0.attn_q.weight.lora_b", {4, 8}, TYPE_F32, pattern_vals(32, 0.2f, 1.0f)),
        };
        expect_load_error(ts1, base_opts, "non2d_1d.gguf", dir, "1d", "qwen35");

        std::vector<TensorDef> ts3 = {
            make_float_tensor("blk.0.attn_q.weight.lora_a", {8, 4, 1}, TYPE_F32, vals),
            make_float_tensor("blk.0.attn_q.weight.lora_b", {4, 8}, TYPE_F32, pattern_vals(32, 0.2f, 1.0f)),
        };
        expect_load_error(ts3, base_opts, "non2d_3d.gguf", dir, "3d", "qwen35");
    }
    // Non-finite alpha (global inf, global nan, per-tensor inf)
    {
        std::vector<TensorDef> ts;
        add_lora_pair(ts, "blk.0.attn_q.weight", 8, 8, 4);
        auto o_inf = base_opts;
        o_inf.alpha = std::numeric_limits<float>::infinity();
        expect_load_error(ts, o_inf, "alpha_inf.gguf", dir, "ainf", "qwen35");

        auto o_nan = base_opts;
        o_nan.alpha = std::numeric_limits<float>::quiet_NaN();
        expect_load_error(ts, o_nan, "alpha_nan.gguf", dir, "anan", "qwen35");

        auto o_pt = base_opts;
        o_pt.per_tensor_alpha["blk.0.attn_q.weight.alpha"] = std::numeric_limits<float>::infinity();
        expect_load_error(ts, o_pt, "pt_alpha_inf.gguf", dir, "ptinf", "qwen35");
    }
}

std::vector<TensorDef> one_pair(uint64_t rank = 4) {
    std::vector<TensorDef> ts;
    add_lora_pair(ts, "blk.0.attn_q.weight", 8, 8, rank);
    return ts;
}

// The eff_scale of a one-tensor adapter.
float load_scale(const TempDir& dir, const std::string& file, const std::vector<TensorDef>& ts,
                 const AdapterFileOpts& opts, float user_scale) {
    const auto p = write_gguf(dir, file, ts, opts);
    b70::lora::LoraAdapterSet set;
    const std::string err = set.load({{p.string(), user_scale}}, "qwen35");
    if (!err.empty()) throw std::runtime_error(file + ": " + err);
    CHECK(set.tensors.size() == 1);
    return set.tensors.at(0).eff_scale;
}

// The load has to fail, and for the expected reason.
void expect_reason(const TempDir& dir, const std::string& file, const std::vector<TensorDef>& ts,
                   const AdapterFileOpts& opts, const std::string& reason, std::string_view arch = "qwen35") {
    const auto p = write_gguf(dir, file, ts, opts);
    b70::lora::LoraAdapterSet set;
    const std::string err = set.load({{p.string(), 1.0f}}, arch);
    ++g_checks;
    if (err.find(reason) == std::string::npos)
        throw std::runtime_error(file + ": expected an error with '" + reason + "', got '" + err + "'");
}

void test_alpha_rules(const TempDir& dir) {
    AdapterFileOpts opts;
    // alpha = 0 is unscaled (llama.cpp), not off.
    opts.alpha = 0.0f;
    CHECK(load_scale(dir, "alpha0.gguf", one_pair(), opts, 0.75f) == 0.75f);
    CHECK(load_scale(dir, "alpha0_neg.gguf", one_pair(), opts, -2.0f) == -2.0f);
    CHECK(load_scale(dir, "alpha0_user0.gguf", one_pair(), opts, 0.0f) == 0.0f);
    // A tensor's own alpha = 0 wins over the file's.
    opts.alpha = 64.0f;
    opts.per_tensor_alpha["blk.0.attn_q.weight.alpha"] = 0.0f;
    CHECK(load_scale(dir, "alpha0_own.gguf", one_pair(), opts, 0.5f) == 0.5f);
    opts.per_tensor_alpha.clear();
    // A user scale of 0 switches the adapter off for every alpha.
    CHECK(load_scale(dir, "user0.gguf", one_pair(), opts, 0.0f) == 0.0f);
    // No alpha anywhere: alpha = rank.
    opts.alpha.reset();
    CHECK(load_scale(dir, "no_alpha_r4.gguf", one_pair(4), opts, 0.75f) == 0.75f);
    CHECK(load_scale(dir, "no_alpha_r6.gguf", one_pair(6), opts, 1.0f) == 1.0f);
    // A double is a float field too.
    opts.extra = [](KvBuilder& kv) { kv.put_f64("adapter.lora.alpha", 16.0); };
    CHECK(load_scale(dir, "alpha_f64.gguf", one_pair(), opts, 1.0f) == 4.0f);

    // Scalar alpha tensor: wins over both fields, and 0 means the same.
    AdapterFileOpts with_fields;
    with_fields.alpha = 64.0f;
    with_fields.per_tensor_alpha["blk.0.attn_q.weight.alpha"] = 32.0f;
    for (const uint32_t type : {TYPE_F32, TYPE_F16, TYPE_BF16}) {
        auto ts = one_pair();
        ts.push_back(make_float_tensor("blk.0.attn_q.weight.alpha", {1}, type, {8.0f}));
        CHECK(load_scale(dir, "alpha_tensor.gguf", ts, with_fields, 0.5f) == 1.0f);
        ts.back() = make_float_tensor("blk.0.attn_q.weight.alpha", {1}, type, {0.0f});
        CHECK(load_scale(dir, "alpha_tensor0.gguf", ts, with_fields, 0.5f) == 0.5f);
    }
    auto ts = one_pair();
    ts.push_back(make_float_tensor("blk.0.attn_q.weight.alpha", {2}, TYPE_F32, {8.0f, 8.0f}));
    expect_reason(dir, "alpha_tensor2.gguf", ts, with_fields, "is not a scalar");
}

void test_metadata_types(const TempDir& dir) {
    AdapterFileOpts no_arch;
    no_arch.arch.clear();
    expect_reason(dir, "no_arch.gguf", one_pair(), no_arch, "has no general.architecture");
    {   // without an expected architecture there is nothing to compare
        const auto p = write_gguf(dir, "no_arch_ok.gguf", one_pair(), no_arch);
        b70::lora::LoraAdapterSet set;
        CHECK(set.load({{p.string(), 1.0f}}).empty());
    }
    auto o = no_arch;
    o.extra = [](KvBuilder& kv) { kv.put_str("general.architecture", ""); };
    expect_reason(dir, "empty_arch.gguf", one_pair(), o, "has no general.architecture");
    o.extra = [](KvBuilder& kv) { kv.put_u32("general.architecture", 35); };
    expect_reason(dir, "int_arch.gguf", one_pair(), o, "general.architecture is not a string");
    o.extra = [](KvBuilder& kv) { kv.put_array<std::string>("general.architecture", KV_STRING, {"qwen35"}); };
    expect_reason(dir, "array_arch.gguf", one_pair(), o, "general.architecture is not a string");

    // alpha in any other type, including the arrays that GGUFFile does not keep.
    for (const std::string key : {"adapter.lora.alpha", "blk.0.attn_q.weight.alpha"}) {
        const std::vector<std::function<void(KvBuilder&)>> wrong = {
            [&](KvBuilder& kv) { kv.put_u32(key, 16); },
            [&](KvBuilder& kv) { kv.put_str(key, "16"); },
            [&](KvBuilder& kv) { kv.put_array<uint32_t>(key, KV_UINT32, {16}); },
            [&](KvBuilder& kv) { kv.put_array<float>(key, KV_FLOAT32, {16.0f}); },
            [&](KvBuilder& kv) { kv.put_array<std::string>(key, KV_STRING, {"16"}); },
        };
        for (const auto& extra : wrong) {
            AdapterFileOpts w;
            w.alpha.reset();
            w.extra = extra;
            expect_reason(dir, "alpha_type.gguf", one_pair(), w, "metadata field " + key + " has GGUF type");
        }
    }
    AdapterFileOpts twice;   // alpha is already there as a float
    twice.extra = [](KvBuilder& kv) { kv.put_u32("adapter.lora.alpha", 16); };
    expect_reason(dir, "alpha_twice.gguf", one_pair(), twice, "duplicate GGUF field");
}

void test_unsupported_variants(const TempDir& dir) {
    AdapterFileOpts o;
    o.extra = [](KvBuilder& kv) { kv.put_u32("split.count", 2); };
    expect_reason(dir, "split2.gguf", one_pair(), o, "split adapters are not supported");
    o.extra = [](KvBuilder& kv) { kv.put_str("split.count", "2"); };
    expect_reason(dir, "split_str.gguf", one_pair(), o, "split.count is not an integer");
    o.extra = [](KvBuilder& kv) { kv.put_u32("split.count", 1); };
    CHECK(load_scale(dir, "split1.gguf", one_pair(), o, 1.0f) == 16.0f);

    // Any length and type: GGUFFile drops arrays with more than 512 elements.
    for (const size_t n : {size_t(0), size_t(3), size_t(600)}) {
        o.extra = [n](KvBuilder& kv) {
            kv.put_array<uint32_t>("adapter.alora.invocation_tokens", KV_UINT32, std::vector<uint32_t>(n, 7));
        };
        expect_reason(dir, "alora.gguf", one_pair(), o, "adapter.alora.invocation_tokens");
    }
    o.extra = [](KvBuilder& kv) { kv.put_str("adapter.alora.invocation_tokens", "1 2"); };
    expect_reason(dir, "alora_str.gguf", one_pair(), o, "adapter.alora.invocation_tokens");
}

void test_payload_checks(const TempDir& dir) {
    for (const uint32_t type : {TYPE_F32, TYPE_F16, TYPE_BF16}) {
        for (const size_t which : {size_t(0), size_t(1)}) {
            for (const int bad : {0, 1, 2}) {   // NaN, +Inf, -Inf in the last element of A or B
                std::vector<TensorDef> ts;
                add_lora_pair(ts, "blk.0.attn_q.weight", 8, 8, 4, type);
                auto& d = ts.at(which).data;
                const uint32_t f32 = bad == 0 ? 0x7fc00000u : bad == 1 ? 0x7f800000u : 0xff800000u;
                const uint16_t bf16 = static_cast<uint16_t>(f32 >> 16);
                const uint16_t f16 = bad == 0 ? 0x7e00u : bad == 1 ? 0x7c00u : 0xfc00u;
                if (type == TYPE_F32) std::memcpy(d.data() + d.size() - 4, &f32, 4);
                else std::memcpy(d.data() + d.size() - 2, type == TYPE_F16 ? &f16 : &bf16, 2);
                expect_reason(dir, "nonfinite.gguf", ts, {}, "has a value that is not finite (element 31)");
            }
        }
    }
    // The file ends inside the last tensor, then inside the metadata.
    const auto bytes = build_gguf_bytes(one_pair(), {});
    for (const size_t size : {bytes.size() - 1, bytes.size() - 100, size_t(40)}) {
        const auto path = dir.path / "truncated.gguf";
        {
            std::ofstream f(path, std::ios::binary | std::ios::trunc);
            f.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(size));
            CHECK(f.good());
        }
        b70::lora::LoraAdapterSet set;
        const std::string err = set.load({{path.string(), 1.0f}}, "qwen35");
        CHECK(err.find("out of bounds") != std::string::npos || err.find("truncated") != std::string::npos);
        CHECK(set.tensors.empty());
    }
}

b70::lora::LoraTensorHost host_tensor(const std::string& name, uint32_t in, uint32_t out, uint32_t rank, float scale) {
    b70::lora::LoraTensorHost t;
    t.name = name;
    t.in_dim = in;
    t.out_dim = out;
    t.rank = rank;
    t.eff_scale = scale;
    t.a.assign(size_t(rank) * in, 0.5f);
    t.b.assign(size_t(out) * rank, 0.5f);
    return t;
}

void test_plan() {
    using b70::lora::plan_adapters;
    b70::lora::LoraAdapterSet set;
    CHECK(plan_adapters(set).device_bytes == 0 && plan_adapters(set).slots.empty());

    // Rank 6 pads A (not B) to 8; nothing is stacked, so there is no FP32 sum.
    set.tensors = {host_tensor("x", 16, 12, 6, 1.0f), host_tensor("off", 32, 20, 4, 0.0f)};
    auto p = plan_adapters(set, 100);
    CHECK(p.slots.size() == 2 && p.find("x") == 0 && p.find("off") == 1 && p.find("y") == -1);
    CHECK(p.slots[0].entries == 1 && p.slots[1].entries == 0);
    CHECK(p.scratch_floats == 100 * 8 && p.sum_floats == 0 && p.stage_floats == 8 * 16);
    CHECK(p.device_bytes == (8 * 16 + 6 * 12 + 100 * 8) * sizeof(float));

    // Stacked: one slot, plus the sum rows. A scale-0 entry does not count.
    set.tensors = {host_tensor("x", 16, 12, 4, 1.0f), host_tensor("x", 16, 12, 8, -1.0f), host_tensor("x", 16, 12, 64, 0.0f)};
    p = plan_adapters(set, 512);
    CHECK(p.slots.size() == 1 && p.slots[0].entries == 2);
    CHECK(p.sum_floats == size_t(b70::lora::LoraPlan::SUM_ROWS) * 12 && p.scratch_floats == 512 * 8);
    CHECK(p.device_bytes == (12 * (16 + 12) + 512 * 8 + p.sum_floats) * sizeof(float));
    CHECK(plan_adapters(set, 7).sum_floats == 7 * 12);

    // Bad input is std::invalid_argument (exit code 2), nothing else.
    const auto refused = [](std::vector<b70::lora::LoraTensorHost> tensors) {
        b70::lora::LoraAdapterSet bad;
        bad.tensors = std::move(tensors);
        try {
            (void)plan_adapters(bad);
        } catch (const std::invalid_argument&) {
            return true;
        }
        return false;
    };
    CHECK(refused({host_tensor("x", 16, 12, 4, 1.0f), host_tensor("x", 16, 13, 4, 1.0f)}));
    CHECK(refused({host_tensor("x", 16, 12, 4, 1.0f), host_tensor("x", 17, 12, 4, 0.0f)}));
    CHECK(refused({host_tensor("x", 1, 1, 4097, 1.0f)}));
    CHECK(refused({host_tensor("x", 1, 1, 0, 1.0f)}));
    CHECK(refused({host_tensor("", 1, 1, 1, 1.0f)}));
    CHECK(refused({host_tensor("x", 1, 1, 1, std::numeric_limits<float>::infinity())}));
    auto wrong_size = host_tensor("x", 4, 4, 4, 1.0f);
    wrong_size.b.pop_back();
    CHECK(refused({wrong_size}));
    CHECK(!refused({host_tensor("x", 1, 1, 4096, 1.0f)}));
}

void test_specs_env() {
#ifndef _WIN32
    CHECK(::setenv(b70::lora::kSpecsEnv, "/a.gguf:0.5\n/b.gguf:-2", 1) == 0);
    std::vector<b70::lora::LoraSpec> specs;
    CHECK(b70::lora::specs_from_env(specs).empty());
    CHECK(specs.size() == 2 && specs[0].path == "/a.gguf" && specs[1].scale == -2.0f);
    CHECK(std::getenv(b70::lora::kSpecsEnv) != nullptr);   // reading is not consuming
    b70::lora::clear_specs_env();
    CHECK(std::getenv(b70::lora::kSpecsEnv) == nullptr);
    CHECK(b70::lora::specs_from_env(specs).empty() && specs.empty());
#endif
}

void test_cpu_oracle_math(const TempDir& dir) {
    const uint32_t in_dim = 16, out_dim = 12, rank = 4, m_rows = 3;
    const float user_scale = 0.75f; // alpha = 8, rank = 4 -> eff_scale = 0.75 * 2 = 1.5
    std::vector<TensorDef> ts;
    add_lora_pair(ts, "blk.2.attn_v.weight", in_dim, out_dim, rank, TYPE_F32);
    AdapterFileOpts opts;
    opts.alpha = 8.0f;
    const auto path = write_gguf(dir, "oracle_math.gguf", ts, opts);

    b70::lora::LoraAdapterSet set;
    CHECK(set.load({{path.string(), user_scale}}).empty());
    CHECK(set.tensors.size() == 1);
    const auto& t = set.tensors.at(0);
    check_near(t.eff_scale, 1.5f, 1e-6f, "oracle eff_scale");

    const std::vector<float> x = pattern_vals(m_rows * in_dim, 0.5f, 2.0f);
    const std::vector<float> y0 = pattern_vals(m_rows * out_dim, 0.3f, 4.0f);
    std::vector<float> y = y0;

    // Oracle: y += eff_scale * (x @ A^T) @ B^T, with A [rank, in_dim], B [out_dim, rank].
    for (uint32_t m = 0; m < m_rows; ++m) {
        std::vector<float> h(rank, 0.0f);
        for (uint32_t k = 0; k < rank; ++k) {
            double acc = 0.0;
            for (uint32_t i = 0; i < in_dim; ++i) {
                acc += static_cast<double>(x[m * in_dim + i]) * t.a[k * in_dim + i];
            }
            h[k] = static_cast<float>(acc);
        }
        for (uint32_t j = 0; j < out_dim; ++j) {
            double acc = 0.0;
            for (uint32_t k = 0; k < rank; ++k) {
                acc += static_cast<double>(t.b[j * rank + k]) * h[k];
            }
            y[m * out_dim + j] += static_cast<float>(t.eff_scale * acc);
        }
    }

    // Independent reference: y0[m,j] + eff_scale * sum_k b[j,k] * sum_i a[k,i] * x[m,i].
    std::vector<float> y_ref = y0;
    for (uint32_t m = 0; m < m_rows; ++m) {
        for (uint32_t j = 0; j < out_dim; ++j) {
            double sum = 0.0;
            for (uint32_t k = 0; k < rank; ++k) {
                double h = 0.0;
                for (uint32_t i = 0; i < in_dim; ++i) {
                    h += static_cast<double>(t.a[k * in_dim + i]) * x[m * in_dim + i];
                }
                sum += static_cast<double>(t.b[j * rank + k]) * h;
            }
            y_ref[m * out_dim + j] += static_cast<float>(t.eff_scale * sum);
        }
    }
    double max_abs_delta = 0.0, err_vs_ref = 0.0;
    for (size_t i = 0; i < y.size(); ++i) {
        max_abs_delta = std::max(max_abs_delta, static_cast<double>(std::fabs(y[i] - y0[i])));
        err_vs_ref = std::max(err_vs_ref, static_cast<double>(std::fabs(y[i] - y_ref[i])));
    }
    CHECK(max_abs_delta > 1e-2); // non-trivial delta applied
    CHECK(err_vs_ref < 1e-5);
}

} // namespace

int main() {
    TempDir dir;
    struct TestEntry { const char* name; std::function<void()> fn; };
    const std::vector<TestEntry> tests = {
        {"parse_lora_spec", test_parse_lora_spec},
        {"valid_f32_and_scales", [&]() { test_valid_f32_and_scales(dir); }},
        {"f16_and_bf16", [&]() { test_f16_and_bf16(dir); }},
        {"per_tensor_alpha", [&]() { test_per_tensor_alpha(dir); }},
        {"stacked_adapters", [&]() { test_stacked_adapters(dir); }},
        {"error_cases", [&]() { test_error_cases(dir); }},
        {"alpha_rules", [&]() { test_alpha_rules(dir); }},
        {"metadata_types", [&]() { test_metadata_types(dir); }},
        {"unsupported_variants", [&]() { test_unsupported_variants(dir); }},
        {"payload_checks", [&]() { test_payload_checks(dir); }},
        {"plan", test_plan},
        {"specs_env", test_specs_env},
        {"cpu_oracle_math", [&]() { test_cpu_oracle_math(dir); }},
    };
    int failed = 0;
    for (const auto& t : tests) {
        try {
            t.fn();
            std::printf("[PASS] %s\n", t.name);
        } catch (const std::exception& e) {
            ++failed;
            std::printf("[FAIL] %s: %s\n", t.name, e.what());
        }
    }
    std::printf("LORA_GGUF_CPU_SUMMARY tests=%zu failed=%d checks=%d\n", tests.size(), failed, g_checks);
    return failed ? 1 : 0;
}
