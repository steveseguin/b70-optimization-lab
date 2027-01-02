// Host only. Compile with C++17 or later and -Iarcane/include/runtime.
// Load-time policy for split MoE experts whose gate and up tensors have different types, read from the real header.
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
// Metadata-only headers: skip ggml_types.hpp's unused scalar dequant math, which uses C++20 std::bit_cast.
#ifndef B70_GGUF_METADATA_ONLY
#define B70_GGUF_METADATA_ONLY 1
#endif
#include "../src/models/qwen4_graph.hpp"

#include <bit>
#include <cstdio>
#include <cstring>
#include <initializer_list>
#include <string>
#include <type_traits>
#include <utility>

using namespace b70;
namespace mg = b70::qwen4_mixed_gu;

namespace {

template <class To, class From>
To test_bit_cast(const From& from) noexcept {
    static_assert(sizeof(To) == sizeof(From));
    static_assert(std::is_trivially_copyable_v<To> && std::is_trivially_copyable_v<From>);
#if __cplusplus >= 202002L
    return std::bit_cast<To>(from);
#else
    To to;
    std::memcpy(&to, &from, sizeof(To));
    return to;
#endif
}

int checks = 0, fails = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    ++fails;
    std::fprintf(stderr, "FAIL: %s\n", what.c_str());
}

// The TensorInfo fields that require_gate_up_pair reads.
struct Tensor {
    uint32_t type;
    uint32_t n_dims = 3;
    uint64_t ne[4] = {2048, 512, 256, 1};
};

// Empty when the pair is accepted, otherwise the error text.
std::string load(const Tensor& gate, const Tensor& up, int layer = 0) {
    try {
        mg::require_gate_up_pair(gate, up, layer);
        return {};
    } catch (const std::runtime_error& e) {
        return e.what();
    }
}

std::string names(uint32_t g, uint32_t u) { return std::string(ggml_type_name(g)) + "/" + ggml_type_name(u); }

bool has(const std::string& s, const std::string& part) { return s.find(part) != std::string::npos; }

// Bytes per block and elements per block that the kernels step by, copied from dot_row_sg<T> in xe2_gemv.hpp and, for
// the four grid I-quants, from iquant_detail::block_bytes() in xe2_iquant_gguf.hpp.
struct Stride { uint32_t type; size_t elems, bytes; };
constexpr Stride strides[] = {
    {GGML_Q2_K, 256, 84},   {GGML_Q3_K, 256, 110}, {GGML_Q4_K, 256, 144},  {GGML_Q5_K, 256, 176},
    {GGML_Q6_K, 256, 210},  {GGML_Q8_0, 32, 34},   {GGML_Q4_0, 32, 18},    {GGML_Q5_0, 32, 22},
    {GGML_IQ4_NL, 32, 18},  {GGML_IQ4_XS, 256, 136}, {GGML_MXFP4, 32, 17}, {GGML_BF16, 1, 2},
    {GGML_F16, 1, 2},       {GGML_F32, 1, 4},
    {GGML_IQ2_XS, 256, 74}, {GGML_IQ2_S, 256, 82}, {GGML_IQ3_XXS, 256, 98}, {GGML_IQ3_S, 256, 110},
};

// Read by StageIqKernel; every other supported type is read by StageKernel.
constexpr uint32_t iq_lut[] = {GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_IQ3_S};

constexpr uint32_t unsupported[] = {
    GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XXS,
    GGML_Q4_1, GGML_Q5_1, GGML_Q2_0, GGML_NVFP4, GGML_MXFP8, GGML_I32,
    GGML_Q8_0_P, GGML_Q4_0_P, GGML_Q4_K_P, GGML_Q5_K_P, GGML_Q6_K_P, GGML_XEBIT4,
};

static_assert(mg::is_supported_split_gu_type(GGML_Q4_K) && !mg::is_supported_split_gu_type(GGML_IQ1_S));
static_assert(mg::is_iq_lut_type(GGML_IQ3_S) && !mg::is_iq_lut_type(GGML_IQ2_XXS) && !mg::is_iq_lut_type(GGML_IQ4_XS));
static_assert(mg::is_mixed(false, GGML_Q4_K, GGML_Q5_K) && !mg::is_mixed(false, GGML_Q4_K, GGML_Q4_K));
static_assert(!mg::is_mixed(true, GGML_Q4_K, GGML_F32));   // fused: w_up_exps is unset and its type means nothing

void supported_pairs() {
    const uint32_t named[][2] = {{GGML_Q4_K, GGML_Q5_K}, {GGML_Q5_K, GGML_Q6_K}, {GGML_Q6_K, GGML_Q8_0}, {GGML_BF16, GGML_Q4_K},
                                 {GGML_IQ2_XS, GGML_IQ2_S}, {GGML_IQ2_S, GGML_IQ3_XXS}, {GGML_IQ3_XXS, GGML_IQ3_S},
                                 {GGML_IQ2_XS, GGML_Q4_K}, {GGML_IQ2_S, GGML_Q3_K}, {GGML_IQ3_S, GGML_Q4_K}};
    for (const auto& p : named) {
        check(load({p[0]}, {p[1]}).empty(), names(p[0], p[1]) + " accepted");
        check(load({p[1]}, {p[0]}).empty(), names(p[1], p[0]) + " accepted");
    }
    for (const auto& g : strides)
        for (const auto& u : strides) check(load({g.type}, {u.type}).empty(), names(g.type, u.type) + " accepted");
}

void row_bytes() {
    for (const auto& s : strides) {
        check(mg::is_supported_split_gu_type(s.type), std::string(ggml_type_name(s.type)) + " supported");
        for (uint64_t k : {uint64_t(256), uint64_t(512), uint64_t(2048)})
            check(ggml_row_bytes(s.type, k) == k / s.elems * s.bytes,
                  std::string(ggml_type_name(s.type)) + " row bytes at K=" + std::to_string(k));
    }
}

// Exactly the four grid I-quants go to StageIqKernel.
void kernel_route() {
    for (const auto& s : strides) {
        bool want = false;
        for (uint32_t t : iq_lut) want |= t == s.type;
        check(mg::is_iq_lut_type(s.type) == want, std::string(ggml_type_name(s.type)) + " kernel route");
    }
    for (uint32_t t : unsupported) check(!mg::is_iq_lut_type(t), std::string(ggml_type_name(t)) + " has no grid kernel");
}

void shape_mismatch() {
    // Same type and mixed types: the shape check comes first and does not depend on the types.
    for (uint32_t up_type : {GGML_Q4_K, GGML_Q5_K, GGML_IQ1_S}) {
        const Tensor gate{GGML_Q4_K};
        Tensor up{up_type};
        up.n_dims = 2;
        check(has(load(gate, up, 7), "shape on layer 7"), "n_dims mismatch rejected");
        for (int d = 0; d < 3; ++d) {
            Tensor bad{up_type};
            bad.ne[d] /= 2;
            check(has(load(gate, bad, 7), "shape on layer 7"), "ne[" + std::to_string(d) + "] mismatch rejected");
            check(has(load(bad, gate, 7), "shape on layer 7"), "ne[" + std::to_string(d) + "] mismatch rejected (swapped)");
        }
    }
}

void unsupported_types() {
    for (uint32_t bad : unsupported) {
        check(!mg::is_supported_split_gu_type(bad), std::string(ggml_type_name(bad)) + " unsupported");
        for (uint32_t good : {GGML_Q4_K, GGML_BF16, GGML_IQ2_S}) {
            for (const auto& [g, u] : {std::pair{good, bad}, std::pair{bad, good}}) {
                const std::string err = load({g}, {u}, 3);
                check(has(err, "Unsupported mixed"), names(g, u) + " rejected");
                check(has(err, ggml_type_name(g)) && has(err, ggml_type_name(u)) && has(err, "layer 3"),
                      names(g, u) + " error names both types and the layer");
            }
        }
        // One type for both tensors never reaches the mixed kernels, so it loads as it did before.
        check(load({bad}, {bad}).empty(), names(bad, bad) + " same-type pair unchanged");
    }
    check(!load({GGML_IQ2_XXS}, {GGML_IQ1_S}).empty(), "two different unsupported types rejected");
}

} // namespace

int main() {
    check(test_bit_cast<uint32_t>(1.0f) == 0x3f800000u && test_bit_cast<float>(0x3f800000u) == 1.0f,
          "test_bit_cast round-trip");
    supported_pairs();
    row_bytes();
    kernel_route();
    shape_mismatch();
    unsupported_types();
    std::printf("QWEN4_MIXED_GU_CPU %s: %d checks, %d failures\n", fails ? "FAIL" : "PASS", checks, fails);
    return fails ? 1 : 0;
}
