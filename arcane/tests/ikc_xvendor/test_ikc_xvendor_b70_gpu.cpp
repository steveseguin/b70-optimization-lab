// SPDX-License-Identifier: MIT-0
// IKCXV01 golden-vector conformance on Intel Arc Pro B70 (Xe2, SG16, strict FP32).
//
// Loads the 7 cases (37 .bin files) of the IKC cross-vendor pack, runs Flash-GQA and fused Q4_K SwiGLU + residual
// as standalone SYCL kernels, and gates every output against golden_f64 under STRICT_FP32_SAME_VENDOR.
// This is a numerics check, not a benchmark: it reports no timings.
//
// Exit codes: 0 = 7/7 strict PASS, 1 = a case failed its gate, 2 = bad usage, vectors, device or runtime error.

#include <sycl/sycl.hpp>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "ikc_xvendor_oracle.h"

static_assert(std::endian::native == std::endian::little, "IKCXV01 payloads are little-endian");

namespace ikcxv_b70 {

constexpr uint32_t kSg = 16;
constexpr uint32_t kB70DeviceId = 0xE223;
constexpr size_t kCaseCount = 7;
constexpr size_t kFileCount = 37;
constexpr uintmax_t kMaxFileBytes = 1u << 20;

// ---------------------------------------------------------------------------------------------------------------------
// Device helpers: FP32 and integer only
// ---------------------------------------------------------------------------------------------------------------------

// Calls f(integral_constant<0>) ... f(integral_constant<N-1>). Constant indices keep small arrays in registers.
template <typename F, uint32_t... I>
inline void unroll_impl(F&& f, std::integer_sequence<uint32_t, I...>) {
    (f(std::integral_constant<uint32_t, I>{}), ...);
}

template <uint32_t N, typename F>
inline void unroll(F&& f) {
    unroll_impl(f, std::make_integer_sequence<uint32_t, N>{});
}

// Exact binary16 -> binary32, same results as ikc_xv_fp16_to_f32 (checked for all 65536 inputs at startup).
inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits;
    if (exp == 0u) {
        // Zero or subnormal: mant * 2^-24 is exact and is a normal binary32 value.
        bits = sycl::bit_cast<uint32_t>(static_cast<float>(mant) * 0x1p-24f);
    } else if (exp == 31u) {
        bits = mant == 0u ? 0x7F800000u : (0x7FC00000u | (mant << 13));
    } else {
        bits = ((exp + 112u) << 23) | (mant << 13);
    }
    return sycl::bit_cast<float>(sign | bits);
}

inline float silu_guarded(float x) {
    if (!sycl::isfinite(x)) return std::numeric_limits<float>::quiet_NaN();
    if (x >= 20.0f) return x;
    if (x <= -104.0f) return 0.0f;
    if (x >= 0.0f) return x / (1.0f + sycl::exp(-x));
    const float ex = sycl::exp(x);
    return x * (ex / (1.0f + ex));
}

// dot(dequant(row), x) for one row of GGML Q4_K super-blocks.
// Block: u16 d, u16 dmin, 12 B packed 6-bit scales/mins, 128 B nibbles (256 elements, 8 sub-blocks of 32).
inline float q4k_row_dot(const sycl::sub_group& sg, const uint8_t* row, uint32_t n_blocks, const float* x) {
    const uint32_t lane = sg.get_local_linear_id();
    float part = 0.0f;
    for (uint32_t b = 0; b < n_blocks; ++b) {
        const uint8_t* blk = row + static_cast<size_t>(b) * IKC_XV_Q4K_BLOCK_BYTES;
        const float* xb = x + static_cast<size_t>(b) * IKC_XV_QK_K;
        const float d = fp16_to_f32(static_cast<uint16_t>(blk[0] | (blk[1] << 8)));
        const float dmin = fp16_to_f32(static_cast<uint16_t>(blk[2] | (blk[3] << 8)));
        const uint8_t* s12 = blk + 4;
        const uint8_t* qs = blk + 16;
        for (uint32_t s = 0; s < 8; ++s) {
            uint32_t sc, mn;
            if (s < 4) {
                sc = s12[s] & 63u;
                mn = s12[s + 4] & 63u;
            } else {
                const uint32_t lo = s12[s + 4];
                sc = (lo & 0x0Fu) | ((static_cast<uint32_t>(s12[s - 4]) >> 6) << 4);
                mn = (lo >> 4) | ((static_cast<uint32_t>(s12[s]) >> 6) << 4);
            }
            const float scale = d * static_cast<float>(sc);
            const float minv = dmin * static_cast<float>(mn);
            const uint32_t shift = (s & 1u) * 4u;  // even sub-blocks: low nibbles, odd: high nibbles
            const uint8_t* q = qs + (s >> 1) * 32u;
            for (uint32_t r = 0; r < 2; ++r) {
                const uint32_t l = lane + r * kSg;
                const uint32_t nib = (static_cast<uint32_t>(q[l]) >> shift) & 0x0Fu;
                const float w = scale * static_cast<float>(nib) - minv;
                part += w * xb[s * 32u + l];
            }
        }
    }
    return sycl::reduce_over_group(sg, part, sycl::plus<float>());
}

// ---------------------------------------------------------------------------------------------------------------------
// Kernels: one SG16 work-group per output row (GQA) or per output element (Q4_K)
// ---------------------------------------------------------------------------------------------------------------------

template <uint32_t HD>
struct FlashGqaXe2Sg16Kernel {
    static_assert(HD % kSg == 0, "HD must be divisible by SG16");
    static constexpr uint32_t kSteps = HD / kSg;

    const float* q;
    const float* k;
    const float* v;
    float* out;
    uint32_t q_len, past_len, kv_len;
    uint32_t num_q_heads, num_kv_heads, gqa_group;
    uint32_t swa_window;  // 0 = LINEAR
    uint32_t causal;
    float scale;

    [[sycl::reqd_sub_group_size(kSg)]] void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const uint32_t lane = sg.get_local_linear_id();

        const uint32_t row = static_cast<uint32_t>(it.get_group(0));
        const uint32_t q_head = row % num_q_heads;
        const uint32_t q_pos = (row / num_q_heads) % q_len;
        const uint32_t batch = row / (num_q_heads * q_len);
        const uint32_t kv_head = q_head / gqa_group;

        // Attended keys: kv_pos - k_idx < swa_window for SWA, k_idx <= kv_pos when causal.
        const uint32_t kv_pos = past_len + q_pos;
        const uint32_t k_begin = (swa_window != 0u && kv_pos >= swa_window) ? kv_pos - swa_window + 1u : 0u;
        const uint32_t k_last = causal != 0u ? kv_pos : kv_len - 1u;

        const size_t q_off = static_cast<size_t>(row) * HD + lane;
        const size_t kv_base = (static_cast<size_t>(batch) * kv_len * num_kv_heads + kv_head) * HD + lane;
        const size_t kv_stride = static_cast<size_t>(num_kv_heads) * HD;

        // Online softmax: m = running max score, l = running sum of exp(score - m), acc = running weighted V.
        float acc[kSteps];
        float m = score(sg, q + q_off, k + kv_base + k_begin * kv_stride);
        float l = 1.0f;
        {
            const float* v_row = v + kv_base + k_begin * kv_stride;
            unroll<kSteps>([&](auto i) { acc[i.value] = v_row[i.value * kSg]; });
        }

        for (uint32_t k_idx = k_begin + 1u; k_idx <= k_last; ++k_idx) {
            const float* v_row = v + kv_base + k_idx * kv_stride;
            const float s = score(sg, q + q_off, k + kv_base + k_idx * kv_stride);
            if (s > m) {
                const float alpha = sycl::exp(m - s);
                unroll<kSteps>([&](auto i) { acc[i.value] = acc[i.value] * alpha + v_row[i.value * kSg]; });
                l = l * alpha + 1.0f;
                m = s;
            } else {
                const float w = sycl::exp(s - m);
                unroll<kSteps>([&](auto i) { acc[i.value] += w * v_row[i.value * kSg]; });
                l += w;
            }
        }

        float* out_row = out + q_off;
        unroll<kSteps>([&](auto i) { out_row[i.value * kSg] = acc[i.value] / l; });
    }

private:
    float score(const sycl::sub_group& sg, const float* q_lane, const float* k_lane) const {
        float part = 0.0f;
        for (uint32_t i = 0; i < kSteps; ++i) part += q_lane[i * kSg] * k_lane[i * kSg];
        return sycl::reduce_over_group(sg, part, sycl::plus<float>()) * scale;
    }
};

// Stage 1: h[t, i] = SiLU(dot(w_gate[i], x[t])) * dot(w_up[i], x[t])
struct Q4kSwigluGateUpXe2Sg16Kernel {
    const float* x;
    const uint8_t* w_gate;
    const uint8_t* w_up;
    float* h;
    uint32_t hidden, inter;

    [[sycl::reqd_sub_group_size(kSg)]] void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const size_t idx = it.get_group(0);
        const size_t t = idx / inter;
        const size_t i = idx % inter;
        const uint32_t blocks = hidden / IKC_XV_QK_K;
        const size_t row = i * blocks * IKC_XV_Q4K_BLOCK_BYTES;
        const float* xt = x + t * hidden;
        const float gate = q4k_row_dot(sg, w_gate + row, blocks, xt);
        const float up = q4k_row_dot(sg, w_up + row, blocks, xt);
        if (sg.get_local_linear_id() == 0) h[idx] = silu_guarded(gate) * up;
    }
};

// Stage 2: out[t, j] = residual[t, j] + dot(w_down[j], h[t])
struct Q4kSwigluResXe2Sg16Kernel {
    const float* h;
    const float* residual;
    const uint8_t* w_down;
    float* out;
    uint32_t hidden, inter;

    [[sycl::reqd_sub_group_size(kSg)]] void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const size_t idx = it.get_group(0);
        const size_t t = idx / hidden;
        const size_t j = idx % hidden;
        const uint32_t blocks = inter / IKC_XV_QK_K;
        const uint8_t* row = w_down + j * blocks * IKC_XV_Q4K_BLOCK_BYTES;
        const float down = q4k_row_dot(sg, row, blocks, h + t * inter);
        if (sg.get_local_linear_id() == 0) out[idx] = residual[idx] + down;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Host: USM ownership and kernel launch
// ---------------------------------------------------------------------------------------------------------------------

template <typename T>
class DeviceBuf {
public:
    DeviceBuf(sycl::queue& q, size_t n) : q_(q), n_(n), p_(sycl::malloc_device<T>(n, q)) {
        if (p_ == nullptr) throw std::runtime_error("sycl::malloc_device returned nullptr");
    }
    DeviceBuf(sycl::queue& q, const std::vector<T>& src) : DeviceBuf(q, src.size()) {
        q_.memcpy(p_, src.data(), n_ * sizeof(T)).wait_and_throw();
    }
    ~DeviceBuf() {
        // Never free memory a kernel may still use, including while unwinding from an exception.
        try {
            q_.wait();
        } catch (...) {
        }
        try {
            sycl::free(p_, q_);
        } catch (...) {
        }
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;

    T* get() const { return p_; }

    std::vector<T> read() const {
        std::vector<T> dst(n_);
        q_.memcpy(dst.data(), p_, n_ * sizeof(T)).wait_and_throw();
        return dst;
    }

private:
    sycl::queue& q_;
    size_t n_;
    T* p_;
};

// Outputs start as NaN, so an element the kernel never wrote fails the finite check in the comparison.
std::vector<float> nan_fill(size_t n) { return std::vector<float>(n, std::numeric_limits<float>::quiet_NaN()); }

template <typename Kernel>
void launch(sycl::queue& q, size_t rows, const Kernel& kernel) {
    q.parallel_for(sycl::nd_range<1>(sycl::range<1>(rows * kSg), sycl::range<1>(kSg)), kernel).wait_and_throw();
}

template <uint32_t HD>
void launch_gqa(sycl::queue& queue, const ikc_xv_flash_gqa_params_t& p, const float* q, const float* k, const float* v,
                float* out) {
    FlashGqaXe2Sg16Kernel<HD> kernel{};
    kernel.q = q;
    kernel.k = k;
    kernel.v = v;
    kernel.out = out;
    kernel.q_len = p.q_len;
    kernel.past_len = p.past_len;
    kernel.kv_len = p.past_len + p.q_len;
    kernel.num_q_heads = p.num_q_heads;
    kernel.num_kv_heads = p.num_kv_heads;
    kernel.gqa_group = p.num_q_heads / p.num_kv_heads;
    kernel.swa_window = p.swa_window;
    kernel.causal = p.causal;
    kernel.scale = static_cast<float>(p.scale);
    launch(queue, static_cast<size_t>(p.batch) * p.q_len * p.num_q_heads, kernel);
}

// ---------------------------------------------------------------------------------------------------------------------
// Host: IKCXV01 loading
// ---------------------------------------------------------------------------------------------------------------------

void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

void require_ok(ikc_xv_status_t st, const std::string& what) {
    require(st == IKC_XV_OK, what + ": " + ikc_xv_status_str(st));
}

class VectorDir {
public:
    explicit VectorDir(std::filesystem::path dir) : dir_(std::move(dir)) {}

    size_t files_loaded() const { return files_loaded_; }

    // Reads <case>.<role>.bin and requires the header to match the expected op, dtype, flags and dims exactly.
    template <typename T>
    std::vector<T> load(const std::string& case_id, const char* role, ikc_xv_op_kind_t op, ikc_xv_dtype_t dtype,
                        uint32_t flags, const std::vector<uint32_t>& dims) {
        const std::filesystem::path path = dir_ / (case_id + "." + role + ".bin");
        const std::string name = path.string();

        std::error_code ec;
        const uintmax_t size = std::filesystem::file_size(path, ec);
        require(!ec, name + ": " + ec.message());
        require(size <= kMaxFileBytes, name + ": unexpectedly large");
        std::vector<uint8_t> raw(static_cast<size_t>(size));
        std::ifstream in(path, std::ios::binary);
        in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
        require(in.good() && static_cast<size_t>(in.gcount()) == raw.size(), name + ": short read");

        ikc_xv_bin_header_t hdr{};
        const uint8_t* payload = nullptr;
        require_ok(ikc_xv_parse_bin(raw.data(), raw.size(), &hdr, &payload), name);
        require(hdr.op_kind == static_cast<uint32_t>(op), name + ": unexpected op_kind");
        require(hdr.dtype == static_cast<uint32_t>(dtype), name + ": unexpected dtype");
        require(hdr.flags == flags, name + ": unexpected flags");
        require(hdr.ndim == dims.size() && std::equal(dims.begin(), dims.end(), hdr.dims), name + ": unexpected dims");
        require(hdr.payload_bytes % sizeof(T) == 0, name + ": payload size is not a whole number of elements");

        std::vector<T> data(static_cast<size_t>(hdr.payload_bytes) / sizeof(T));
        std::memcpy(data.data(), payload, static_cast<size_t>(hdr.payload_bytes));
        ++files_loaded_;
        return data;
    }

private:
    std::filesystem::path dir_;
    size_t files_loaded_ = 0;
};

struct GqaCase {
    const char* id;
    ikc_xv_flash_gqa_params_t p;
    std::vector<float> q, k, v, ref_f32;
    std::vector<double> golden;
};

struct SwigluCase {
    const char* id;
    ikc_xv_swiglu_q4k_params_t p;
    std::vector<float> x, residual, ref_f32;
    std::vector<uint8_t> w_gate, w_up, w_down;
    std::vector<double> golden;
};

// Parameters from vectors/manifest.json: batch, q_len, past_len, q_heads, kv_heads, head_dim, mode, window, causal, scale.
std::vector<GqaCase> gqa_cases() {
    constexpr auto kLin = IKC_XV_ATTN_LINEAR;
    constexpr auto kSwa = IKC_XV_ATTN_LINEAR_SWA;
    std::vector<GqaCase> cases(6);
    cases[0].id = "gqa_hd128_linear";
    cases[0].p = {1, 3, 3, 4, 2, 128, kLin, 0, 1, 0.08838834764831843};
    cases[1].id = "gqa_hd128_swa";
    cases[1].p = {1, 3, 5, 4, 1, 128, kSwa, 4, 1, 0.08838834764831843};
    cases[2].id = "gqa_hd256_linear";
    cases[2].p = {1, 2, 4, 4, 2, 256, kLin, 0, 1, 0.0625};
    cases[3].id = "gqa_hd256_swa";
    cases[3].p = {1, 2, 4, 2, 2, 256, kSwa, 3, 1, 0.0625};
    cases[4].id = "gqa_hd512_linear";
    cases[4].p = {1, 1, 3, 2, 1, 512, kLin, 0, 1, 0.044194173824159216};
    cases[5].id = "gqa_hd512_swa";
    cases[5].p = {1, 2, 3, 2, 1, 512, kSwa, 3, 1, 0.044194173824159216};
    return cases;
}

// The FP64 oracle, rerun on the loaded inputs, must reproduce golden_f64 (catches inputs and golden from different packs).
void check_golden_replay(const char* id, const std::vector<double>& golden, const std::vector<double>& replay,
                         uint32_t reduction_k) {
    ikc_xv_metrics_t m{};
    require_ok(ikc_xv_compare_f64_vs_f64(golden.data(), replay.data(), golden.size(), reduction_k,
                                         IKC_XV_PROFILE_STRICT_FP32_SAME_VENDOR, &m),
               std::string(id) + ": FP64 oracle replay vs golden_f64");
    require(m.rel_rms <= 1e-12, std::string(id) + ": FP64 oracle replay drifts from golden_f64");
}

void load_gqa(VectorDir& dir, GqaCase& c) {
    const auto& p = c.p;
    size_t q_elems = 0, kv_elems = 0;
    require_ok(ikc_xv_flash_gqa_validate(&p, &q_elems, &kv_elems), c.id);

    const uint32_t mode = IKC_XV_FLAG_CAUSAL | (p.mode == IKC_XV_ATTN_LINEAR_SWA ? IKC_XV_FLAG_LINEAR_SWA : 0u);
    const std::vector<uint32_t> q_dims{p.batch, p.q_len, p.num_q_heads, p.head_dim};
    const std::vector<uint32_t> kv_dims{p.batch, p.past_len + p.q_len, p.num_kv_heads, p.head_dim};
    constexpr auto kOp = IKC_XV_OP_FLASH_GQA;
    c.q = dir.load<float>(c.id, "q", kOp, IKC_XV_DTYPE_FP32, mode | IKC_XV_FLAG_INPUT, q_dims);
    c.k = dir.load<float>(c.id, "k", kOp, IKC_XV_DTYPE_FP32, mode | IKC_XV_FLAG_INPUT, kv_dims);
    c.v = dir.load<float>(c.id, "v", kOp, IKC_XV_DTYPE_FP32, mode | IKC_XV_FLAG_INPUT, kv_dims);
    c.golden = dir.load<double>(c.id, "golden_f64", kOp, IKC_XV_DTYPE_FP64, mode | IKC_XV_FLAG_GOLDEN_F64, q_dims);
    c.ref_f32 = dir.load<float>(c.id, "ref_f32", kOp, IKC_XV_DTYPE_FP32, mode | IKC_XV_FLAG_REF_F32, q_dims);

    std::vector<double> replay(q_elems);
    require_ok(ikc_xv_flash_gqa_oracle_f64(&p, c.q.data(), c.q.size(), c.k.data(), c.k.size(), c.v.data(), c.v.size(),
                                           replay.data(), replay.size()),
               c.id);
    check_golden_replay(c.id, c.golden, replay, p.head_dim);
}

void load_swiglu(VectorDir& dir, SwigluCase& c) {
    const auto& p = c.p;
    size_t act_elems = 0, gate_up_bytes = 0, down_bytes = 0;
    require_ok(ikc_xv_swiglu_q4k_validate(&p, &act_elems, &gate_up_bytes, &down_bytes), c.id);

    const std::vector<uint32_t> act{p.m, p.hidden_dim};
    const std::vector<uint32_t> gate_up{p.inter_dim, p.hidden_dim};
    const std::vector<uint32_t> down{p.hidden_dim, p.inter_dim};
    constexpr auto kOp = IKC_XV_OP_Q4K_SWIGLU;
    c.x = dir.load<float>(c.id, "x", kOp, IKC_XV_DTYPE_FP32, IKC_XV_FLAG_INPUT, act);
    c.residual = dir.load<float>(c.id, "residual", kOp, IKC_XV_DTYPE_FP32, IKC_XV_FLAG_INPUT, act);
    c.w_gate = dir.load<uint8_t>(c.id, "w_gate", kOp, IKC_XV_DTYPE_Q4_K, IKC_XV_FLAG_INPUT, gate_up);
    c.w_up = dir.load<uint8_t>(c.id, "w_up", kOp, IKC_XV_DTYPE_Q4_K, IKC_XV_FLAG_INPUT, gate_up);
    c.w_down = dir.load<uint8_t>(c.id, "w_down", kOp, IKC_XV_DTYPE_Q4_K, IKC_XV_FLAG_INPUT, down);
    c.golden = dir.load<double>(c.id, "golden_f64", kOp, IKC_XV_DTYPE_FP64, IKC_XV_FLAG_GOLDEN_F64, act);
    c.ref_f32 = dir.load<float>(c.id, "ref_f32", kOp, IKC_XV_DTYPE_FP32, IKC_XV_FLAG_REF_F32, act);

    std::vector<double> replay(act_elems);
    require_ok(ikc_xv_swiglu_q4k_oracle_f64(&p, c.x.data(), c.x.size(), c.residual.data(), c.residual.size(),
                                            c.w_gate.data(), c.w_gate.size(), c.w_up.data(), c.w_up.size(),
                                            c.w_down.data(), c.w_down.size(), replay.data(), replay.size()),
               c.id);
    check_golden_replay(c.id, c.golden, replay, std::max(p.hidden_dim, p.inter_dim));
}

// The kernel's binary16 decoder must be bit-identical to the oracle's for every input.
void check_fp16_helper() {
    for (uint32_t h = 0; h <= 0xFFFFu; ++h) {
        const uint16_t h16 = static_cast<uint16_t>(h);
        const float ours = fp16_to_f32(h16);
        const float oracle = ikc_xv_fp16_to_f32(h16);
        require(std::memcmp(&ours, &oracle, sizeof(float)) == 0, "fp16_to_f32 differs from oracle at " + std::to_string(h));
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Host: running and grading
// ---------------------------------------------------------------------------------------------------------------------

std::vector<float> run_gqa(sycl::queue& queue, const GqaCase& c) {
    DeviceBuf<float> q(queue, c.q), k(queue, c.k), v(queue, c.v), out(queue, nan_fill(c.golden.size()));
    switch (c.p.head_dim) {
        case 128: launch_gqa<128>(queue, c.p, q.get(), k.get(), v.get(), out.get()); break;
        case 256: launch_gqa<256>(queue, c.p, q.get(), k.get(), v.get(), out.get()); break;
        case 512: launch_gqa<512>(queue, c.p, q.get(), k.get(), v.get(), out.get()); break;
        default: throw std::runtime_error("unsupported head_dim");
    }
    return out.read();
}

std::vector<float> run_swiglu(sycl::queue& queue, const SwigluCase& c) {
    const auto& p = c.p;
    const size_t h_elems = static_cast<size_t>(p.m) * p.inter_dim;
    DeviceBuf<float> x(queue, c.x), residual(queue, c.residual);
    DeviceBuf<uint8_t> w_gate(queue, c.w_gate), w_up(queue, c.w_up), w_down(queue, c.w_down);
    DeviceBuf<float> h(queue, nan_fill(h_elems)), out(queue, nan_fill(c.golden.size()));
    launch(queue, h_elems,
           Q4kSwigluGateUpXe2Sg16Kernel{x.get(), w_gate.get(), w_up.get(), h.get(), p.hidden_dim, p.inter_dim});
    launch(queue, c.golden.size(),
           Q4kSwigluResXe2Sg16Kernel{h.get(), residual.get(), w_down.get(), out.get(), p.hidden_dim, p.inter_dim});
    return out.read();
}

// Maps floats to integers so that adjacent finite values differ by 1 (+0 and -0 are equal).
int64_t ulp_index(float f) {
    const int32_t i = std::bit_cast<int32_t>(f);
    return i >= 0 ? int64_t{i} : int64_t{std::numeric_limits<int32_t>::min()} - i;
}

bool grade_profile(const char* label, ikc_xv_profile_id_t profile, const std::vector<float>& got,
                   const std::vector<double>& golden, uint32_t reduction_k) {
    ikc_xv_metrics_t m{};
    const ikc_xv_status_t st =
        ikc_xv_compare_f64_vs_f32(golden.data(), got.data(), golden.size(), reduction_k, profile, &m);
    if (st != IKC_XV_OK && st != IKC_XV_ERR_TOLERANCE) {
        // Metrics are not populated for these errors (for example, a NaN in the GPU output).
        std::printf("  %-24s FAIL (%s, no metrics)\n", label, ikc_xv_status_str(st));
        return false;
    }
    const bool pass = st == IKC_XV_OK && m.passed == 1;
    std::printf("  %-24s %s max_abs=%.9e rel_rms=%.9e sqnr_db=%.4f max_bound_ratio=%.9e bad=%u/%zu\n", label,
                pass ? "PASS" : "FAIL", m.max_abs, m.rel_rms, m.sqnr_db, m.max_bound_ratio, m.bad_count, golden.size());
    return pass;
}

// Only the strict profile decides the result. xe2_dpas and ref_f32 are printed for information.
bool grade(const char* id, const std::vector<float>& got, const std::vector<double>& golden,
           const std::vector<float>& ref_f32, uint32_t reduction_k) {
    std::printf("[%s] n=%zu reduction_k=%u\n", id, golden.size(), reduction_k);
    const bool strict =
        grade_profile("strict_fp32_same_vendor", IKC_XV_PROFILE_STRICT_FP32_SAME_VENDOR, got, golden, reduction_k);
    grade_profile("xe2_dpas", IKC_XV_PROFILE_XE2_DPAS, got, golden, reduction_k);

    double max_abs = 0.0;
    int64_t max_ulp = 0;
    size_t exact = 0, nonfinite = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!sycl::isfinite(got[i])) {
            ++nonfinite;
            continue;
        }
        max_abs = std::max(max_abs, std::abs(static_cast<double>(got[i]) - static_cast<double>(ref_f32[i])));
        const int64_t ulp = std::abs(ulp_index(got[i]) - ulp_index(ref_f32[i]));
        max_ulp = std::max(max_ulp, ulp);
        exact += ulp == 0;
    }
    std::printf("  %-24s info max_abs=%.9e max_ulp=%lld exact=%zu/%zu nonfinite=%zu\n", "vs ref_f32", max_abs,
                static_cast<long long>(max_ulp), exact, got.size(), nonfinite);
    std::printf("  => %s %s\n", id, strict ? "PASS" : "FAIL");
    return strict;
}

void print_and_check_device(const sycl::device& dev) {
    namespace info = sycl::info::device;
    const auto sg_sizes = dev.get_info<info::sub_group_sizes>();
    const uint32_t vendor = dev.get_info<info::vendor_id>();
    uint32_t device_id = 0;
    if (dev.has(sycl::aspect::ext_intel_device_id)) {
        device_id = static_cast<uint32_t>(dev.get_info<sycl::ext::intel::info::device::device_id>());
    }

    std::printf("device: %s\n", dev.get_info<info::name>().c_str());
    std::printf("driver: %s\n", dev.get_info<info::driver_version>().c_str());
    std::printf("vendor_id=0x%04X device_id=0x%04X max_compute_units=%u sub_group_sizes=[", vendor, device_id,
                static_cast<unsigned>(dev.get_info<info::max_compute_units>()));
    for (size_t i = 0; i < sg_sizes.size(); ++i) std::printf("%s%zu", i ? "," : "", static_cast<size_t>(sg_sizes[i]));
    std::printf("]\n");

    // The PASS line names the B70, so no other GPU may print it.
    require(vendor == 0x8086u && device_id == kB70DeviceId, "selected GPU is not an Arc Pro B70 (8086:E223)");
    require(std::find(sg_sizes.begin(), sg_sizes.end(), size_t{kSg}) != sg_sizes.end(), "GPU does not support SG16");
}

int run(const std::filesystem::path& vectors_dir) {
    check_fp16_helper();

    // Load and validate everything before touching the GPU.
    VectorDir dir(vectors_dir);
    std::vector<GqaCase> gqa = gqa_cases();
    for (GqaCase& c : gqa) load_gqa(dir, c);
    SwigluCase swiglu{};
    swiglu.id = "q4k_swiglu_m3_h256_i256";
    swiglu.p = {3, 256, 256};
    load_swiglu(dir, swiglu);
    require(gqa.size() + 1 == kCaseCount && dir.files_loaded() == kFileCount, "expected 7 cases and 37 vector files");
    std::printf("vectors: %s (%zu cases, %zu files validated, golden_f64 replayed)\n", vectors_dir.string().c_str(),
                kCaseCount, dir.files_loaded());

    const auto on_async_error = [](sycl::exception_list errors) {
        for (const std::exception_ptr& e : errors) std::rethrow_exception(e);
    };
    sycl::queue queue(sycl::gpu_selector_v, on_async_error, sycl::property_list{sycl::property::queue::in_order()});
    print_and_check_device(queue.get_device());

    size_t passed = 0;
    for (const GqaCase& c : gqa) passed += grade(c.id, run_gqa(queue, c), c.golden, c.ref_f32, c.p.head_dim);
    passed += grade(swiglu.id, run_swiglu(queue, swiglu), swiglu.golden, swiglu.ref_f32,
                    std::max(swiglu.p.hidden_dim, swiglu.p.inter_dim));

    const bool all = passed == kCaseCount;
    std::printf("IKCXV01_B70_SG16_%s %zu/%zu\n", all ? "PASS" : "FAIL", passed, kCaseCount);
    return all ? 0 : 1;
}

}  // namespace ikcxv_b70

int main(int argc, char** argv) {
    std::filesystem::path vectors_dir = "/tmp/w7_kits/ikc/ikc_cross_vendor_vectors/vectors";
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--vectors-dir") == 0 && i + 1 < argc) {
            vectors_dir = argv[++i];
        } else {
            std::fprintf(stderr, "usage: %s [--vectors-dir <dir>]\n", argv[0]);
            return 2;
        }
    }
    try {
        return ikcxv_b70::run(vectors_dir);
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "IKCXV01_B70_SG16_ERROR sycl::exception: %s\n", e.what());
    } catch (const std::exception& e) {
        std::fprintf(stderr, "IKCXV01_B70_SG16_ERROR %s\n", e.what());
    }
    return 2;
}
