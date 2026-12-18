#pragma once
// DeepSeek-V4.1 DSpark draft core: standalone, no gguf.hpp /
// device.hpp / xe2_gemv.hpp coupling. Compiles under -DB70_SHARED_HOST_ONLY (CPU
// parser, partition and oracles) and under SYCL (adds the device kernels).
//
// References (llama.cpp b12588-dsv41, 2026-11-08):
//   src/models/dflash.cpp::build_dspark_markov_head (non-RNN head, no d2t, one block,
//     sample_from_anchor = true) and graph_dsv41 (target taps 37/38/39 concatenated).
//   ggml-cpu/vec.h ggml_vec_argmax_f32: running MAX, idx updated on equality, so the
//     LAST index of the maximum wins. Both argmax paths here follow that rule.
//
// Markov head, step i = 0..M-1 (M = block_drafts <= dflash.block_size), prev_0 = anchor:
//   w1p      = bf16 -> f32 (markov_w1[prev_i, 0..255])
//   col[i,v] = base[i,v] + dot(markov_w2[v, 0..255], w1p)
//   conf[i]  = sigmoid(dot(conf_proj[0..5375], concat(hc_out[i, 0..5119], w1p)))
//   prev_i+1 = draft[i] = argmax_v col[i, v]
// BF16 x BF16 products are exact in FP32 (ggml converts the F32 w1p row back to BF16
// losslessly), so only the summation order is a choice. CPU oracle and device kernels
// share one fixed order: lane l of 16 sums its slice sequentially, then an xor
// butterfly 8,4,2,1 combines the lanes (b70::dsv41_mxfp4::butterfly16).
//
// Host memory: ordinary pageable buffers supplied by the caller; file reads are
// bounded pread calls (MappedFile::read_at) and the page cache for each read range is
// dropped afterwards (release_pages). No pinned or USM-host memory anywhere.

#if __has_include("runtime/platform.hpp")
#include "runtime/platform.hpp"
#else
#include "../../include/runtime/platform.hpp"
#endif
#if __has_include("kernels/quant/xe2_dsv41_mxfp4.hpp")
#include "kernels/quant/xe2_dsv41_mxfp4.hpp"
#else
#include "../../include/kernels/quant/xe2_dsv41_mxfp4.hpp"
#endif
#if __has_include("kernels/attention/xe2_dsv41_attn.hpp")
#include "kernels/attention/xe2_dsv41_attn.hpp"
#else
#include "../../include/kernels/attention/xe2_dsv41_attn.hpp"
#endif
#if __has_include("kernels/attention/xe2_dsv41_tree_attn.hpp")
#include "kernels/attention/xe2_dsv41_tree_attn.hpp"
#else
#include "../../include/kernels/attention/xe2_dsv41_tree_attn.hpp"
#endif
#if __has_include("runtime/dsv41_ep.hpp")
#include "runtime/dsv41_ep.hpp"
#else
#include "../../include/runtime/dsv41_ep.hpp"
#endif

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace b70::dsv41_dspark {

inline constexpr int kHidden = 5120;
inline constexpr int kFfn = 2304;
inline constexpr int kExperts = 128;
inline constexpr int kExpertsUsed = 3;
inline constexpr int kStages = 3;
inline constexpr int kBlockSize = 5;
inline constexpr int kSwa = 128;
inline constexpr int kHeads = 64;
inline constexpr int kHeadDim = 512;
inline constexpr int kRopeDim = 64;
inline constexpr int kQLora = 1280;
inline constexpr int kQDim = kHeads * kHeadDim;
inline constexpr int kOGroups = 8;
inline constexpr int kOLora = 1024;
inline constexpr int kOGroupIn = kQDim / kOGroups;
inline constexpr int kOCat = kOGroups * kOLora;
static_assert(kRopeDim == dsv41_attn::kRopeDim && kHeadDim == 2 * dsv41_attn::detail::kWG);
inline constexpr int kMarkovRank = 256;
inline constexpr int kVocab = 129280;
inline constexpr int kConfIn = kHidden + kMarkovRank;  // 5376
inline constexpr int kTaps = 3;
inline constexpr int kTapWidth = kTaps * kHidden;      // 15360
inline constexpr int kMaskToken = 128799;
inline constexpr int32_t kInvalidProposal = -1;
inline constexpr std::array<int, kTaps> kTargetLayers = {37, 38, 39};
inline constexpr int kSubGroup = 16;
inline constexpr int kRankPerLane = kMarkovRank / kSubGroup;
static_assert(kMarkovRank % kSubGroup == 0 && kConfIn == 5376 && kTapWidth == 15360);

inline constexpr uint32_t kGgmlF32 = 0, kGgmlQ8_0 = 8, kGgmlQ6_K = 14, kGgmlIQ2_XXS = 16, kGgmlBF16 = 30;
inline constexpr uint32_t kGgmlMxfp4 = uint32_t(b70::dsv41_mxfp4::kTypeMxfp4);
// kKvCount / kCountQ8_0 / kCountBF16 are the 1017 file's values (kept for existing tests). Wave-20J: the parser
// accepts any KV count in [kMinKvCount, kMaxKvCount] (1214 has 54: no general.base_model.*) and 27 dense + Markov
// tensors in any Q8_0 / BF16 mix for MXFP4 drafts. MRE has nine IQ2_XXS banks and mixed Q6_K / Q8_0
// projections. Markov weights are always BF16.
inline constexpr uint64_t kTensorCount = 78, kKvCount = 57, kMinKvCount = 20, kMaxKvCount = 10000;
inline constexpr int kCountMxfp4 = 9, kCountQ8_0 = 25, kCountF32 = 42, kCountBF16 = 2;
inline constexpr int kCountDense = kCountQ8_0 + kCountBF16;

// ---------------------------------------------------------------------------
// Six-rank expert partition 22/22/21/21/21/21.
inline constexpr int kRanks = 6;
inline constexpr std::array<int, kRanks> kRankExperts = {22, 22, 21, 21, 21, 21};

constexpr int rank_expert_count(int r) {
    if (r < 0 || r >= kRanks) throw std::out_of_range("dspark: rank out of range");
    return kRankExperts[size_t(r)];
}
constexpr int rank_expert_begin(int r) {
    if (r < 0 || r > kRanks) throw std::out_of_range("dspark: rank out of range");
    int begin = 0;
    for (int i = 0; i < r; ++i) begin += kRankExperts[size_t(i)];
    return begin;
}
constexpr int rank_of_expert(int e) {
    if (e < 0 || e >= kExperts) throw std::out_of_range("dspark: expert out of range");
    for (int r = 0; r < kRanks; ++r)
        if (e < rank_expert_begin(r) + kRankExperts[size_t(r)]) return r;
    throw std::logic_error("dspark: partition does not cover expert");
}
constexpr int local_expert_index(int e) { return e - rank_expert_begin(rank_of_expert(e)); }
static_assert(rank_expert_begin(kRanks) == kExperts, "partition must sum to 128 experts");
static_assert(rank_of_expert(21) == 0 && rank_of_expert(22) == 1 && rank_of_expert(44) == 2);
static_assert(rank_of_expert(127) == 5 && local_expert_index(127) == 20 && rank_expert_begin(5) == 107);

// Wave-22U: N-rank EP (1..8 cards). The drafter's expert split comes from
// Dsv41PlacementPlan::dspark_exp_offset; the six-rank partition above is its EP6 view.
inline constexpr int kMaxRanks = dsv41_ep::kMaxEpRanks;
static_assert(kMaxRanks >= kRanks && kMaxRanks == 8);

// ---------------------------------------------------------------------------
// Minimal GGUF v3 header parser.
struct TensorInfo {
    std::string name;
    uint32_t type = 0;
    uint32_t n_dims = 0;
    std::array<uint64_t, 4> ne{1, 1, 1, 1};
    uint64_t offset = 0;       // relative to data_start
    uint64_t file_offset = 0;  // absolute
    uint64_t row_bytes = 0;    // bytes per ne0 row
    uint64_t n_rows = 0;       // ne1 * ne2 * ne3
    uint64_t nbytes = 0;
};

using DsparkTensorInfo = TensorInfo;

inline constexpr bool type_block(uint32_t type, uint64_t& elems, uint64_t& bytes) {
    switch (type) {
        case kGgmlF32: elems = 1; bytes = 4; return true;
        case kGgmlBF16: elems = 1; bytes = 2; return true;
        case kGgmlQ8_0: elems = 32; bytes = 34; return true;
        case kGgmlQ6_K: elems = 256; bytes = 210; return true;
        case kGgmlIQ2_XXS: elems = 256; bytes = 66; return true;
        case kGgmlMxfp4: elems = 32; bytes = 17; return true;
        default: return false;
    }
}

namespace detail {

[[noreturn]] inline void fail(const std::string& what) { throw std::runtime_error("dspark gguf: " + what); }

inline uint64_t mul_checked(uint64_t a, uint64_t b, const char* what) {
    if (a && b > UINT64_MAX / a) fail(std::string("overflow in ") + what);
    return a * b;
}

// Buffered forward reader over bounded pread calls (1 MiB window) or memory bytes.
class Cursor {
public:
    explicit Cursor(const MappedFile& f) : f_(&f), fsize_(f.size) {}
    Cursor(const uint8_t* data, uint64_t size) : mem_(data), fsize_(size) {}
    uint64_t pos() const { return pos_; }

    template <typename T>
    T get() {
        T v;
        std::memcpy(&v, need(sizeof(T)), sizeof(T));
        pos_ += sizeof(T);
        return v;
    }
    std::string str(uint64_t cap = kMaxString) {
        const uint64_t n = get<uint64_t>();
        if (n > cap) fail("string length " + std::to_string(n) + " exceeds cap at offset " + std::to_string(pos_));
        if (n > fsize_ || pos_ > fsize_ - n) fail("string past end of file");
        std::string s(size_t(n), '\0');
        uint64_t done = 0;
        while (done < n) {
            const size_t take = size_t(std::min<uint64_t>(n - done, kWindow));
            std::memcpy(s.data() + done, need(take), take);
            pos_ += take;
            done += take;
        }
        return s;
    }
    void skip(uint64_t n) {
        if (n > fsize_ || pos_ > fsize_ - n) fail("skip past end of file");
        pos_ += n;
    }
    void skip_str() { skip(check_len(get<uint64_t>())); }

private:
    static constexpr uint64_t kWindow = 1u << 20;
    static constexpr uint64_t kMaxString = 64u << 20;
    static uint64_t check_len(uint64_t n) {
        if (n > kMaxString) fail("string length exceeds cap");
        return n;
    }
    const uint8_t* need(size_t n) {
        if (n > fsize_ || pos_ > fsize_ - n) fail("read past end of file");
        if (mem_) return mem_ + pos_;
        if (!f_) fail("null source");
        if (pos_ < buf_off_ || pos_ + n > buf_off_ + buf_.size()) {
            const uint64_t len = std::min<uint64_t>(std::max<uint64_t>(n, kWindow), fsize_ - pos_);
            buf_.resize(size_t(len));
            f_->read_at(buf_.data(), size_t(len), pos_);
            buf_off_ = pos_;
        }
        return buf_.data() + (pos_ - buf_off_);
    }
    const MappedFile* f_ = nullptr;
    const uint8_t* mem_ = nullptr;
    uint64_t fsize_ = 0;
    uint64_t pos_ = 0;
    uint64_t buf_off_ = 0;
    std::vector<uint8_t> buf_;
};

inline uint64_t scalar_size(uint32_t t) {
    switch (t) {
        case 0: case 1: case 7: return 1;
        case 2: case 3: return 2;
        case 4: case 5: case 6: return 4;
        case 10: case 11: case 12: return 8;
        default: return 0;
    }
}

inline int64_t read_int(Cursor& c, uint32_t t, const std::string& key) {
    switch (t) {
        case 0: return c.get<uint8_t>();
        case 1: return c.get<int8_t>();
        case 2: return c.get<uint16_t>();
        case 3: return c.get<int16_t>();
        case 4: return c.get<uint32_t>();
        case 5: return c.get<int32_t>();
        case 7: return c.get<uint8_t>() ? 1 : 0;
        case 10: {
            const uint64_t v = c.get<uint64_t>();
            if (v > uint64_t(INT64_MAX)) fail(key + " out of range");
            return int64_t(v);
        }
        case 11: return c.get<int64_t>();
        default: fail(key + ": expected an integer or bool, type " + std::to_string(t));
    }
}

inline double read_float(Cursor& c, uint32_t t, const std::string& key) {
    if (t == 6) return c.get<float>();
    if (t == 12) return c.get<double>();
    fail(key + ": expected a float, type " + std::to_string(t));
}

}  // namespace detail

// IQ2_XXS starts with an FP16 scale. Q6_K ends with one. Both permit signed scales.
inline void validate_mre_scales(uint32_t type, const uint8_t* data, size_t bytes, const std::string& name) {
    uint64_t elems = 0, block = 0;
    if ((type != kGgmlIQ2_XXS && type != kGgmlQ6_K) || !type_block(type, elems, block) ||
        bytes % block || (!data && bytes))
        detail::fail(name + ": invalid scale validation range");
    const size_t high_byte = type == kGgmlIQ2_XXS ? 1 : block - 1;
    for (size_t off = 0; off < bytes; off += block)
        if ((data[off + high_byte] & 0x7cu) == 0x7cu)
            detail::fail(name + ": nonfinite FP16 scale");
}

// Weight ranges only. Arena adds device alignment, scratch and reserve separately.
// All nine banks have the same expert stride, even though down transposes K and N.
struct DsparkPlan {
    struct Slice {
        int count;
        uint64_t offset, bytes;  // relative to each bank
    };
    uint32_t expert_type;
    uint64_t expert_bytes;
    std::array<Slice, kRanks> ranks;  // EP6 view (22/22/21/21/21/21), kept for every plan
    uint64_t owner_bytes;  // non-routed weights, stored once on the head owner
    // Wave-22U: the split actually used by the drafter. Slices 0..n_ranks-1 are
    // contiguous and cover all 128 experts; the rest are zero.
    int n_ranks = 0;
    std::array<Slice, kMaxRanks> slices{};
};

struct DsparkHeader;
inline DsparkPlan build_dspark_plan(const DsparkHeader& h);
inline DsparkPlan build_dspark_plan(const DsparkHeader& h, const dsv41_ep::Dsv41PlacementPlan& ep_plan);

struct DsparkHeader {
    std::filesystem::path path;
    uint64_t file_size = 0;
    uint32_t version = 0;
    uint64_t n_kv = 0;
    uint64_t alignment = 32;
    uint64_t header_end = 0;
    uint64_t data_start = 0;
    std::string architecture;
    int64_t block_count = -1, embedding_length = -1, feed_forward_length = -1;
    int64_t expert_count = -1, expert_used_count = -1, expert_feed_forward_length = -1;
    int64_t expert_shared_count = -1, block_size = -1, mask_token_id = -1;
    double expert_weights_scale = 0.0;
    std::vector<int64_t> target_layers;
    int sample_from_anchor = -1, has_confidence_head = -1;
    uint64_t n_tokens = 0, n_merges = 0;
    std::vector<TensorInfo> tensors;
    std::unordered_map<std::string, size_t> index;
    int count_q6_k = 0, count_iq2_xxs = 0;
    int count_mxfp4 = 0, count_q8_0 = 0, count_f32 = 0, count_bf16 = 0;

    const TensorInfo& tensor(std::string_view name) const {
        const auto it = index.find(std::string(name));
        if (it == index.end()) throw std::out_of_range("dspark gguf: missing tensor " + std::string(name));
        return tensors[it->second];
    }

    static DsparkHeader parse(const MappedFile& f, const std::filesystem::path& p) {
        detail::Cursor c(f);
        return parse_cursor(c, f.size, p);
    }

    static DsparkHeader parse_bytes(const uint8_t* data, size_t size, const std::filesystem::path& p = "<memory>") {
        if (size && !data) detail::fail("null buffer");
        detail::Cursor c(data, uint64_t(size));
        return parse_cursor(c, uint64_t(size), p);
    }

    static DsparkHeader parse(const std::filesystem::path& p) {
        MappedFile f(p.string(), true);
        return parse(f, p);
    }

private:
    static DsparkHeader parse_cursor(detail::Cursor& c, uint64_t file_size, const std::filesystem::path& p) {
        using detail::fail;
        DsparkHeader h;
        h.path = p;
        h.file_size = file_size;
        if (c.get<uint32_t>() != 0x46554747u) fail("bad magic");
        h.version = c.get<uint32_t>();
        if (h.version != 3) fail("expected GGUF v3, got v" + std::to_string(h.version));
        const uint64_t n_tensors = c.get<uint64_t>();
        h.n_kv = c.get<uint64_t>();
        if (n_tensors != kTensorCount) fail("expected 78 tensors, got " + std::to_string(n_tensors));
        if (h.n_kv < kMinKvCount || h.n_kv > kMaxKvCount)
            fail("expected " + std::to_string(kMinKvCount) + ".." + std::to_string(kMaxKvCount) + " KVs, got " +
                 std::to_string(h.n_kv));

        std::unordered_set<std::string> seen_keys;
        seen_keys.reserve(size_t(h.n_kv));
        for (uint64_t i = 0; i < h.n_kv; ++i) {
            const std::string key = c.str(4096);
            if (key.empty()) fail("empty KV key at index " + std::to_string(i));
            if (!seen_keys.emplace(key).second) fail("duplicate KV key " + key);
            const uint32_t t = c.get<uint32_t>();
            auto as_int = [&](int64_t& dst) { dst = detail::read_int(c, t, key); };
            if (key == "general.architecture" && t == 8) h.architecture = c.str(4096);
            else if (key == "general.alignment") {
                if (t != 4) fail("general.alignment must be uint32");
                const uint32_t a = c.get<uint32_t>();
                if (a == 0 || (a & (a - 1)) != 0) fail("bad general.alignment");
                h.alignment = uint64_t(a);
            }
            else if (key == "dflash.block_count") as_int(h.block_count);
            else if (key == "dflash.embedding_length") as_int(h.embedding_length);
            else if (key == "dflash.feed_forward_length") as_int(h.feed_forward_length);
            else if (key == "dflash.expert_count") as_int(h.expert_count);
            else if (key == "dflash.expert_used_count") as_int(h.expert_used_count);
            else if (key == "dflash.expert_feed_forward_length") as_int(h.expert_feed_forward_length);
            else if (key == "dflash.expert_shared_count") as_int(h.expert_shared_count);
            else if (key == "dflash.attention.sliding_window") {
                if (detail::read_int(c, t, key) != kSwa) fail(key + ": expected 128");
            }
            else if (key == "dflash.block_size") as_int(h.block_size);
            else if (key == "tokenizer.ggml.mask_token_id") as_int(h.mask_token_id);
            else if (key == "dflash.expert_weights_scale") h.expert_weights_scale = detail::read_float(c, t, key);
            else if (key == "dflash.sample_from_anchor" && t == 7) h.sample_from_anchor = c.get<uint8_t>() ? 1 : 0;
            else if (key == "dflash.has_confidence_head" && t == 7) h.has_confidence_head = c.get<uint8_t>() ? 1 : 0;
            else if (t == 9) {
                const uint32_t et = c.get<uint32_t>();
                const uint64_t n = c.get<uint64_t>();
                if (key == "dflash.target_layers") {
                    if (et == 8) fail("dflash.target_layers: expected integer array");
                    if (n > 64) fail("target_layers too long");
                    h.target_layers.clear();
                    for (uint64_t j = 0; j < n; ++j) h.target_layers.push_back(detail::read_int(c, et, key));
                } else if (et == 8) {
                    if (n > (uint64_t(1) << 24)) fail(key + ": string array too long");
                    for (uint64_t j = 0; j < n; ++j) c.skip_str();
                    if (key == "tokenizer.ggml.tokens") h.n_tokens = n;
                    if (key == "tokenizer.ggml.merges") h.n_merges = n;
                } else {
                    const uint64_t es = detail::scalar_size(et);
                    if (!es) fail(key + ": unsupported array element type " + std::to_string(et));
                    c.skip(detail::mul_checked(es, n, key.c_str()));
                }
            } else if (t == 8) {
                c.skip_str();
            } else {
                const uint64_t es = detail::scalar_size(t);
                if (!es) fail(key + ": unsupported value type " + std::to_string(t));
                c.skip(es);
            }
        }

        auto need_eq = [](int64_t got, int64_t want, const char* key) {
            if (got != want) fail(std::string(key) + " = " + std::to_string(got) + ", expected " + std::to_string(want));
        };
        if (h.architecture != "dflash") fail("general.architecture is '" + h.architecture + "', expected dflash");
        need_eq(h.block_count, kStages, "dflash.block_count");
        need_eq(h.embedding_length, kHidden, "dflash.embedding_length");
        need_eq(h.feed_forward_length, kFfn, "dflash.feed_forward_length");
        need_eq(h.expert_count, kExperts, "dflash.expert_count");
        need_eq(h.expert_used_count, kExpertsUsed, "dflash.expert_used_count");
        need_eq(h.expert_feed_forward_length, kFfn, "dflash.expert_feed_forward_length");
        need_eq(h.expert_shared_count, 1, "dflash.expert_shared_count");
        need_eq(h.block_size, kBlockSize, "dflash.block_size");
        need_eq(h.mask_token_id, kMaskToken, "tokenizer.ggml.mask_token_id");
        need_eq(h.sample_from_anchor, 1, "dflash.sample_from_anchor");
        need_eq(h.has_confidence_head, 1, "dflash.has_confidence_head");
        need_eq(int64_t(h.n_tokens), kVocab, "len(tokenizer.ggml.tokens)");
        if (h.expert_weights_scale != 1.5) fail("dflash.expert_weights_scale != 1.5");
        if (h.target_layers != std::vector<int64_t>(kTargetLayers.begin(), kTargetLayers.end()))
            fail("dflash.target_layers != [37, 38, 39]");

        h.tensors.reserve(size_t(n_tensors));
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorInfo t;
            t.name = c.str(256);
            t.n_dims = c.get<uint32_t>();
            if (t.n_dims < 1 || t.n_dims > 4) fail(t.name + ": bad n_dims");
            for (uint32_t d = 0; d < t.n_dims; ++d) {
                t.ne[d] = c.get<uint64_t>();
                if (t.ne[d] == 0 || t.ne[d] > uint64_t(std::numeric_limits<int64_t>::max()))
                    fail(t.name + ": invalid dimension");
            }
            t.type = c.get<uint32_t>();
            t.offset = c.get<uint64_t>();
            uint64_t be = 0, bb = 0;
            if (!type_block(t.type, be, bb)) fail(t.name + ": unexpected type " + std::to_string(t.type));
            if (t.ne[0] % be) fail(t.name + ": ne0 not a multiple of the block size");
            t.row_bytes = detail::mul_checked(t.ne[0] / be, bb, "row_bytes");
            t.n_rows = detail::mul_checked(detail::mul_checked(t.ne[1], t.ne[2], "rows"), t.ne[3], "rows");
            t.nbytes = detail::mul_checked(t.row_bytes, t.n_rows, "nbytes");
            if (t.offset % h.alignment) fail(t.name + ": misaligned offset");
            if (!h.index.emplace(t.name, h.tensors.size()).second) fail("duplicate tensor " + t.name);
            switch (t.type) {
                case kGgmlMxfp4: ++h.count_mxfp4; break;
                case kGgmlQ8_0: ++h.count_q8_0; break;
                case kGgmlF32: ++h.count_f32; break;
                case kGgmlBF16: ++h.count_bf16; break;
                case kGgmlQ6_K: ++h.count_q6_k; break;
                case kGgmlIQ2_XXS: ++h.count_iq2_xxs; break;
                default: fail(t.name + ": unsupported type");
            }
            h.tensors.push_back(std::move(t));
        }
        h.header_end = c.pos();
        h.data_start = (h.header_end + h.alignment - 1) / h.alignment * h.alignment;

        std::vector<size_t> order(h.tensors.size());
        for (size_t i = 0; i < order.size(); ++i) order[i] = i;
        std::sort(order.begin(), order.end(),
                  [&](size_t a, size_t b) { return h.tensors[a].offset < h.tensors[b].offset; });
        uint64_t end = 0;
        for (size_t i : order) {
            TensorInfo& t = h.tensors[i];
            if (t.offset < end) fail(t.name + ": overlaps the previous tensor");
            if (h.data_start > h.file_size || t.offset > h.file_size - h.data_start ||
                t.nbytes > h.file_size - h.data_start - t.offset)
                fail(t.name + ": extends past end of file");
            t.file_offset = h.data_start + t.offset;
            end = t.offset + t.nbytes;
        }

        need_eq(h.count_mxfp4 + h.count_iq2_xxs, kCountMxfp4, "routed expert tensor count");
        need_eq(h.count_f32, kCountF32, "F32 tensor count");
        need_eq(h.count_q8_0 + h.count_q6_k + h.count_bf16, kCountDense, "dense+Markov tensor count");
        if (h.count_bf16 < kCountBF16) fail("missing BF16 Markov weights");
        (void)build_dspark_plan(h);
        return h;
    }
};

inline uint64_t checked_expert_bytes(const TensorInfo& t) {
    if ((t.type != kGgmlMxfp4 && t.type != kGgmlIQ2_XXS) || t.n_dims != 3 || t.ne[2] != kExperts ||
        t.ne[3] != 1 || !((t.ne[0] == kHidden && t.ne[1] == kFfn) || (t.ne[0] == kFfn && t.ne[1] == kHidden)))
        throw std::invalid_argument("dspark: not an expert bank: " + t.name);
    uint64_t be = 0, bb = 0;
    if (!type_block(t.type, be, bb) || t.row_bytes != t.ne[0] / be * bb ||
        t.n_rows != t.ne[1] * kExperts || t.nbytes != t.row_bytes * t.n_rows)
        throw std::invalid_argument("dspark: invalid expert stride: " + t.name);
    return t.row_bytes * t.ne[1];
}

inline DsparkPlan build_dspark_plan(const DsparkHeader& h) {
    using detail::fail;
    DsparkPlan plan{};
    const auto& first = h.tensor("blk.0.ffn_gate_exps.weight");
    plan.expert_type = first.type;
    plan.expert_bytes = checked_expert_bytes(first);
    const bool mre = plan.expert_type == kGgmlIQ2_XXS;
    for (int r = 0; r < kRanks; ++r) {
        const int count = rank_expert_count(r);
        plan.ranks[size_t(r)] = {count, rank_expert_begin(r) * plan.expert_bytes, count * plan.expert_bytes};
        plan.slices[size_t(r)] = plan.ranks[size_t(r)];
    }
    plan.n_ranks = kRanks;

    auto expect = [&](const std::string& name, uint32_t type, std::array<uint64_t, 4> ne, uint32_t dims = 0) {
        const TensorInfo& t = h.tensor(name);
        if (t.type != type || t.ne != ne || (dims && t.n_dims != dims))
            fail(name + ": unexpected type or shape");
        if (t.file_offset > h.file_size || t.nbytes > h.file_size - t.file_offset)
            fail(name + ": extends past end of file");
        if (type == plan.expert_type) {
            if (checked_expert_bytes(t) != plan.expert_bytes) fail(name + ": inconsistent expert stride");
        } else {
            plan.owner_bytes += t.nbytes;
        }
    };
    // Match by tensor role, never by filename, general.file_type or counts alone.
    auto dense = [&](const std::string& name, uint64_t K, uint64_t N, uint32_t mre_type) {
        const uint32_t type = h.tensor(name).type;
        if (mre ? type != mre_type : (type != kGgmlQ8_0 && type != kGgmlBF16))
            fail(name + ": unexpected dense type");
        expect(name, type, {K, N, 1, 1}, 2);
    };
    for (int b = 0; b < kStages; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        expect(p + "ffn_gate_exps.weight", plan.expert_type, {kHidden, kFfn, kExperts, 1}, 3);
        expect(p + "ffn_up_exps.weight", plan.expert_type, {kHidden, kFfn, kExperts, 1}, 3);
        expect(p + "ffn_down_exps.weight", plan.expert_type, {kFfn, kHidden, kExperts, 1}, 3);
        dense(p + "attn_q_a.weight", kHidden, kQLora, kGgmlQ8_0);
        dense(p + "attn_q_b.weight", kQLora, kQDim, kGgmlQ6_K);
        dense(p + "attn_kv.weight", kHidden, kHeadDim, kGgmlQ8_0);
        dense(p + "attn_output_a.weight", kOGroupIn, kOCat, kGgmlQ6_K);
        dense(p + "attn_output_b.weight", kOCat, kHidden, kGgmlQ6_K);
        dense(p + "ffn_gate_shexp.weight", kHidden, kFfn, kGgmlQ6_K);
        dense(p + "ffn_up_shexp.weight", kHidden, kFfn, kGgmlQ6_K);
        dense(p + "ffn_down_shexp.weight", kFfn, kHidden, kGgmlQ8_0);
        expect(p + "attn_sinks.weight", kGgmlF32, {kHeads, 1, 1, 1});
        expect(p + "attn_norm.weight", kGgmlF32, {kHidden, 1, 1, 1});
        expect(p + "attn_q_a_norm.weight", kGgmlF32, {kQLora, 1, 1, 1});
        expect(p + "attn_kv_a_norm.weight", kGgmlF32, {kHeadDim, 1, 1, 1});
        expect(p + "ffn_norm.weight", kGgmlF32, {kHidden, 1, 1, 1});
        expect(p + "ffn_gate_inp.weight", kGgmlF32, {kHidden, kExperts, 1, 1});
        expect(p + "exp_probs_b.bias", kGgmlF32, {kExperts, 1, 1, 1});
        for (const auto* part : {"hc_attn_", "hc_ffn_"}) {
            expect(p + part + "fn.weight", kGgmlF32, {4 * kHidden, 24, 1, 1});
            expect(p + part + "base.weight", kGgmlF32, {24, 1, 1, 1});
            expect(p + part + "scale.weight", kGgmlF32, {3, 1, 1, 1});
        }
    }
    expect("markov_w1.weight", kGgmlBF16, {kMarkovRank, kVocab, 1, 1});
    expect("markov_w2.weight", kGgmlBF16, {kMarkovRank, kVocab, 1, 1});
    expect("conf_proj.weight", kGgmlF32, {kConfIn, 1, 1, 1});
    dense("fc.weight", kTapWidth, kHidden, kGgmlQ6_K);
    expect("enc.output_norm.weight", kGgmlF32, {kHidden, 1, 1, 1});
    expect("output_norm.weight", kGgmlF32, {kHidden, 1, 1, 1});
    return plan;
}

// Wave-22U: the same validated plan with the routed-expert split taken from an N-rank placement plan.
// Rank r holds DSpark experts [dspark_exp_offset[r], dspark_exp_offset[r + 1]) of every bank; a rank
// may hold none. `ranks` keeps its EP6 view so six-rank consumers see identical bytes.
inline DsparkPlan build_dspark_plan(const DsparkHeader& h, const dsv41_ep::Dsv41PlacementPlan& ep_plan) {
    std::string err;
    if (!ep_plan.validate(&err)) throw std::invalid_argument("dspark: invalid placement plan: " + err);
    if (ep_plan.dspark_total_experts != kExperts)
        throw std::invalid_argument("dspark: placement plan splits " + std::to_string(ep_plan.dspark_total_experts) +
                                    " DSpark experts, the drafter has " + std::to_string(kExperts));
    DsparkPlan plan = build_dspark_plan(h);
    plan.slices = {};
    plan.n_ranks = ep_plan.n_ranks;
    uint64_t end = 0;
    for (int r = 0; r < ep_plan.n_ranks; ++r) {
        const int count = ep_plan.dspark_experts(r);
        const uint64_t offset = uint64_t(ep_plan.dspark_exp_offset[size_t(r)]) * plan.expert_bytes;
        if (count < 0 || offset != end) throw std::logic_error("dspark: placement split is not contiguous");
        plan.slices[size_t(r)] = {count, offset, uint64_t(count) * plan.expert_bytes};
        end += plan.slices[size_t(r)].bytes;
    }
    if (end != uint64_t(kExperts) * plan.expert_bytes) throw std::logic_error("dspark: placement split misses experts");
    return plan;
}

// ---------------------------------------------------------------------------
// Bounded pread access into caller-owned pageable buffers.
class DsparkWeights {
public:
    explicit DsparkWeights(const std::filesystem::path& p)
        : file_(p.string(), true), header_(DsparkHeader::parse(file_, p)) {}

    const DsparkHeader& header() const { return header_; }

    void read_tensor_bytes(const TensorInfo& t, uint64_t byte_off, void* dst, size_t n) const {
        if (!dst && n) throw std::invalid_argument("dspark: null destination");
        if (byte_off > t.nbytes || n > t.nbytes - byte_off ||
            t.file_offset > file_.size || byte_off > file_.size - t.file_offset ||
            n > file_.size - t.file_offset - byte_off)
            throw std::out_of_range("dspark: read outside tensor " + t.name);
        if (!n) return;
        file_.read_at(dst, n, t.file_offset + byte_off);
        file_.release_pages(file_.data + t.file_offset + byte_off, n);
    }
    void read_tensor_bytes(std::string_view name, void* dst, size_t dst_bytes) const {
        const TensorInfo& t = header_.tensor(name);
        if (dst_bytes < t.nbytes) throw std::length_error("dspark: buffer too small for " + t.name);
        read_tensor_bytes(t, 0, dst, size_t(t.nbytes));
    }
    void read_rows(const TensorInfo& t, uint64_t row0, uint64_t n_rows, void* dst, size_t dst_bytes) const {
        if (row0 > t.n_rows || n_rows > t.n_rows - row0) throw std::out_of_range("dspark: rows outside " + t.name);
        const uint64_t n = detail::mul_checked(n_rows, t.row_bytes, "read_rows bytes");
        const uint64_t off = detail::mul_checked(row0, t.row_bytes, "read_rows offset");
        if (dst_bytes < n) throw std::length_error("dspark: buffer too small for rows of " + t.name);
        read_tensor_bytes(t, off, dst, size_t(n));
    }
    static uint64_t expert_bytes(const TensorInfo& t) {
        return checked_expert_bytes(t);
    }
    void read_expert_slice(const TensorInfo& t, int expert, void* dst, size_t dst_bytes) const {
        if (expert < 0 || expert >= kExperts) throw std::out_of_range("dspark: expert out of range");
        const uint64_t eb = expert_bytes(t);
        if (dst_bytes < eb) throw std::length_error("dspark: buffer too small for expert slice of " + t.name);
        read_tensor_bytes(t, uint64_t(expert) * eb, dst, size_t(eb));
    }

private:
    MappedFile file_;
    DsparkHeader header_;
};

// ---------------------------------------------------------------------------
// CPU oracles.
inline float bf16_to_f32(uint16_t h) { return std::bit_cast<float>(uint32_t(h) << 16); }
inline float sigmoid_ref(float z) { return 1.0f / (1.0f + std::exp(-z)); }

// ggml_vec_argmax_f32, literally (kept unchanged for existing callers).
inline int32_t argmax_ggml(const float* x, int n) {
    if (n < 1 || !x) throw std::invalid_argument("dspark argmax: bad arguments");
    float mx = -std::numeric_limits<float>::infinity();
    int32_t idx = 0;
    for (int i = 0; i < n; ++i) {
        mx = mx > x[i] ? mx : x[i];
        if (mx == x[i]) idx = i;
    }
    return idx;
}

// Nonfinite-safe Markov proposal argmax (#358): finite values follow ggml's tie rule (last index of maximum wins);
// intentional -INFINITY entries are valid masks; any NaN/+INFINITY or all-(-INFINITY) row yields kInvalidProposal (-1).
inline int32_t argmax_markov_proposal(const float* x, int n) {
    if (n < 1 || !x) throw std::invalid_argument("dspark argmax: bad arguments");
    float mx = -std::numeric_limits<float>::infinity();
    int32_t idx = kInvalidProposal;
    for (int i = 0; i < n; ++i) {
        const float v = x[i];
        if (!(v < std::numeric_limits<float>::infinity())) return kInvalidProposal;
        if (v > -std::numeric_limits<float>::infinity() && (idx < 0 || v >= mx)) {
            mx = v;
            idx = i;
        }
    }
    return idx;
}

inline float markov_bias_cpu(const uint16_t* w2_row, const uint16_t* w1_row) {
    if (!w2_row || !w1_row) throw std::invalid_argument("dspark markov: null row pointer");
    float p[kSubGroup];
    for (int l = 0; l < kSubGroup; ++l) {
        float s = 0.0f;
        for (int j = 0; j < kRankPerLane; ++j)
            s = s + bf16_to_f32(w2_row[l * kRankPerLane + j]) * bf16_to_f32(w1_row[l * kRankPerLane + j]);
        p[l] = s;
    }
    return b70::dsv41_mxfp4::butterfly16(p);
}

inline float conf_logit_cpu(const float* conf_proj, const float* hc_row, const uint16_t* w1_row, int H) {
    if (!conf_proj || !hc_row || !w1_row || H < 1 || H > std::numeric_limits<int>::max() - kMarkovRank)
        throw std::invalid_argument("dspark conf: bad arguments");
    float p[kSubGroup];
    const int F = H + kMarkovRank;
    for (int l = 0; l < kSubGroup; ++l) {
        float s = 0.0f;
        for (int k = l; k < F; k += kSubGroup) {
            const float f = k < H ? hc_row[k] : bf16_to_f32(w1_row[k - H]);
            s = s + conf_proj[k] * f;
        }
        p[l] = s;
    }
    return b70::dsv41_mxfp4::butterfly16(p);
}

inline void validate_markov(int32_t anchor, int M, int V, int H, bool has_hc, bool has_conf) {
    if (M < 1 || M > kBlockSize) throw std::invalid_argument("dspark markov: block_drafts must be 1..5");
    if (V < 1 || anchor < 0 || anchor >= V) throw std::invalid_argument("dspark markov: anchor outside vocabulary");
    if (H < 1 || H > std::numeric_limits<int>::max() - kMarkovRank || has_hc != has_conf)
        throw std::invalid_argument("dspark markov: invalid H or mismatched hc_out/conf_proj");
}

// base/col [M, V], hc_out [M, H], w1/w2 [V, 256] BF16 bits, conf_proj [H + 256].
// conf, hc_out and conf_proj may all be null (no confidence head).
inline void markov_head_cpu(int32_t anchor, int M, int V, int H, const float* base, const float* hc_out,
                            const uint16_t* w1, const uint16_t* w2, const float* conf_proj,
                            float* col, float* conf, int32_t* draft) {
    validate_markov(anchor, M, V, H, hc_out != nullptr, conf_proj != nullptr);
    if (!base || !w1 || !w2 || !col || !draft || (conf_proj && !conf))
        throw std::invalid_argument("dspark markov: null pointer");
    int32_t prev = anchor;
    for (int i = 0; i < M; ++i) {
        float* ci = col + size_t(i) * V;
        if (prev < 0 || prev >= V) {
            std::fill_n(ci, V, std::numeric_limits<float>::quiet_NaN());
            if (conf_proj && conf) conf[i] = std::numeric_limits<float>::quiet_NaN();
            prev = draft[i] = kInvalidProposal;
            continue;
        }
        const uint16_t* w1p = w1 + size_t(prev) * kMarkovRank;
        const float* bi = base + size_t(i) * V;
        for (int v = 0; v < V; ++v) ci[v] = bi[v] + markov_bias_cpu(w2 + size_t(v) * kMarkovRank, w1p);
        if (conf_proj && conf) conf[i] = sigmoid_ref(conf_logit_cpu(conf_proj, hc_out + size_t(i) * H, w1p, H));
        prev = draft[i] = argmax_markov_proposal(ci, V);
    }
}

// out[m, t*D + d] = tap_t[m, d] for the target layers 37/38/39, in that order.
inline void concat_target_taps_cpu(const float* t0, const float* t1, const float* t2, float* out, int M, int D = kHidden) {
    if (M < 1 || D < 1 || !t0 || !t1 || !t2 || !out)
        throw std::invalid_argument("dspark concat: bad arguments");
    const float* taps[kTaps] = {t0, t1, t2};
    for (int m = 0; m < M; ++m)
        for (int t = 0; t < kTaps; ++t)
            std::memcpy(out + size_t(m) * kTaps * D + size_t(t) * D, taps[t] + size_t(m) * D, size_t(D) * sizeof(float));
}

// Mode 2 uses the anchor's SWA cutoff for the entire non-causal draft block.
// Because single-pass DSpark increments n_swa by 1 (dflash.cpp:98-102), each
// query sees up to kSwa (128) committed rows followed by all B inline keys.
namespace detail {
inline int block_history(int pos0, int B) {
    dsv41_attn::detail::end_pos(pos0, B);
    if (B > kBlockSize) throw std::invalid_argument("dspark attention: block exceeds 5 tokens");
    return std::min(pos0, kSwa);
}

// Map the launch to the surviving suffix, with exactly one writer per element.
struct Injection {
    int pos0, first, retained;

    Injection(int pos, int M) : pos0(pos), first(0), retained(std::min(M, kSwa)) {
        dsv41_attn::detail::end_pos(pos, M);
        first = M - retained;
    }
    template<class Half>
    void store(Half* ring, const float* kv, size_t i) const {
        const int m = first + int(i / kHeadDim);
        ring[((pos0 + m) % kSwa) * kHeadDim + i % kHeadDim] = Half(kv[size_t(m) * kHeadDim + i % kHeadDim]);
    }
};
}  // namespace detail

inline void attend_dspark_block_cpu(const uint16_t* ring_f16_bits, const float* q_rot, const float* kv_rot,
                                    const float* sinks, int pos0, int B, float* attn_derope_out) {
    namespace attn = dsv41_attn::detail;
    using b70::dsv41_mxfp4::butterfly16;
    const int prev = detail::block_history(pos0, B), count = prev + B;
    const size_t n = size_t(B) * kQDim;
    attn::check_buffers({{attn_derope_out, n}}, {{ring_f16_bits, kSwa * kHeadDim}, {q_rot, n},
                         {kv_rot, size_t(B) * kHeadDim}, {sinks, kHeads}});
    std::vector<float> keys(size_t(count) * kHeadDim);
    for (int t = 0; t < prev; ++t) {
        const auto* row = ring_f16_bits + ((pos0 - prev + t) % kSwa) * kHeadDim;
        for (int d = 0; d < kHeadDim; ++d)
            keys[t * kHeadDim + d] = float(std::bit_cast<_Float16>(row[d]));
    }
    for (int i = 0; i < B * kHeadDim; ++i)
        keys[prev * kHeadDim + i] = float(static_cast<_Float16>(kv_rot[i]));

    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const auto rope = attn::resolve_rope(0);
    static_assert(kSwa + kBlockSize <= kSubGroup * kSubGroup);
    for (int head = 0; head < B * kHeads; ++head) {
        const float* query = q_rot + head * kHeadDim;
        const float sink = sinks[head % kHeads];
        float mx = sink, logits[kSwa + kBlockSize];
        for (int j = 0; j < count; ++j) {
            const float* key = keys.data() + j * kHeadDim;
            float lanes[kSubGroup]{};
            for (int d = 0; d < kHeadDim; ++d) lanes[d % kSubGroup] += query[d] * key[d];
            logits[j] = butterfly16(lanes) * scale;
            mx = std::max(mx, logits[j]);
        }
        // Mirror sum256: sum within each SG16, then across the 16 subgroup leaders.
        float weights[kSubGroup][kSubGroup]{}, partial[kSubGroup];
        for (int j = 0; j < count; ++j)
            weights[j / kSubGroup][j % kSubGroup] = std::exp(logits[j] - mx);
        for (int g = 0; g < kSubGroup; ++g) partial[g] = butterfly16(weights[g]);
        const float inv = 1.0f / (butterfly16(partial) + std::exp(sink - mx));
        float* out = attn_derope_out + head * kHeadDim;
        std::fill_n(out, kHeadDim, 0.0f);
        for (int j = 0; j < count; ++j) {
            const float w = weights[j / kSubGroup][j % kSubGroup];
            for (int d = 0; d < kHeadDim; ++d) out[d] += w * keys[j * kHeadDim + d];
        }
        for (int d = 0; d < kHeadDim; ++d) out[d] *= inv;
        for (int pair = 0; pair < kRopeDim / 2; ++pair) {
            const float theta = rope.angle(pos0 + head / kHeads, pair);
            attn::rotate(out + kHeadDim - kRopeDim + 2 * pair, std::cos(theta), -std::sin(theta));
        }
    }
}

// Wave-22D DDTree (B70_DSV41_DDTREE, default on without offload): a compact draft tree over the Markov chain. Node 0 is the
// anchor (the target's next input, parent -1). The top-1 Markov rollout is the spine; at draft depths 0 and 1 (tree
// depths 1 and 2) the second-best token of that row's column logits is a sibling leaf of the spine node. Sibling
// leaves take priority over the deepest spine extensions; M <= min(kMaxTreeM, cap + 1). tree_branch <= 1 (or no
// usable alternative) gives exactly the linear chain: parent_idx[m] = m - 1, tok = [anchor, chain...].
inline constexpr int kTreeBranchDepths = 2;

struct DsparkTreeProposal {
    int M = 0;
    int n_spine = 0;
    int32_t tok[dsv41_attn::kMaxTreeM] = {};
    int8_t parent_idx[dsv41_attn::kMaxTreeM] = {};

    bool is_chain() const noexcept {
        for (int m = 0; m < M; ++m)
            if (parent_idx[m] != m - 1) return false;
        return true;
    }
    dsv41_attn::Dsv41TreeMask mask() const {
        int p[dsv41_attn::kMaxTreeM];
        for (int m = 0; m < M; ++m) p[m] = parent_idx[m];
        return dsv41_attn::make_tree_mask(p, M);
    }
};

// Best index of a Markov column row other than `exclude`, with ArgmaxFinal's rule (finite values only, ties go to the
// higher index). kInvalidProposal when nothing qualifies.
inline int32_t markov_best_excluding(const float* col, int V, int32_t exclude) {
    constexpr float inf = std::numeric_limits<float>::infinity();
    float bv = -inf;
    int32_t bi = kInvalidProposal;
    for (int v = 0; v < V; ++v) {
        const float x = col[v];
        if (v == exclude || !(x > -inf) || !(x < inf)) continue;
        if (bi < 0 || x >= bv) {
            bv = x;
            bi = v;
        }
    }
    return bi;
}

namespace detail {
inline constexpr int kArgmaxChunk = 1024;
}  // namespace detail

// Include the selected token in the denominator, even on a tie. Any non-finite
// logit invalidates this reference row (no sibling, both probabilities zero).
// ArgmaxExcluding* also poisons NaN/+inf, but accepts -inf as a mask.
// With -ffp-contract=off the FP32 sums follow the two GPU SG16 reductions.
// std::exp and sycl::exp can still round differently for arbitrary inputs.
inline void markov_top2_probs(const float* col, int V, int32_t top1_id, int32_t* alt_id_out,
                              float* p1_out = nullptr, float* p2_out = nullptr) {
    if (alt_id_out) *alt_id_out = kInvalidProposal;
    if (p1_out) *p1_out = 0.0f;
    if (p2_out) *p2_out = 0.0f;
    if (!col || V <= 1 || top1_id < 0 || top1_id >= V) return;
    for (int v = 0; v < V; ++v)
        if (!std::isfinite(col[v])) return;
    const int32_t alt = markov_best_excluding(col, V, top1_id);
    if (alt == kInvalidProposal) return;
    if (p1_out || p2_out) {
        const float top = col[top1_id];
        const float mx = std::max(top, col[alt]);
        // Match the two SG16 reductions of the sibling scan. Short partial
        // sums keep a long, flat tail from disappearing into the maximum.
        float sums[kSubGroup]{};
        for (int start = 0, c = 0; start < V; ++c) {
            const int end = start + std::min(detail::kArgmaxChunk, V - start);
            float lanes[kSubGroup]{};
            for (int v = start; v < end; ++v) lanes[v % kSubGroup] += std::exp(col[v] - mx);
            sums[c % kSubGroup] += dsv41_mxfp4::butterfly16(lanes);
            start = end;
        }
        const float sum = dsv41_mxfp4::butterfly16(sums);
        if (!(sum > 0.0f) || !std::isfinite(sum)) return;
        if (p1_out) *p1_out = std::exp(top - mx) / sum;
        if (p2_out) *p2_out = std::exp(col[alt] - mx) / sum;
    }
    if (alt_id_out) *alt_id_out = alt;
}

// chain[0..n_chain): the spine drafts (draft_block's output). alt[i] (i < n_alt): the second-best token of Markov row
// i, a sibling of chain[i]. cap: the most drafts the verify may carry.
// With Markov confidences, only steps in [min_conf, max_conf) spend a node on a sibling.
// The independent softmax floor applies only with alt_prob and a positive minimum.
// An invalid minimum disables branching even when its corresponding array is absent.
inline constexpr float kTreeMinConfDefault = 0.0f;
inline constexpr float kTreeMaxConfDefault = 0.70f;
inline constexpr float kTreeMinAltProbDefault = 0.20f;

inline DsparkTreeProposal build_dspark_tree(int32_t anchor, const int32_t* chain, int n_chain, const int32_t* alt,
                                            int n_alt, int cap, int tree_branch, int vocab = kVocab,
                                            const float* conf = nullptr, float max_conf = kTreeMaxConfDefault,
                                            float min_conf = kTreeMinConfDefault, const float* alt_prob = nullptr,
                                            float min_alt_prob = kTreeMinAltProbDefault) {
    if (n_chain < 0 || n_alt < 0 || cap < 0 || (n_chain && !chain) || (n_alt && !alt) || anchor < 0 || anchor >= vocab)
        throw std::invalid_argument("dspark tree: invalid proposal");
    const int budget = std::min(dsv41_attn::kMaxTreeM, cap + 1);
    int spine = std::min(n_chain, budget - 1), used = 0;
    bool use[kTreeBranchDepths] = {};
    const bool branch = tree_branch >= 2 && std::isfinite(min_conf) && min_conf >= 0.0f &&
                        std::isfinite(min_alt_prob) && min_alt_prob <= 1.0f;
    for (int i = 0; branch && i < kTreeBranchDepths && i < n_alt; ++i) {
        if (alt[i] < 0 || alt[i] >= vocab || i >= spine || alt[i] == chain[i]) continue;
        if (conf && !(conf[i] >= min_conf && conf[i] < max_conf)) continue;
        if (alt_prob && min_alt_prob > 0.0f &&
            (!std::isfinite(alt_prob[i]) || alt_prob[i] < min_alt_prob)) continue;
        if (1 + spine + used + 1 > budget) {
            if (spine - 1 < i + 1) continue;
            --spine;
        }
        use[i] = true;
        ++used;
    }
    DsparkTreeProposal t;
    t.tok[0] = anchor;
    t.parent_idx[0] = -1;
    t.M = 1;
    t.n_spine = spine;
    int prev = 0;
    for (int k = 0; k < spine; ++k) {
        const int node = t.M++;
        t.tok[node] = chain[k];
        t.parent_idx[node] = int8_t(prev);
        if (k < kTreeBranchDepths && use[k]) {
            const int sib = t.M++;
            t.tok[sib] = alt[k];
            t.parent_idx[sib] = int8_t(prev);
        }
        prev = node;
    }
    return t;
}

// Verify walk from the root: pick(u) is the target's token after node u (argmax, or a sample drawn in walk order, so
// a seeded sampler sees the same sequence as a linear rollout of the accepted path); advance to the child v of u
// with tok[v] == pick(u) until a leaf, a miss or a stop token. nodes[0..n_acc) is the accepted root-anchored path,
// out[0..n_acc) the target tokens (accepted drafts, then the bonus). Returns n_acc >= 1.
template<class Pick, class Stop>
inline int walk_dspark_tree(const DsparkTreeProposal& t, Pick&& pick, Stop&& stop, int* nodes, int32_t* out) {
    if (t.M < 1 || t.M > dsv41_attn::kMaxTreeM || !nodes || !out) throw std::invalid_argument("dspark tree walk");
    int u = 0, n = 0;
    for (;;) {
        const int32_t tok = pick(u);
        nodes[n] = u;
        out[n] = tok;
        ++n;
        if (stop(tok)) break;
        int next = -1;
        for (int v = u + 1; v < t.M; ++v)
            if (t.parent_idx[v] == u && t.tok[v] == tok) {
                next = v;
                break;
            }
        if (next < 0) break;
        u = next;
    }
    return n;
}

// ---------------------------------------------------------------------------
#ifndef B70_SHARED_HOST_ONLY

// Mode 1 commits injected keys. Only the final writer of each ring slot runs.
inline void write_dspark_injected_kv(sycl::queue& q, sycl::half* ring_f16, const float* kv_rot_dev, int pos0, int M) {
    namespace attn = dsv41_attn::detail;
    attn::ordered(q);
    const detail::Injection injection(pos0, M);
    attn::check_buffers({{ring_f16, kSwa * kHeadDim}}, {{kv_rot_dev, attn::product(M, kHeadDim)}});
    attn::elements(q, size_t(injection.retained) * kHeadDim, [=](size_t i) {
        injection.store(ring_f16, kv_rot_dev, i);
    });
}

inline bool dspark_fuse_attn_rope_enabled() noexcept {
    const char* s = std::getenv("B70_DSV41_DSPARK_FUSE_ATTN_ROPE");
    if (!s || !*s) return true;
    return std::strcmp(s, "0") != 0 && std::strcmp(s, "false") != 0 && std::strcmp(s, "FALSE") != 0 &&
           std::strcmp(s, "no") != 0 && std::strcmp(s, "off") != 0;
}

// Mode 2 never commits speculative keys. Scratch holds (kSwa + B) FP16 rows.
inline void attend_dspark_block(sycl::queue& q, const sycl::half* ring_f16, const float* q_rot_dev,
                                const float* kv_rot_dev, const float* attn_sinks_dev, int pos0, int B,
                                sycl::half* scratch_win_f16, float* attn_derope_out_dev,
                                bool fuse_rope = dspark_fuse_attn_rope_enabled()) {
    namespace attn = dsv41_attn::detail;
    attn::ordered(q);
    const int prev = detail::block_history(pos0, B), count = prev + B;
    const size_t n = size_t(B) * kQDim;
    attn::check_buffers({{scratch_win_f16, size_t(kSwa + B) * kHeadDim}, {attn_derope_out_dev, n}},
                        {{ring_f16, kSwa * kHeadDim}, {q_rot_dev, n}, {kv_rot_dev, size_t(B) * kHeadDim},
                         {attn_sinks_dev, kHeads}});
    attn::elements(q, size_t(count) * kHeadDim, [=](size_t i) {
        const int t = int(i / kHeadDim);
        if (t < prev)
            scratch_win_f16[i] = ring_f16[((pos0 - prev + t) % kSwa) * kHeadDim + i % kHeadDim];
        else
            scratch_win_f16[i] = sycl::half(kv_rot_dev[i - prev * kHeadDim]);
    });
    constexpr int wg = attn::kWG;
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const auto rope = attn::resolve_rope(0);
    q.submit([&](sycl::handler& h) {
        attn::LocalFloats logits(count, h), partial(kSubGroup, h);
        h.parallel_for(sycl::nd_range<1>{size_t(B) * kHeads * wg, wg}, attn::Kernel{[=](sycl::nd_item<1> it) {
            const size_t head = it.get_group(0);
            const int lane = it.get_local_linear_id();
            const auto sg = it.get_sub_group();
            const float* query = q_rot_dev + head * kHeadDim;
            const float sink = attn_sinks_dev[head % kHeads];
            float mx = sink;
            for (int j = sg.get_group_linear_id(); j < count; j += kSubGroup) {
                const auto* key = scratch_win_f16 + j * kHeadDim;
                float dot = 0;
#pragma unroll 4
                for (int d = sg.get_local_linear_id(); d < kHeadDim; d += kSubGroup)
                    dot += query[d] * float(key[d]);
                const float score = attn::sum16(sg, dot) * scale;
                if (sg.get_local_linear_id() == 0) logits[j] = score;
                mx = sycl::fmax(mx, score);
            }
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            it.barrier(sycl::access::fence_space::local_space);
            float sum = 0;
            for (int j = lane; j < count; j += wg) {
                const float weight = sycl::exp(logits[j] - mx);
                logits[j] = weight;
                sum += weight;
            }
            const float inv = 1.0f / (attn::sum256(it, partial, sum) + sycl::exp(sink - mx));
            float lo = 0, hi = 0;
            for (int j = 0; j < count; ++j) {
                const auto* key = scratch_win_f16 + j * kHeadDim;
                lo += logits[j] * float(key[lane]);
                hi += logits[j] * float(key[lane + wg]);
            }
            const float lo_norm = lo * inv;
            const float hi_norm = hi * inv;
            attn_derope_out_dev[head * kHeadDim + lane] = lo_norm;
            constexpr int kTailStart = kHeadDim - kRopeDim - wg;  // 192: 4 complete SIMD16 subgroups
            static_assert(kTailStart == 192 && kTailStart % kSubGroup == 0 && (kRopeDim % 2) == 0);
            if (!fuse_rope || lane < kTailStart) {
                attn_derope_out_dev[head * kHeadDim + lane + wg] = hi_norm;
            } else {
                const float peer = sycl::permute_group_by_xor(sg, hi_norm, 1u);
                if ((lane & 1) == 0) {
                    const int pair = (lane - kTailStart) >> 1;
                    const float theta = rope.angle(pos0 + int(head / kHeads), pair);
                    const float c = sycl::cos(theta) * rope.magnitude;
                    const float s = -sycl::sin(theta) * rope.magnitude;
                    const size_t base = head * kHeadDim + size_t(lane) + size_t(wg);
                    attn_derope_out_dev[base] = hi_norm * c - peer * s;
                    attn_derope_out_dev[base + 1] = hi_norm * s + peer * c;
                }
            }
        }});
    });
    if (!fuse_rope) dsv41_attn::rope_last64_inplace_f32(q, attn_derope_out_dev, pos0, nullptr, B, kHeads, kHeadDim, 0, false);
}

namespace detail {

using b70::dsv41_mxfp4::detail::Properties;
inline constexpr int kRowsPerWg = 8;
inline constexpr int kWg = kRowsPerWg * kSubGroup;
inline constexpr int32_t kPoisonIdx = -2;

inline float bf16_dev(uint16_t h) { return std::bit_cast<float>(uint32_t(h) << 16); }

inline float sg_sum(const sycl::sub_group& sg, float v) {
    v = v + sycl::permute_group_by_xor(sg, v, 8u);
    v = v + sycl::permute_group_by_xor(sg, v, 4u);
    v = v + sycl::permute_group_by_xor(sg, v, 2u);
    v = v + sycl::permute_group_by_xor(sg, v, 1u);
    return v;
}

// ggml tie rule with #358 poison propagation: kPoisonIdx (-2) beats all, kInvalidProposal (-1) yields to any finite
// candidate >= 0, and equal finite maxima resolve to the larger index.
inline void sg_argmax(const sycl::sub_group& sg, float& v, int32_t& i) {
#pragma unroll
    for (uint32_t off = 8; off >= 1; off >>= 1) {
        const float ov = sycl::permute_group_by_xor(sg, v, off);
        const int32_t oi = sycl::permute_group_by_xor(sg, i, off);
        if (i != kPoisonIdx &&
            (oi == kPoisonIdx || (oi >= 0 && (i < 0 || ov > v || (ov == v && oi > i))))) {
            v = ov;
            i = oi;
        }
    }
}

struct SetAnchor : Properties {
    int32_t* tok;
    int32_t anchor;
    void operator()(sycl::nd_item<1> it) const {
        if (it.get_global_linear_id() == 0) tok[0] = anchor;
    }
};

struct MarkovCol : Properties {
    const float* base;
    const uint16_t* w1;
    const uint16_t* w2;
    const int32_t* tok;
    float* col;
    int V, step;
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int v = int(it.get_group(0)) * kRowsPerWg + int(sg.get_group_linear_id());
        if (v >= V) return;
        const size_t o = size_t(step) * V + size_t(v);
        const int32_t prev = tok[step];
        if (prev < 0 || prev >= V) {
            if (lane == 0) col[o] = std::numeric_limits<float>::quiet_NaN();
            return;
        }
        const uint16_t* a = w1 + size_t(prev) * kMarkovRank + size_t(lane) * kRankPerLane;
        const uint16_t* b = w2 + size_t(v) * kMarkovRank + size_t(lane) * kRankPerLane;
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < kRankPerLane; ++j) s = s + bf16_dev(b[j]) * bf16_dev(a[j]);
        s = sg_sum(sg, s);
        if (lane == 0) col[o] = base[o] + s;
    }
};

// One work-group produces one argmax chunk. Each of its 16 subgroups
// walks a strictly increasing subsequence, so ties within a subgroup go
// to the last row. Keep the column output for callers checking the logits.
struct MarkovColArgmaxPartial : Properties {
    static constexpr int wg = kSubGroup * kSubGroup;
    static_assert(wg == kMarkovRank && kRankPerLane == 16);
    const float* base;
    const uint16_t* w1;
    const uint16_t* w2;
    const int32_t* tok;
    float* col;
    float* pv;
    int32_t* pi;
    int V, step;
    sycl::local_accessor<float, 1> w1p, values;
    sycl::local_accessor<int32_t, 1> indices;

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int row = int(sg.get_group_linear_id());
        const int c = int(it.get_group(0));
        const int start = c * kArgmaxChunk;
        const int end = sycl::min(start + kArgmaxChunk, V);
        const int tid = int(it.get_local_linear_id());
        const size_t offset = size_t(step) * V;
        const int32_t prev = tok[step];
        constexpr float nan = std::numeric_limits<float>::quiet_NaN();
        constexpr float inf = std::numeric_limits<float>::infinity();
        if (prev < 0 || prev >= V) {
            for (int v = start + tid; v < end; v += wg) col[offset + v] = nan;
            if (tid == 0) {
                pv[c] = nan;
                pi[c] = kPoisonIdx;
            }
            return;
        }

        // Transpose in SLM so every subgroup can read its lane slices
        // contiguously, then reuse those 16 coefficients for up to 64 dots.
        w1p[lane * kSubGroup + row] = bf16_dev(w1[size_t(prev) * kMarkovRank + row * kRankPerLane + lane]);
        it.barrier(sycl::access::fence_space::local_space);
        float a[kRankPerLane];
#pragma unroll
        for (int j = 0; j < kRankPerLane; ++j) a[j] = w1p[j * kSubGroup + lane];

        float bv = -inf;
        int32_t bi = kInvalidProposal;
        bool poison = false;
#pragma unroll 2
        for (int v = start + row; v < end; v += kSubGroup) {
            const auto* b = reinterpret_cast<const sycl::uint4*>(
                w2 + size_t(v) * kMarkovRank + lane * kRankPerLane);
            const sycl::uint4 pairs[2] = {b[0], b[1]};
            float s = 0.0f;
#pragma unroll
            for (int p = 0; p < 8; ++p) {
                const uint32_t pair = pairs[p / 4][p % 4];
                s = s + bf16_dev(uint16_t(pair)) * a[2 * p];
                s = s + bf16_dev(uint16_t(pair >> 16)) * a[2 * p + 1];
            }
            s = sg_sum(sg, s);
            if (lane == 0) {
                const float x = base[offset + v] + s;
                col[offset + v] = x;
                poison = poison || !(x < inf);
                if (x > -inf && (bi < 0 || x >= bv)) {
                    bv = x;
                    bi = v;
                }
            }
        }
        if (lane == 0) {
            values[row] = poison ? nan : bv;
            indices[row] = poison ? kPoisonIdx : bi;
        }
        it.barrier(sycl::access::fence_space::local_space);
        if (row == 0) {
            bv = values[lane];
            bi = indices[lane];
            sg_argmax(sg, bv, bi);
            if (lane == 0) {
                pv[c] = bv;
                pi[c] = bi;
            }
        }
    }
};

struct ConfHead : Properties {
    const float* hc;
    const uint16_t* w1;
    const float* cp;
    const int32_t* tok;
    float* conf;
    int H, step;
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int32_t prev = tok[step];
        if (prev < 0) {
            if (lane == 0) conf[step] = std::numeric_limits<float>::quiet_NaN();
            return;
        }
        const float* hr = hc + size_t(step) * H;
        const uint16_t* w1p = w1 + size_t(prev) * kMarkovRank;
        const int F = H + kMarkovRank;
        float s = 0.0f;
        for (int k = lane; k < F; k += kSubGroup) {
            const float f = k < H ? hr[k] : bf16_dev(w1p[k - H]);
            s = s + cp[k] * f;
        }
        s = sg_sum(sg, s);
        if (lane == 0) conf[step] = 1.0f / (1.0f + sycl::exp(-s));
    }
};

struct ArgmaxPartial : Properties {
    const float* col;
    float* pv;
    int32_t* pi;
    int V, step, chunks;
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int c = int(it.get_group(0)) * kRowsPerWg + int(sg.get_group_linear_id());
        if (c >= chunks) return;
        const float* row = col + size_t(step) * V;
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = kInvalidProposal;
        bool poison = false;
        for (int t = 0; t < kArgmaxChunk / kSubGroup; ++t) {
            const int k = c * kArgmaxChunk + t * kSubGroup + lane;
            if (k < V) {
                const float x = row[k];
                poison = poison || !(x < std::numeric_limits<float>::infinity());
                if (x > -std::numeric_limits<float>::infinity() && (bi < 0 || x >= bv)) {
                    bv = x;
                    bi = k;
                }
            }
        }
        if (poison) {
            bv = std::numeric_limits<float>::quiet_NaN();
            bi = kPoisonIdx;
        }
        sg_argmax(sg, bv, bi);
        if (lane == 0) {
            pv[c] = bv;
            pi[c] = bi;
        }
    }
};

struct ArgmaxFinal : Properties {
    const float* pv;
    const int32_t* pi;
    int32_t* tok;
    int chunks, step;
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = kInvalidProposal;
        bool poison = false;
        for (int c = lane; c < chunks; c += kSubGroup) {
            const float x = pv[c];
            const int32_t xi = pi[c];
            poison = poison || (xi == kPoisonIdx) || !(x < std::numeric_limits<float>::infinity());
            if (xi >= 0 && x > -std::numeric_limits<float>::infinity() &&
                (bi < 0 || x > bv || (x == bv && xi > bi))) {
                bv = x;
                bi = xi;
            }
        }
        if (poison) {
            bv = std::numeric_limits<float>::quiet_NaN();
            bi = kPoisonIdx;
        }
        sg_argmax(sg, bv, bi);
        if (lane == 0) tok[step + 1] = bi >= 0 ? bi : kInvalidProposal;
    }
};

// Wave-22D DDTree: the second-best token of Markov row `step`, i.e. ArgmaxPartial/ArgmaxFinal with exactly their
// tie rules (a lane walks increasing k, ties to the later index; the final pass ties to the higher index) over every
// k except tok[step + 1] (the top-1 ArgmaxFinal just wrote; the queue is in order). Poison covers all k, as the main
// argmax does. Reuses the part buffers: the main ArgmaxFinal has consumed them, the next row's partial overwrites them.
struct ArgmaxExcludingPartial : Properties {
    const float* col;
    const int32_t* tok;
    float* pv;
    int32_t* pi;
    float* part_sum;
    int V, step, chunks;
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int c = int(it.get_group(0)) * kRowsPerWg + int(sg.get_group_linear_id());
        if (c >= chunks) return;
        const float* row = col + size_t(step) * V;
        const int32_t ex = tok[step + 1];
        // ArgmaxFinal already found the row maximum. Include it in the
        // softmax sum while excluding it from the sibling competition.
        const bool normalize = part_sum && ex >= 0 && ex < V;
        const float mx = normalize ? row[ex] : 0.0f;
        float sum = 0.0f;
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = kInvalidProposal;
        bool poison = false;
        for (int t = 0; t < kArgmaxChunk / kSubGroup; ++t) {
            const int k = c * kArgmaxChunk + t * kSubGroup + lane;
            if (k < V) {
                const float x = row[k];
                poison = poison || !(x < std::numeric_limits<float>::infinity());
                if (normalize) sum += sycl::exp(x - mx);  // -inf masks contribute zero
                if (k != ex && x > -std::numeric_limits<float>::infinity() && (bi < 0 || x >= bv)) {
                    bv = x;
                    bi = k;
                }
            }
        }
        if (poison) {
            bv = std::numeric_limits<float>::quiet_NaN();
            bi = kPoisonIdx;
        }
        sg_argmax(sg, bv, bi);
        if (part_sum) sum = sg_sum(sg, sum);
        if (lane == 0) {
            pv[c] = bv;
            pi[c] = bi;
            if (part_sum) part_sum[c] = sum;
        }
    }
};

struct ArgmaxExcludingFinal : Properties {
    const float* pv;
    const int32_t* pi;
    int32_t* alt;
    const float* part_sum;
    const float* row;
    const int32_t* tok;
    float* alt_prob;
    int chunks, step, V;
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        float sum = 0.0f;
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = kInvalidProposal;
        bool poison = false;
        for (int c = lane; c < chunks; c += kSubGroup) {
            const float x = pv[c];
            const int32_t xi = pi[c];
            if (part_sum) sum += part_sum[c];
            poison = poison || (xi == kPoisonIdx) || !(x < std::numeric_limits<float>::infinity());
            if (xi >= 0 && x > -std::numeric_limits<float>::infinity() &&
                (bi < 0 || x > bv || (x == bv && xi > bi))) {
                bv = x;
                bi = xi;
            }
        }
        if (poison) {
            bv = std::numeric_limits<float>::quiet_NaN();
            bi = kPoisonIdx;
        }
        sg_argmax(sg, bv, bi);
        if (part_sum) sum = sg_sum(sg, sum);
        if (lane == 0) {
            alt[step] = bi >= 0 ? bi : kInvalidProposal;
            if (alt_prob) {
                const int32_t ex = tok[step + 1];
                alt_prob[step] = bi >= 0 && ex >= 0 && ex < V && sum > 0.0f && sycl::isfinite(sum)
                    ? sycl::exp(bv - row[ex]) / sum : 0.0f;
            }
        }
    }
};

struct ConcatTaps : Properties {
    const float* t0;
    const float* t1;
    const float* t2;
    float* out;
    size_t total;
    int D;
    void operator()(sycl::nd_item<1> it) const {
        const size_t g = it.get_global_linear_id();
        if (g >= total) return;
        const size_t W = size_t(kTaps) * D;
        const size_t m = g / W, r = g % W;
        const int t = int(r / size_t(D));
        const size_t d = r % size_t(D);
        const float* src = t == 0 ? t0 : (t == 1 ? t1 : t2);
        out[g] = src[m * D + d];
    }
};

inline size_t round_up(size_t n, size_t m) { return (n + m - 1) / m * m; }

}  // namespace detail

inline int markov_argmax_chunks(int V) {
    if (V < 1 || V > std::numeric_limits<int>::max() - detail::kArgmaxChunk + 1)
        throw std::invalid_argument("dspark markov: V out of range");
    return (V + detail::kArgmaxChunk - 1) / detail::kArgmaxChunk;
}

// Device buffers (USM device): base/col [M, V], hc_out [M, H], w1/w2 [V, 256] BF16 bits,
// conf_proj [H + 256], conf [M], tok [M + 1] (tok[0] = anchor, tok[i + 1] = draft[i]),
// part_val/part_idx [markov_argmax_chunks(V)]. The whole chain stays on the card.
struct MarkovDeviceArgs {
    int32_t anchor = 0;
    int M = 0, V = kVocab, H = kHidden;
    const float* base = nullptr;
    const float* hc_out = nullptr;
    const uint16_t* w1 = nullptr;
    const uint16_t* w2 = nullptr;
    const float* conf_proj = nullptr;
    float* col = nullptr;
    float* conf = nullptr;
    int32_t* tok = nullptr;
    float* part_val = nullptr;
    int32_t* part_idx = nullptr;
    // Wave-22D DDTree (optional): alt_tok[i] (i < min(M, kTreeBranchDepths)) = the best token of Markov row i other
    // than tok[i + 1], on the card; nullptr (the default) launches nothing extra.
    int32_t* alt_tok = nullptr;
    // Optional pair for DDTree softmax: one sum per chunk, one probability per sibling.
    float* part_sum = nullptr;
    float* alt_prob = nullptr;
};

inline sycl::event launch_markov_head(sycl::queue& q, const MarkovDeviceArgs& a,
                                      bool fast = b70::env_flag("B70_DSV41_DSPARK_FAST_MARKOV", true)) {
    using namespace detail;
    using b70::dsv41_mxfp4::detail::ranges_disjoint;
    validate_markov(a.anchor, a.M, a.V, a.H, a.hc_out != nullptr, a.conf_proj != nullptr);
    if (!q.is_in_order()) throw std::invalid_argument("dspark markov: requires an in-order queue");
    if (!a.base || !a.w1 || !a.w2 || !a.col || !a.tok || !a.part_val || !a.part_idx || (a.conf_proj && !a.conf))
        throw std::invalid_argument("dspark markov: null device pointer");
    if ((a.alt_prob && (!a.alt_tok || !a.part_sum)) || (a.part_sum && !a.alt_prob))
        throw std::invalid_argument("dspark markov: incomplete sibling probability buffers");
    if (size_t(a.M) > SIZE_MAX / sizeof(float) / size_t(a.V) ||
        size_t(a.M) > SIZE_MAX / sizeof(float) / size_t(a.H) ||
        size_t(a.V) > SIZE_MAX / sizeof(uint16_t) / size_t(kMarkovRank))
        throw std::invalid_argument("dspark markov: buffer size overflows size_t");
    const int chunks = markov_argmax_chunks(a.V);
    const size_t mv_bytes = size_t(a.M) * size_t(a.V) * sizeof(float);
    const size_t hc_bytes = a.hc_out ? size_t(a.M) * size_t(a.H) * sizeof(float) : 0;
    const size_t w_bytes = size_t(a.V) * size_t(kMarkovRank) * sizeof(uint16_t);
    const size_t cp_bytes = a.conf_proj ? (size_t(a.H) + kMarkovRank) * sizeof(float) : 0;
    const size_t conf_bytes = a.conf ? size_t(a.M) * sizeof(float) : 0;
    const size_t tok_bytes = (size_t(a.M) + 1) * sizeof(int32_t);
    const size_t pv_bytes = size_t(chunks) * sizeof(float);
    const size_t pi_bytes = size_t(chunks) * sizeof(int32_t);
    struct BufSpan { const void* p; size_t n; };
    const size_t n_alt = size_t(std::min(a.M, kTreeBranchDepths));
    const size_t alt_bytes = a.alt_tok ? n_alt * sizeof(int32_t) : 0;
    const BufSpan outs[] = {{a.col, mv_bytes},       {a.conf, conf_bytes},     {a.tok, tok_bytes},
                            {a.part_val, pv_bytes},  {a.part_idx, pi_bytes},   {a.alt_tok, alt_bytes},
                            {a.part_sum, a.part_sum ? pv_bytes : 0}, {a.alt_prob, a.alt_prob ? n_alt * sizeof(float) : 0}};
    const BufSpan ins[] = {
        {a.base, mv_bytes}, {a.hc_out, hc_bytes}, {a.w1, w_bytes}, {a.w2, w_bytes}, {a.conf_proj, cp_bytes}};
    for (size_t i = 0; i < std::size(outs); ++i) {
        if (!outs[i].n) continue;
        for (size_t j = i + 1; j < std::size(outs); ++j) {
            if (!outs[j].n) continue;
            if (!ranges_disjoint(outs[i].p, outs[i].n, outs[j].p, outs[j].n))
                throw std::invalid_argument("dspark markov: output buffers alias");
        }
        for (const auto& in : ins) {
            if (!in.n) continue;
            if (!ranges_disjoint(outs[i].p, outs[i].n, in.p, in.n))
                throw std::invalid_argument("dspark markov: output buffer aliases input");
        }
    }
    const size_t col_groups = (size_t(a.V) + kRowsPerWg - 1) / kRowsPerWg;
    const size_t arg_groups = (size_t(chunks) + kRowsPerWg - 1) / kRowsPerWg;
    // The public API also accepts BF16 subviews without vector alignment.
    const bool fused = fast && reinterpret_cast<uintptr_t>(a.w2) % alignof(sycl::uint4) == 0;
    sycl::event ev = q.parallel_for(sycl::nd_range<1>{size_t(kSubGroup), size_t(kSubGroup)},
                                    SetAnchor{{}, a.tok, a.anchor});
    for (int i = 0; i < a.M; ++i) {
        if (fused) {
            q.submit([&](sycl::handler& h) {
                constexpr size_t wg = MarkovColArgmaxPartial::wg;
                sycl::local_accessor<float, 1> w1p(kMarkovRank, h), values(kSubGroup, h);
                sycl::local_accessor<int32_t, 1> indices(kSubGroup, h);
                h.parallel_for(sycl::nd_range<1>{size_t(chunks) * wg, wg},
                               MarkovColArgmaxPartial{{}, a.base, a.w1, a.w2, a.tok, a.col,
                                                      a.part_val, a.part_idx, a.V, i, w1p, values, indices});
            });
        } else {
            q.parallel_for(sycl::nd_range<1>{col_groups * kWg, size_t(kWg)},
                           MarkovCol{{}, a.base, a.w1, a.w2, a.tok, a.col, a.V, i});
        }
        if (a.conf_proj)
            q.parallel_for(sycl::nd_range<1>{size_t(kSubGroup), size_t(kSubGroup)},
                           ConfHead{{}, a.hc_out, a.w1, a.conf_proj, a.tok, a.conf, a.H, i});
        if (!fused)
            q.parallel_for(sycl::nd_range<1>{arg_groups * kWg, size_t(kWg)},
                           ArgmaxPartial{{}, a.col, a.part_val, a.part_idx, a.V, i, chunks});
        ev = q.parallel_for(sycl::nd_range<1>{size_t(kSubGroup), size_t(kSubGroup)},
                            ArgmaxFinal{{}, a.part_val, a.part_idx, a.tok, chunks, i});
        if (a.alt_tok && i < kTreeBranchDepths) {
            q.parallel_for(sycl::nd_range<1>{arg_groups * kWg, size_t(kWg)},
                           ArgmaxExcludingPartial{{}, a.col, a.tok, a.part_val, a.part_idx, a.part_sum, a.V, i, chunks});
            ev = q.parallel_for(sycl::nd_range<1>{size_t(kSubGroup), size_t(kSubGroup)},
                                ArgmaxExcludingFinal{{}, a.part_val, a.part_idx, a.alt_tok, a.part_sum,
                                                     a.col + size_t(i) * a.V, a.tok, a.alt_prob, chunks, i, a.V});
        }
    }
    return ev;
}

// [M, 5120] x 3 -> [M, 15360] (device USM, bit-exact copy).
inline sycl::event launch_concat_target_taps(sycl::queue& q, const float* t0, const float* t1, const float* t2,
                                             float* out, int M, int D = kHidden) {
    if (!q.is_in_order()) throw std::invalid_argument("dspark concat: requires an in-order queue");
    if (M < 1 || D < 1 || !t0 || !t1 || !t2 || !out) throw std::invalid_argument("dspark concat: bad arguments");
    if (size_t(M) > SIZE_MAX / sizeof(float) / size_t(kTaps) / size_t(D))
        throw std::invalid_argument("dspark concat: shape overflows size_t");
    const size_t src_bytes = size_t(M) * size_t(D) * sizeof(float);
    const size_t total = size_t(M) * kTaps * size_t(D);
    const size_t dst_bytes = total * sizeof(float);
    using b70::dsv41_mxfp4::detail::ranges_disjoint;
    if (!ranges_disjoint(out, dst_bytes, t0, src_bytes) ||
        !ranges_disjoint(out, dst_bytes, t1, src_bytes) ||
        !ranges_disjoint(out, dst_bytes, t2, src_bytes))
        throw std::invalid_argument("dspark concat: output out aliases tap input");
    return q.parallel_for(sycl::nd_range<1>{detail::round_up(total, detail::kWg), size_t(detail::kWg)},
                          detail::ConcatTaps{{}, t0, t1, t2, out, total, D});
}
#endif  // B70_SHARED_HOST_ONLY

}  // namespace b70::dsv41_dspark
