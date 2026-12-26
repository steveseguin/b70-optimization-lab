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
#include <chrono>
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

// Wave-30C (B70_DSV41_DSPARK_TP_HEAD): the target head and markov_w2 split by vocabulary row over the six EP6 cards.
// Ranks 0..4 hold rows [r * kTpHeadPeerVocab, (r + 1) * kTpHeadPeerVocab); the owner (rank 5) reads the rest in place
// from the full tensors it already holds. Every split sits on a kArgmaxChunk boundary, so each 1024-row chunk, and
// each of its 16 lanes, sees the rows it sees in the one-card head.
inline constexpr int kTpHeadPeers = 5;
inline constexpr int kTpHeadPeerVocab = 21504;
inline constexpr int kTpHeadOwnerVocab = 21760;
inline constexpr int kTpHeadPeerChunks = 21;
inline constexpr int kTpHeadOwnerChunks = 22;
inline constexpr int kTpHeadTotalChunks = 127;
inline constexpr int kTpHeadOwnerBase = kTpHeadPeers * kTpHeadPeerVocab;   // 107520
static_assert(kTpHeadOwnerBase + kTpHeadOwnerVocab == kVocab);
static_assert(kTpHeadPeers * kTpHeadPeerChunks + kTpHeadOwnerChunks == kTpHeadTotalChunks);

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
// Wave-30D DICE (B70_DSV41_DDTREE_DICE, #586): siblings on rows 0..3, and the greedy next token of the first two.
inline constexpr int kDiceAltDepths = 4;
inline constexpr int kDiceChildren = 2;
static_assert(kTreeBranchDepths <= kDiceAltDepths && kDiceAltDepths <= kBlockSize && kDiceChildren < kDiceAltDepths);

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
    // Node m hangs below a sibling. Both builders emit a parent's spine child first and at most one sibling after it.
    bool below_sibling(int m) const noexcept {
        const int p = m > 0 && m < M ? parent_idx[m] : 0;
        for (int u = 1; u < p; ++u)
            if (parent_idx[u] == parent_idx[p]) return true;
        return false;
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
static_assert(kTpHeadPeerVocab == kTpHeadPeerChunks * kArgmaxChunk && kTpHeadPeerVocab % 32 == 0 &&
              (kTpHeadOwnerVocab + kArgmaxChunk - 1) / kArgmaxChunk == kTpHeadOwnerChunks && kTpHeadOwnerVocab % 32 == 0);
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
    const int budget = 1 + std::min(cap, dsv41_attn::kMaxTreeM - 1);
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

// Wave-30D DICE, host oracle of tp_head::launch with Args::dice: the chain of markov_head_cpu, then
//   alt[d], alt_prob[d]      d < min(M, 4): row d's best token other than draft[d] and its softmax probability in that row
//   child[d], child_conf[d]  d < min(M - 1, 2): the chain step from row d + 1 with alt[d] as its previous token
// Ties, masks and poison follow the card (-inf is a mask; NaN or +inf anywhere in a row leaves it without tokens), as do
// all summation orders. exp_fn(x, n) replaces x[0..n) by its exponentials: the one operation whose rounding depends on
// the library, so a caller comparing bits with a card passes the card's own.
struct HostExp {
    void operator()(float* x, size_t n) const {
        for (size_t i = 0; i < n; ++i) x[i] = std::exp(x[i]);
    }
};
template <class ExpFn = HostExp>
inline void markov_dice_cpu(int32_t anchor, int M, int V, int H, const float* base, const float* hc_out,
                            const uint16_t* w1, const uint16_t* w2, const float* conf_proj, float* col, float* conf,
                            int32_t* draft, int32_t* alt, float* alt_prob, int32_t* child, float* child_conf,
                            ExpFn&& exp_fn = {}) {
    validate_markov(anchor, M, V, H, hc_out != nullptr, conf_proj != nullptr);
    if (!alt || !alt_prob || !child || (conf_proj && (!conf || !child_conf)))
        throw std::invalid_argument("dspark dice: null pointer");
    constexpr float inf = std::numeric_limits<float>::infinity();
    markov_head_cpu(anchor, M, V, H, base, nullptr, w1, w2, nullptr, col, nullptr, draft);
    const auto confidence = [&](int32_t prev, int row) {
        if (prev < 0) return std::numeric_limits<float>::quiet_NaN();
        float e = -conf_logit_cpu(conf_proj, hc_out + size_t(row) * size_t(H), w1 + size_t(prev) * kMarkovRank, H);
        exp_fn(&e, size_t{1});
        return 1.0f / (1.0f + e);
    };
    for (int i = 0; conf_proj && i < M; ++i) conf[i] = confidence(i ? draft[i - 1] : anchor, i);
    std::vector<float> row(static_cast<size_t>(V));
    for (int d = 0; d < std::min(M, kDiceAltDepths); ++d) {
        const float* c = col + size_t(d) * size_t(V);
        alt[d] = kInvalidProposal;
        alt_prob[d] = 0.0f;
        if (draft[d] < 0) continue;   // poisoned or fully masked
        alt[d] = markov_best_excluding(c, V, draft[d]);
        if (alt[d] < 0) continue;
        const float mx = c[draft[d]];
        for (int v = 0; v < V; ++v) row[size_t(v)] = c[v] - mx;
        exp_fn(row.data(), row.size());
        float sums[kSubGroup]{};
        for (int k = 0; k * detail::kArgmaxChunk < V; ++k) {
            float lanes[kSubGroup]{};
            for (int v = k * detail::kArgmaxChunk; v < std::min(V, (k + 1) * detail::kArgmaxChunk); ++v)
                lanes[v % kSubGroup] += row[size_t(v)];
            sums[k % kSubGroup] += dsv41_mxfp4::butterfly16(lanes);
        }
        const float sum = dsv41_mxfp4::butterfly16(sums);
        if (sum > 0.0f && sum < inf) alt_prob[d] = row[size_t(alt[d])] / sum;
    }
    for (int d = 0; d < std::min(M - 1, kDiceChildren); ++d) {
        child[d] = kInvalidProposal;
        if (conf_proj) child_conf[d] = confidence(alt[d], d + 1);
        if (alt[d] < 0) continue;
        const float* b = base + size_t(d + 1) * size_t(V);
        for (int v = 0; v < V; ++v)
            row[size_t(v)] = b[v] + markov_bias_cpu(w2 + size_t(v) * kMarkovRank, w1 + size_t(alt[d]) * kMarkovRank);
        child[d] = argmax_markov_proposal(row.data(), V);
    }
}

// Wave-30D DICE: the draft tree with the most expected accepted tokens under a simple estimate of what the target
// accepts, within min(kMaxTreeM, cap + 1) nodes. A node counts only when all its ancestors are accepted, so its value is
//   chain[k]   conf[0] * .. * conf[k]
//   alt[d]     P(chain[d - 1]) * min(alt_prob[d], 1 - conf[d])     the target takes chain[d] or alt[d], never both
//   child[d]   P(alt[d]) * child_conf[d]
// The spine goes in whole: the drafter's width policy already chose its length. Then siblings and children go in, most
// likely first, each at least min_gain likely. A spare node is simply filled. In a full tree a candidate replaces the
// last spine draft only when it is more than min_gain likelier; chain[0], and a spine draft with a sibling in the tree,
// always stay. The [min_conf, max_conf) band and the sibling floor of build_dspark_tree do not apply: min_gain bounds the
// whole path instead.
// A token outside [0, vocab), a sibling equal to its spine draft, or a factor outside (0, 1] (NaN included) makes a
// candidate and everything below it ineligible. Without conf or alt_prob nothing can be ranked and the plain chain
// comes back. A child below a stop token is a wasted node, never a wrong one: walk_dspark_tree ends at the stop token.
// Nodes are in topological order: chain[k], alt[k], child[k] for each k. Siblings need d < n_chain, so no node is
// deeper than max(n_chain, d + 2) drafts; the caller only has child[d] when it drafted at least d + 2 rows.
inline constexpr float kDiceMinGainDefault = 0.10f;

inline DsparkTreeProposal build_dspark_dice_tree(int32_t anchor, const int32_t* chain, int n_chain, const float* conf,
                                                 const int32_t* alt, const float* alt_prob, int n_alt,
                                                 const int32_t* child, const float* child_conf, int n_child, int cap,
                                                 float min_gain = kDiceMinGainDefault, int vocab = kVocab) {
    if (n_chain < 0 || n_alt < 0 || n_child < 0 || cap < 0 || (n_chain && !chain) || (n_alt && !alt) ||
        (n_child && !child) || anchor < 0 || anchor >= vocab)
        throw std::invalid_argument("dspark dice tree: invalid proposal");
    const int budget = 1 + std::min(cap, dsv41_attn::kMaxTreeM - 1);
    int spine = std::min(n_chain, budget - 1), used = 0;
    const auto unit = [](float p) { return p > 0.0f && p <= 1.0f; };   // false for NaN
    float p_chain[dsv41_attn::kMaxTreeM] = {};                         // [k]: P(chain[0..k) accepted)
    p_chain[0] = 1.0f;
    for (int k = 0; k < spine; ++k) p_chain[k + 1] = conf && unit(conf[k]) ? p_chain[k] * conf[k] : 0.0f;

    float p_alt[kDiceAltDepths] = {}, p_child[kDiceChildren] = {};     // 0: ineligible
    if (conf && alt_prob && min_gain >= 0.0f && min_gain <= 1.0f) {
        for (int d = 0; d < std::min({spine, n_alt, kDiceAltDepths}); ++d) {
            if (alt[d] < 0 || alt[d] >= vocab || alt[d] == chain[d] || !unit(alt_prob[d]) || !unit(conf[d])) continue;
            p_alt[d] = p_chain[d] * std::min(alt_prob[d], 1.0f - conf[d]);
            if (d < std::min(n_child, kDiceChildren) && child_conf && child[d] >= 0 && child[d] < vocab && unit(child_conf[d]))
                p_child[d] = p_alt[d] * child_conf[d];
        }
    }
    bool use_alt[kDiceAltDepths] = {}, use_child[kDiceChildren] = {};
    int deepest_alt = -1;
    for (;;) {
        // The likeliest candidate whose parent is in the tree; the first one listed wins a tie.
        float best = 0.0f;
        int pick = -1;
        for (int d = 0; d < std::min(spine, kDiceAltDepths); ++d)
            if (!use_alt[d] && p_alt[d] > best) best = p_alt[pick = d];
        for (int d = 0; d < kDiceChildren; ++d)
            if (use_alt[d] && !use_child[d] && p_child[d] > best) best = p_child[d], pick = kDiceAltDepths + d;
        if (pick < 0 || best < min_gain) break;
        if (1 + spine + used >= budget) {
            const int keep = std::max({1, deepest_alt + 1, pick < kDiceAltDepths ? pick + 1 : 0});
            if (spine <= keep || !(best > p_chain[spine] + min_gain)) {
                // A sibling of the last spine draft may be blocked where a less likely candidate is not.
                if (pick >= kDiceAltDepths) p_child[pick - kDiceAltDepths] = 0.0f;
                else p_alt[pick] = 0.0f;
                continue;
            }
            --spine;
        }
        ++used;
        if (pick >= kDiceAltDepths) {
            use_child[pick - kDiceAltDepths] = true;
        } else {
            use_alt[pick] = true;
            deepest_alt = std::max(deepest_alt, pick);
        }
    }

    DsparkTreeProposal t;
    const auto add = [&t](int32_t tok, int parent) {
        t.tok[t.M] = tok;
        t.parent_idx[t.M] = int8_t(parent);
        return t.M++;
    };
    int prev = add(anchor, -1);
    t.n_spine = spine;
    for (int k = 0; k < spine; ++k) {
        const int node = add(chain[k], prev);
        if (k < kDiceAltDepths && use_alt[k]) {
            const int sib = add(alt[k], prev);
            if (k < kDiceChildren && use_child[k]) add(child[k], sib);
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

// Wave-30F: attention reads the ring and the block's own keys in place, so the window copy and its launch go away.
inline bool dspark_ring_direct_enabled() noexcept {
    static const bool on = [] {
        const char* s = std::getenv("B70_DSV41_DSPARK_RING_DIRECT");
        return !(s && s[0] == '0' && s[1] == '\0');
    }();
    return on;
}

// Keys j = 0..count-1 of a block: the last `prev` ring rows, oldest first, then the block's own rows. each(j0, step, f)
// calls f(j, load) for j = j0, j0 + step, ... in order, with load(d) = dimension d of key j as FP32. DsparkWindowKeys
// reads the copied window. DsparkRingKeys reads the sources of that copy, one loop per contiguous run, and rounds the
// block's rows to FP16 exactly as the copy does. Card 4, B = 5, copy included: a source test per key 0.78x, one loop per
// run 0.94x, plus the query in registers 1.30x, plus unrolling, which puts the key loads in flight together, 1.48-1.57x.
struct DsparkWindowKeys {
    static constexpr bool kQueryInRegs = false;
    const sycl::half* window;
    int count;
    template <class F>
    void each(int j, int step, F&& f) const {
        for (; j < count; j += step) {
            const sycl::half* key = window + j * kHeadDim;
            f(j, [key](int d) { return float(key[d]); });
        }
    }
};
struct DsparkRingKeys {
    static constexpr bool kQueryInRegs = true;
    static constexpr int kUnroll = 8;
    const sycl::half* run0;   // key j < wrap at run0 + j * kHeadDim
    const sycl::half* run1;   // key wrap <= j < prev
    const float* own;         // key prev <= j < count
    int wrap, prev, count;
    DsparkRingKeys(const sycl::half* ring, const float* kv, int pos0, int prev_, int count_)
        : wrap(std::min(prev_, kSwa - (pos0 - prev_) % kSwa)), prev(prev_), count(count_) {
        run0 = ring + size_t((pos0 - prev_) % kSwa) * kHeadDim;
        run1 = ring;
        own = kv;
    }
    template <class F>
    void each(int j, int step, F&& f) const {
#pragma unroll kUnroll
        for (; j < wrap; j += step) {
            const sycl::half* key = run0 + size_t(j) * kHeadDim;
            f(j, [key](int d) { return float(key[d]); });
        }
#pragma unroll kUnroll
        for (; j < prev; j += step) {
            const sycl::half* key = run1 + size_t(j - wrap) * kHeadDim;
            f(j, [key](int d) { return float(key[d]); });
        }
        for (; j < count; j += step) {
            const float* key = own + size_t(j - prev) * kHeadDim;
            f(j, [key](int d) { return float(sycl::half(key[d])); });
        }
    }
};

// Mode 2 never commits speculative keys. Scratch holds (kSwa + B) FP16 rows; ring_direct leaves it untouched.
inline void attend_dspark_block(sycl::queue& q, const sycl::half* ring_f16, const float* q_rot_dev,
                                const float* kv_rot_dev, const float* attn_sinks_dev, int pos0, int B,
                                sycl::half* scratch_win_f16, float* attn_derope_out_dev,
                                bool fuse_rope = dspark_fuse_attn_rope_enabled(),
                                bool ring_direct = dspark_ring_direct_enabled()) {
    namespace attn = dsv41_attn::detail;
    attn::ordered(q);
    const int prev = detail::block_history(pos0, B), count = prev + B;
    const size_t n = size_t(B) * kQDim;
    attn::check_buffers({{scratch_win_f16, size_t(kSwa + B) * kHeadDim}, {attn_derope_out_dev, n}},
                        {{ring_f16, kSwa * kHeadDim}, {q_rot_dev, n}, {kv_rot_dev, size_t(B) * kHeadDim},
                         {attn_sinks_dev, kHeads}});
    if (!ring_direct) attn::elements(q, size_t(count) * kHeadDim, [=](size_t i) {
        const int t = int(i / kHeadDim);
        if (t < prev)
            scratch_win_f16[i] = ring_f16[((pos0 - prev + t) % kSwa) * kHeadDim + i % kHeadDim];
        else
            scratch_win_f16[i] = sycl::half(kv_rot_dev[i - prev * kHeadDim]);
    });
    constexpr int wg = attn::kWG;
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    const auto rope = attn::resolve_rope(0);
    const auto launch = [&](auto keys) { q.submit([&](sycl::handler& h) {
        attn::LocalFloats logits(count, h), partial(kSubGroup, h);
        h.parallel_for(sycl::nd_range<1>{size_t(B) * kHeads * wg, wg}, attn::Kernel{[=](sycl::nd_item<1> it) {
            const size_t head = it.get_group(0);
            const int lane = it.get_local_linear_id();
            const auto sg = it.get_sub_group();
            const float* query = q_rot_dev + head * kHeadDim;
            const float sink = attn_sinks_dev[head % kHeads];
            float mx = sink;
            constexpr bool in_regs = decltype(keys)::kQueryInRegs;
            constexpr int per_lane = kHeadDim / kSubGroup;
            [[maybe_unused]] float qv[in_regs ? per_lane : 1];
            if constexpr (in_regs) {
#pragma unroll
                for (int i = 0; i < per_lane; ++i) qv[i] = query[int(sg.get_local_linear_id()) + i * kSubGroup];
            }
            keys.each(sg.get_group_linear_id(), kSubGroup, [&](int j, auto load) {
                float dot = 0;
                if constexpr (in_regs) {
#pragma unroll
                    for (int i = 0; i < per_lane; ++i)
                        dot += qv[i] * load(int(sg.get_local_linear_id()) + i * kSubGroup);
                } else {
#pragma unroll 4
                    for (int d = sg.get_local_linear_id(); d < kHeadDim; d += kSubGroup) dot += query[d] * load(d);
                }
                const float score = attn::sum16(sg, dot) * scale;
                if (sg.get_local_linear_id() == 0) logits[j] = score;
                mx = sycl::fmax(mx, score);
            });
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
            keys.each(0, 1, [&](int j, auto load) {
                lo += logits[j] * load(lane);
                hi += logits[j] * load(lane + wg);
            });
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
    }); };
    if (ring_direct) launch(DsparkRingKeys(ring_f16, kv_rot_dev, pos0, prev, count));
    else launch(DsparkWindowKeys{scratch_win_f16, count});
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
        const size_t offset = size_t(step) * V;
        const int32_t prev = tok[step];
        const bool valid = prev >= 0 && prev < V;
        run(it, base + offset, valid ? w1 + size_t(prev) * kMarkovRank : nullptr, w2, col + offset, pv, pi, V, 0,
            w1p, values, indices);
    }

    // One chunk of a vocabulary range: `rows` rows whose first one is global row v_base (0 for the whole head). w2,
    // base_row and col_row start at that row; w1_row is the previous token's BF16 row, null for an invalid token.
    // Stored indices are global. WriteCol = false (Wave-30D leaf steps) leaves out the column; col_row may be null.
    template <bool WriteCol = true>
    static void run(const sycl::nd_item<1>& it, const float* base_row, const uint16_t* w1_row, const uint16_t* w2,
                    float* col_row, float* pv, int32_t* pi, int rows, int v_base,
                    const sycl::local_accessor<float, 1>& w1p, const sycl::local_accessor<float, 1>& values,
                    const sycl::local_accessor<int32_t, 1>& indices) {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const int row = int(sg.get_group_linear_id());
        const int c = int(it.get_group(0));
        const int start = c * kArgmaxChunk;
        const int end = sycl::min(start + kArgmaxChunk, rows);
        const int tid = int(it.get_local_linear_id());
        constexpr float nan = std::numeric_limits<float>::quiet_NaN();
        constexpr float inf = std::numeric_limits<float>::infinity();
        if (!w1_row) {
            if constexpr (WriteCol)
                for (int v = start + tid; v < end; v += wg) col_row[v] = nan;
            if (tid == 0) {
                pv[c] = nan;
                pi[c] = kPoisonIdx;
            }
            return;
        }

        // Transpose in SLM so every subgroup can read its lane slices
        // contiguously, then reuse those 16 coefficients for up to 64 dots.
        w1p[lane * kSubGroup + row] = bf16_dev(w1_row[row * kRankPerLane + lane]);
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
                const float x = base_row[v] + s;
                if constexpr (WriteCol) col_row[v] = x;
                poison = poison || !(x < inf);
                if (x > -inf && (bi < 0 || x >= bv)) {
                    bv = x;
                    bi = v_base + v;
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

// Confidence of one row: hr [H] is its HC output, prev the token before it.
inline void conf_row(const sycl::sub_group& sg, const float* hr, const uint16_t* w1, const float* cp, int32_t prev, int H,
                     float* out) {
    const int lane = int(sg.get_local_linear_id());
    if (prev < 0 || prev >= kVocab) {
        if (lane == 0) *out = std::numeric_limits<float>::quiet_NaN();
        return;
    }
    const uint16_t* w1p = w1 + size_t(prev) * kMarkovRank;
    const int F = H + kMarkovRank;
    float s = 0.0f;
    for (int k = lane; k < F; k += kSubGroup) {
        const float f = k < H ? hr[k] : bf16_dev(w1p[k - H]);
        s = s + cp[k] * f;
    }
    s = sg_sum(sg, s);
    if (lane == 0) *out = 1.0f / (1.0f + sycl::exp(-s));
}

struct ConfHead : Properties {
    const float* hc;
    const uint16_t* w1;
    const float* cp;
    const int32_t* tok;
    float* conf;
    int H, step;
    void operator()(sycl::nd_item<1> it) const {
        conf_row(it.get_sub_group(), hc + size_t(step) * H, w1, cp, tok[step], H, conf + step);
    }
};

// Wave-30E: every confidence of a draft block in one launch, a sub-group per row, once the chain has all its tokens (a
// row reads tok[row] and nothing another row writes). Groups [0, M) are ConfHead's steps; group M + d is Wave-30D's child
// d, row d + 1 after alt_tok[d]. Bits equal one ConfHead per row.
struct ConfHeadBlock : Properties {
    const float* hc;
    const uint16_t* w1;
    const float* cp;
    const int32_t* tok;
    float* conf;
    const int32_t* alt_tok;
    float* child_conf;
    int H, M;
    void operator()(sycl::nd_item<1> it) const {
        const int g = int(it.get_group(0)), d = g - M;
        const bool child = d >= 0;
        conf_row(it.get_sub_group(), hc + size_t(child ? d + 1 : g) * H, w1, cp, child ? alt_tok[d] : tok[g], H,
                 child ? child_conf + d : conf + g);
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

// Running winner over (value, index) pairs: ties to the higher index, any poisoned pair poisons the result.
struct Best {
    float v = -std::numeric_limits<float>::infinity();
    int32_t i = kInvalidProposal;
    bool poison = false;
    void take(float x, int32_t xi) {
        poison = poison || (xi == kPoisonIdx) || !(x < std::numeric_limits<float>::infinity());
        if (xi >= 0 && x > -std::numeric_limits<float>::infinity() && (i < 0 || x > v || (x == v && xi > i))) {
            v = x;
            i = xi;
        }
    }
    void close() {
        if (!poison) return;
        v = std::numeric_limits<float>::quiet_NaN();
        i = kPoisonIdx;
    }
};

// The chunk winners (pv, pi)[0..chunks) reduced to one pair on every lane.
inline void reduce_chunks(const sycl::sub_group& sg, const float* pv, const int32_t* pi, int chunks, float& bv,
                          int32_t& bi) {
    Best best;
    const int lane = int(sg.get_local_linear_id());
    for (int t = 0; t < (chunks + kSubGroup - 1) / kSubGroup; ++t) {
        const int c = t * kSubGroup + lane;
        if (c < chunks) best.take(pv[c], pi[c]);
    }
    best.close();
    bv = best.v;
    bi = best.i;
    sg_argmax(sg, bv, bi);
}

struct ArgmaxFinal : Properties {
    const float* pv;
    const int32_t* pi;
    int32_t* tok;
    int chunks, step;
    void operator()(sycl::nd_item<1> it) const {
        const sycl::sub_group sg = it.get_sub_group();
        float bv;
        int32_t bi;
        reduce_chunks(sg, pv, pi, chunks, bv, bi);
        if (sg.get_local_linear_id() == 0) tok[step + 1] = bi >= 0 ? bi : kInvalidProposal;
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
        const int c = int(it.get_group(0)) * kRowsPerWg + int(it.get_sub_group().get_group_linear_id());
        if (c >= chunks) return;
        const float* row = col + size_t(step) * V;
        const int32_t ex = tok[step + 1];
        // ArgmaxFinal already found the row maximum. Include it in the
        // softmax sum while excluding it from the sibling competition.
        const bool normalize = part_sum && ex >= 0 && ex < V;
        run(it.get_sub_group(), c, row, ex, normalize, normalize ? row[ex] : 0.0f, pv, pi, part_sum, V, 0);
    }

    // Chunk c of the `rows` rows that start at global row v_base (row[0] is that row). ex and the stored indices are
    // global; mx is the whole row's maximum.
    static void run(const sycl::sub_group& sg, int c, const float* row, int32_t ex, bool normalize, float mx, float* pv,
                    int32_t* pi, float* part_sum, int rows, int v_base) {
        const int lane = int(sg.get_local_linear_id());
        float sum = 0.0f;
        float bv = -std::numeric_limits<float>::infinity();
        int32_t bi = kInvalidProposal;
        bool poison = false;
        for (int t = 0; t < kArgmaxChunk / kSubGroup; ++t) {
            const int k = c * kArgmaxChunk + t * kSubGroup + lane;
            if (k < rows) {
                const float x = row[k];
                poison = poison || !(x < std::numeric_limits<float>::infinity());
                if (normalize) sum += sycl::exp(x - mx);  // -inf masks contribute zero
                if (v_base + k != ex && x > -std::numeric_limits<float>::infinity() && (bi < 0 || x >= bv)) {
                    bv = x;
                    bi = v_base + k;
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
    if (a.conf_proj)
        ev = q.parallel_for(sycl::nd_range<1>{size_t(a.M) * kSubGroup, size_t(kSubGroup)},
                            ConfHeadBlock{{}, a.hc_out, a.w1, a.conf_proj, a.tok, a.conf, nullptr, nullptr, a.H, a.M});
    return ev;
}

// ---- Wave-30C (B70_DSV41_DSPARK_TP_HEAD): head and Markov chain over six cards ---------------------------------------
// The one-card chain above, split by vocabulary row (kTpHead* constants). Per draft block:
//   owner    head_in sits in its exported region; message 0 {anchor, w1[anchor]} is pushed to every peer
//   peers    pull head_in, run their head rows; owner runs its own rows meanwhile
//   step i   every rank: col + chunk argmax over its rows; peers push one {max, index} reply; the owner reduces the six
//            pairs, writes tok[i + 1] and pushes message i + 1 {tok[i + 1], its logit, w1[tok[i + 1]]}
//   sibling  (rows 0..1, DDTree) message i + 1 also names the excluded token: peers reply {max, index, 21 chunk sums}
//   dice     (Wave-30D, Args::dice) siblings on rows 0..3; the owner pushes w1[alt[d]] (d < 2) as an extra message, every
//            rank redoes row d + 1's step from it without storing the column, and the pairs reduce to child[d]
// No logits cross the cards. Maximum with ties to the higher index is associative, and the softmax sum is folded from
// all 127 chunk sums in the one-card order, so every output bit equals launch_markov_head's.
//
// Cards synchronize through sequence words in device memory, like the EP6 GPU route: payload, release fence, sequence.
// A reader polls only its own card's memory and gives up after poll_limit loads (sticky; the owner then writes
// kTpHeadTimeout into tok). Queues that share a device cannot wait for each other on the card, so there the host
// drains the writers before it submits a reader; the kernels are the same.
namespace tp_head {
using detail::kPoisonIdx;
using detail::Properties;
using Seq = sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::system,
                             sycl::access::address_space::global_space>;
inline constexpr int32_t kTpHeadTimeout = -3;   // in tok[1..]: a peer never answered; the block has to be redrafted
inline constexpr int kRanks = kTpHeadPeers + 1;

struct alignas(64) Msg {
    int32_t prev;   // the step's previous token, -1 when the chain is already invalid
    float mx;       // its logit in the row that chose it (sibling pass)
    uint32_t pad[14];
    uint16_t w1[kMarkovRank];
};
struct alignas(64) Reply {
    float val;
    int32_t idx;   // global row, kInvalidProposal or kPoisonIdx
};
struct alignas(64) AltReply {
    float val;
    int32_t idx;
    float sum[kTpHeadPeerChunks];
};
// The sequence word has a cache line of its own ahead of the payload.
template <class T>
struct Slot {
    alignas(64) uint32_t seq;
    T body;
};
// Child d of Wave-30D uses message slot kChildMsg + d and reply slot kChildReply + d.
inline constexpr int kChildMsg = kBlockSize + 1, kMsgSlots = kChildMsg + kDiceChildren;
inline constexpr int kChildReply = kBlockSize, kReplySlots = kChildReply + kDiceChildren;
// One exported region per rank; both roles share the type.
struct Region {
    alignas(256) uint32_t tag;
    alignas(64) uint32_t timeout;                              // sticky, local to the card
    alignas(64) float mx[kBlockSize];                          // owner scratch: logit of tok[i + 1]
    Slot<Msg> msg[kMsgSlots];                                  // owner -> peer: the chain's, then the children's
    Slot<Reply> reply[kReplySlots][kTpHeadPeers];              // peer -> owner: likewise
    Slot<AltReply> alt[kDiceAltDepths][kTpHeadPeers];          // peer -> owner
    alignas(256) float head_in[kBlockSize * kHidden];          // owner writes, peers pull
};
static_assert(sizeof(Msg) == 576 && sizeof(Slot<Reply>) == 128 && sizeof(Slot<AltReply>) == 192);
inline constexpr size_t kRegionBytes = (sizeof(Region) + 4095) / 4096 * 4096;

struct PeerRegions {
    Region *p0, *p1, *p2, *p3, *p4;
    Region* ptr(int r) const { return r == 0 ? p0 : r == 1 ? p1 : r == 2 ? p2 : r == 3 ? p3 : p4; }
};

inline bool poll(uint32_t& word, uint32_t& timeout, uint32_t seq, uint32_t limit) {
    Seq failed(timeout), ready(word);
    if (failed.load(sycl::memory_order::relaxed) != 0u) return false;
    for (uint32_t n = 0; ready.load(sycl::memory_order::acquire) != seq;)
        if (++n >= limit) {
            failed.store(1u, sycl::memory_order::relaxed);
            return false;
        }
    return true;
}

inline void push_seq(uint32_t* word, uint32_t seq) {
    dsv41_ep::gpu_route_detail::store_peer_seq(word, seq);
}

// Message `slot` to all peers. One 16-lane work-group.
inline void publish(const sycl::nd_item<1>& it, const PeerRegions& peers, int slot, int32_t prev, float mx,
                    const uint16_t* w1, uint32_t seq) {
    const int lane = int(it.get_local_linear_id());
    const bool valid = prev >= 0 && prev < kVocab;
    const uint16_t* src = valid ? w1 + size_t(prev) * kMarkovRank : w1;
#pragma unroll
    for (int j = 0; j < kMarkovRank / 2 / kSubGroup; ++j) {
        const int d = j * kSubGroup + lane;
        uint32_t v = 0u;
        if (valid) std::memcpy(&v, src + 2 * d, sizeof(v));
#pragma unroll
        for (int r = 0; r < kTpHeadPeers; ++r) std::memcpy(peers.ptr(r)->msg[slot].body.w1 + 2 * d, &v, sizeof(v));
    }
    if (lane == 0) {
#pragma unroll
        for (int r = 0; r < kTpHeadPeers; ++r) {
            peers.ptr(r)->msg[slot].body.prev = valid ? prev : kInvalidProposal;
            peers.ptr(r)->msg[slot].body.mx = mx;
        }
    }
    sycl::group_barrier(it.get_group(), sycl::memory_scope::system);
    if (lane == 0) {
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
#pragma unroll
        for (int r = 0; r < kTpHeadPeers; ++r) push_seq(&peers.ptr(r)->msg[slot].seq, seq);
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
    }
}

struct Start : Properties {
    PeerRegions peers;
    const uint16_t* w1;
    int32_t* tok;
    int32_t anchor;
    uint32_t seq;
    void operator()(sycl::nd_item<1> it) const {
        if (it.get_local_linear_id() == 0) tok[0] = anchor;
        publish(it, peers, 0, anchor, 0.0f, w1, seq);
    }
};

// Peer: wait for message `slot` and copy it out of the exported region.
struct WaitMsg : Properties {
    Region* own;
    Msg* out;
    int slot;
    uint32_t seq, limit;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        bool ok = lane != 0 || poll(own->msg[slot].seq, own->timeout, seq, limit);
        ok = sycl::group_broadcast(sg, ok, 0);
        if (!ok) {
            if (lane == 0) {
                out[slot].prev = kInvalidProposal;
                out[slot].mx = 0.0f;
            }
            return;
        }
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
        const Msg& in = own->msg[slot].body;
#pragma unroll
        for (int j = 0; j < kMarkovRank / 2 / kSubGroup; ++j) {
            const int d = j * kSubGroup + lane;
            uint32_t v = 0u;
            std::memcpy(&v, in.w1 + 2 * d, sizeof(v));
            std::memcpy(out[slot].w1 + 2 * d, &v, sizeof(v));
        }
        if (lane == 0) {
            out[slot].prev = in.prev;
            out[slot].mx = in.mx;
        }
    }
};

struct PullHeadIn : Properties {
    const float* src;  // the owner's region as this card maps it
    uint32_t* fail;    // peer's local sticky timeout flag
    float* dst;
    size_t n4;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= n4) return;
        struct alignas(16) F4 {
            float v[4];
        };
        F4 x{};
        if (!fail || Seq(*fail).load(sycl::memory_order::relaxed) == 0u) {
            std::memcpy(&x, src + i * 4, sizeof(x));
        }
        std::memcpy(dst + i * 4, &x, sizeof(x));
    }
};

// MarkovColArgmaxPartial over one rank's rows; base and col are [M, rows]. The previous token is tok[slot] (owner) or
// message `slot` (peers): the chain has slot == step. WriteCol = false: a leaf step, col unused.
template <bool Owner, bool WriteCol = true>
struct MarkovShard : Properties {
    const float* base;
    const uint16_t *w1, *w2;   // owner: the whole w1; w2 starts at this rank's first row
    const int32_t* tok;        // owner
    const Msg* msg;            // peers
    float* col;
    float* pv;
    int32_t* pi;
    int rows, v_base, step, slot;
    sycl::local_accessor<float, 1> w1p, values;
    sycl::local_accessor<int32_t, 1> indices;
    void operator()(sycl::nd_item<1> it) const {
        const uint16_t* w1_row = nullptr;
        if constexpr (Owner) {
            const int32_t prev = tok[slot];
            if (prev >= 0 && prev < kVocab) w1_row = w1 + size_t(prev) * kMarkovRank;
        } else if (msg[slot].prev >= 0) {
            w1_row = msg[slot].w1;
        }
        const size_t off = size_t(step) * size_t(rows);
        float* col_row = nullptr;
        if constexpr (WriteCol) col_row = col + off;
        detail::MarkovColArgmaxPartial::run<WriteCol>(it, base + off, w1_row, w2, col_row, pv, pi, rows, v_base, w1p,
                                                      values, indices);
    }
};

// Peer: reduce this rank's chunks and push the pair (and the sibling pass's chunk sums) to the owner.
template <bool Alt>
struct SendReply : Properties {
    Region *own, *owner;
    const float* pv;
    const int32_t* pi;
    const float* ps;   // Alt with probabilities, else null
    int rank, step;
    uint32_t seq;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        float bv;
        int32_t bi;
        detail::reduce_chunks(sg, pv, pi, kTpHeadPeerChunks, bv, bi);
        uint32_t* word;
        if constexpr (Alt) {
            AltReply& out = owner->alt[step][rank].body;
            if (ps)
                for (int c = lane; c < kTpHeadPeerChunks; c += kSubGroup) out.sum[c] = ps[c];
            if (lane == 0) {
                out.val = bv;
                out.idx = bi;
            }
            word = &owner->alt[step][rank].seq;
        } else {
            Reply& out = owner->reply[step][rank].body;
            if (lane == 0) {
                out.val = bv;
                out.idx = bi;
            }
            word = &owner->reply[step][rank].seq;
        }
        sycl::group_barrier(it.get_group(), sycl::memory_scope::system);
        // After a timeout stay silent: the owner must not take a reply to a message that never came.
        if (lane == 0 && Seq(own->timeout).load(sycl::memory_order::relaxed) == 0u) {
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
            push_seq(word, seq);
            sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::system);
        }
    }
};

// Owner: wait for the five replies of `slots`, then fold them in rank order with this card's own chunks last.
template <class T>
inline bool collect(const sycl::sub_group& sg, Region* own, Slot<T>* slots, const float* pv, const int32_t* pi,
                    uint32_t seq, uint32_t limit, float& bv, int32_t& bi) {
    bool ok = true;
    if (sg.get_local_linear_id() == 0)
        for (int r = 0; r < kTpHeadPeers && ok; ++r) ok = poll(slots[r].seq, own->timeout, seq, limit);
    ok = sycl::group_broadcast(sg, ok, 0);
    if (!ok) {
        bv = 0.0f;
        bi = kInvalidProposal;
        return false;
    }
    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::system);
    float ov;
    int32_t oi;
    detail::reduce_chunks(sg, pv, pi, kTpHeadOwnerChunks, ov, oi);
    detail::Best best;
#pragma unroll
    for (int r = 0; r < kTpHeadPeers; ++r) best.take(slots[r].body.val, slots[r].body.idx);
    best.take(ov, oi);
    best.close();
    bv = best.v;
    bi = best.i;
    return true;
}

struct Reduce : Properties {
    Region* own;
    PeerRegions peers;
    const uint16_t* w1;
    const float* pv;
    const int32_t* pi;
    int32_t* tok;
    int step;
    bool send;   // somebody still needs message step + 1
    uint32_t seq, limit;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        float bv;
        int32_t bi;
        const bool ok = collect(sg, own, own->reply[step], pv, pi, seq, limit, bv, bi);
        const int32_t next = bi >= 0 ? bi : kInvalidProposal;
        const float mx = bi >= 0 ? bv : 0.0f;
        if (sg.get_local_linear_id() == 0) {
            tok[step + 1] = ok ? next : kTpHeadTimeout;
            own->mx[step] = mx;
        }
        if (ok && send) publish(it, peers, step + 1, next, mx, w1, seq);
    }
};

// ArgmaxExcludingPartial over one rank's rows of Markov row `step`.
template <bool Owner>
struct AltShard : Properties {
    const float* col;
    const int32_t* tok;   // owner
    const Region* own;    // owner
    const Msg* msg;       // peers
    float* pv;
    int32_t* pi;
    float* ps;
    int rows, v_base, step, chunks;
    void operator()(sycl::nd_item<1> it) const {
        const int c = int(it.get_group(0)) * detail::kRowsPerWg + int(it.get_sub_group().get_group_linear_id());
        if (c >= chunks) return;
        const int32_t ex = Owner ? tok[step + 1] : msg[step + 1].prev;
        const float mx = Owner ? own->mx[step] : msg[step + 1].mx;
        const bool normalize = ps && ex >= 0 && ex < kVocab;
        detail::ArgmaxExcludingPartial::run(it.get_sub_group(), c, col + size_t(step) * size_t(rows), ex, normalize, mx,
                                            pv, pi, ps, rows, v_base);
    }
};

struct AltReduce : Properties {
    Region* own;
    const float* pv;
    const int32_t* pi;
    const float* ps;
    int32_t* tok;
    int32_t* alt;
    float* alt_prob;   // null: no softmax
    int step;
    uint32_t seq, limit;
    void operator()(sycl::nd_item<1> it) const { (void)reduce(it); }
    // The sibling on every lane, kInvalidProposal when there is none, kTpHeadTimeout when a peer never answered.
    int32_t reduce(const sycl::nd_item<1>& it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const Slot<AltReply>* in = own->alt[step];
        float bv;
        int32_t bi;
        const bool ok = collect(sg, own, own->alt[step], pv, pi, seq, limit, bv, bi);
        float sum = 0.0f;
        if (ok && alt_prob) {
            // ArgmaxExcludingFinal's order: lane c % 16 adds its chunks in increasing c, then the butterfly. All lanes
            // run the same number of rounds: with `c < kTpHeadTotalChunks` as the loop condition the B70 AOT build lost
            // the whole sum of lane 15, the one lane that leaves a round early (127 chunks).
            constexpr int peer_chunks = kTpHeadPeers * kTpHeadPeerChunks;
            for (int t = 0; t < (kTpHeadTotalChunks + kSubGroup - 1) / kSubGroup; ++t) {
                const int c = t * kSubGroup + lane;
                if (c < peer_chunks) sum += in[c / kTpHeadPeerChunks].body.sum[c % kTpHeadPeerChunks];
                else if (c < kTpHeadTotalChunks) sum += ps[c - peer_chunks];
            }
            sum = detail::sg_sum(sg, sum);
        }
        const int32_t best = !ok ? kTpHeadTimeout : bi >= 0 ? bi : kInvalidProposal;
        if (lane != 0) return best;
        if (!ok) {
            tok[step + 1] = kTpHeadTimeout;
            alt[step] = kInvalidProposal;
            if (alt_prob) alt_prob[step] = 0.0f;
            return best;
        }
        alt[step] = best;
        if (alt_prob) {
            const int32_t ex = tok[step + 1];
            alt_prob[step] = bi >= 0 && ex >= 0 && ex < kVocab && sum > 0.0f && sycl::isfinite(sum)
                ? sycl::exp(bv - own->mx[step]) / sum : 0.0f;
        }
        return best;
    }
};

// AltReduce that also hands the sibling to the peers as the previous token of child `r.step`.
struct AltReduceSend : Properties {
    AltReduce r;
    PeerRegions peers;
    const uint16_t* w1;
    void operator()(sycl::nd_item<1> it) const {
        const int32_t best = r.reduce(it);
        if (best != kTpHeadTimeout) publish(it, peers, kChildMsg + r.step, best, 0.0f, w1, r.seq);
    }
};

struct ChildReduce : Properties {
    Region* own;
    const float* pv;
    const int32_t* pi;
    int32_t* tok;
    int32_t* child;
    int d;
    uint32_t seq, limit;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        float bv;
        int32_t bi;
        const bool ok = collect(sg, own, own->reply[kChildReply + d], pv, pi, seq, limit, bv, bi);
        if (sg.get_local_linear_id() != 0) return;
        child[d] = ok && bi >= 0 ? bi : kInvalidProposal;
        if (!ok) tok[d + 2] = kTpHeadTimeout;   // row d + 1's draft: exists, and the host checks it
    }
};

// The six exported regions and the ten directed edges the chain uses (owner <-> each peer). A shared context needs no
// mapping; other contexts map each other's region over Level Zero IPC, as Dsv41Ep6Comm does for its own region. Every
// mapping is checked by reading the producer's tag through it. ok() is false, with a reason, when any edge is missing.
// Queues and contexts must outlive the link.
class Link {
public:
    // mailbox: the cards may wait for each other's memory (Dsv41Ep6Comm::gpu_mailbox_ready()).
    Link(const std::array<sycl::queue*, kRanks>& queues, bool mailbox) : q_(queues) {
        for (auto* q : q_)
            if (!q || !q->is_in_order()) throw std::invalid_argument("dspark tp head: needs six in-order queues");
        for (int a = 0; a < kRanks; ++a)
            for (int b = 0; b < a; ++b) {
                host_sync_ |= q_[size_t(a)]->get_device() == q_[size_t(b)]->get_device();
                shared_ &= q_[size_t(a)]->get_context() == q_[size_t(b)]->get_context();
            }
        try {
            if (!host_sync_ && !mailbox) why_ = "no GPU mailboxes between these cards";
            else connect();
        } catch (...) {
            release();
            throw;
        }
        ok_ = why_.empty();
        if (!ok_) release();
    }
    ~Link() { release(); }
    Link(const Link&) = delete;
    Link& operator=(const Link&) = delete;

    bool ok() const noexcept { return ok_; }
    const std::string& why() const noexcept { return why_; }
    bool host_sync() const noexcept { return host_sync_; }
    bool ipc() const noexcept { return !shared_; }
    sycl::queue& queue(int r) const { return *q_[size_t(r)]; }
    Region* own(int r) const noexcept { return own_[size_t(r)]; }
    Region* owner_from(int peer) const noexcept { return owner_from_[size_t(peer)]; }
    PeerRegions peers_from_owner() const noexcept {
        const auto& p = peer_from_owner_;
        return {p[0], p[1], p[2], p[3], p[4]};
    }
    // The owner's head input: the peers read it from here, so the last norm writes straight into it.
    float* head_in() const noexcept { return own_[kTpHeadPeers]->head_in; }
    // One non-zero number per block; drain and clear all slot seq words before reusing 1 on 32-bit rollover.
    uint32_t next_seq() {
        if (++seq_ == 0u) {
            drain();
            constexpr uint32_t z = 0u;
            for (int r = 0; r < kRanks; ++r) {
                Region* p = own_[size_t(r)];
                if (!p) continue;
                auto& qr = queue(r);
                for (int i = 0; i < kMsgSlots; ++i) qr.fill(&p->msg[i].seq, z, 1);
                for (int i = 0; i < kReplySlots; ++i)
                    for (int k = 0; k < kTpHeadPeers; ++k) qr.fill(&p->reply[i][k].seq, z, 1);
                for (int i = 0; i < kDiceAltDepths; ++i)
                    for (int k = 0; k < kTpHeadPeers; ++k) qr.fill(&p->alt[i][k].seq, z, 1);
            }
            drain();
            seq_ = 1u;
        }
        return seq_;
    }

    // Waits for all six queues; rethrows the first failure after every queue has been tried.
    void drain() {
        std::exception_ptr err;
        for (auto* q : q_) {
            try { q->wait_and_throw(); } catch (...) { if (!err) err = std::current_exception(); }
        }
        if (err) std::rethrow_exception(err);
    }

private:
    void connect() {
#if defined(B70_DSV41_EP_HAS_L0)
        if (!shared_) {
            can_peer_ = loader_.symbol<decltype(&zeDeviceCanAccessPeer)>("zeDeviceCanAccessPeer");
            get_ipc_ = loader_.symbol<decltype(&zeMemGetIpcHandle)>("zeMemGetIpcHandle");
            open_ipc_ = loader_.symbol<decltype(&zeMemOpenIpcHandle)>("zeMemOpenIpcHandle");
            close_ipc_ = loader_.symbol<decltype(&zeMemCloseIpcHandle)>("zeMemCloseIpcHandle");
            alloc_ = loader_.symbol<decltype(&zeMemAllocDevice)>("zeMemAllocDevice");
            free_ = loader_.symbol<decltype(&zeMemFree)>("zeMemFree");
            bool api = can_peer_ && get_ipc_ && open_ipc_ && close_ipc_ && alloc_ && free_;
            for (auto* q : q_) api = api && q->get_backend() == sycl::backend::ext_oneapi_level_zero;
            if (!api) {
                why_ = "Level Zero IPC unavailable";
                return;
            }
            for (int r = 0; r < kRanks; ++r) {
                ctx_[size_t(r)] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue(r).get_context());
                dev_[size_t(r)] = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(queue(r).get_device());
            }
        }
#else
        if (!shared_) {
            why_ = "built without Level Zero headers";
            return;
        }
#endif
        for (int r = 0; r < kRanks; ++r) {
            void* p = nullptr;
#if defined(B70_DSV41_EP_HAS_L0)
            if (!shared_) {
                // A dedicated allocation: the handle must not expose a pooled neighbour.
                ze_device_mem_alloc_desc_t desc{};
                desc.stype = ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC;
                if (alloc_(ctx_[size_t(r)], &desc, kRegionBytes, 4096, dev_[size_t(r)], &p) != ZE_RESULT_SUCCESS) p = nullptr;
            } else
#endif
                p = sycl::aligned_alloc_device(4096, kRegionBytes, queue(r));
            if (!p) throw std::bad_alloc();
            own_[size_t(r)] = static_cast<Region*>(p);
            queue(r).memset(p, 0, kRegionBytes);
            queue(r).fill(&own_[size_t(r)]->tag, tag(r), 1);
            queue(r).wait_and_throw();
        }
#if defined(B70_DSV41_EP_HAS_L0)
        std::array<ze_ipc_mem_handle_t, kRanks> ipc_handles{};
        std::array<bool, kRanks> ipc_ready{};
        if (!shared_) imports_.reserve(2 * kTpHeadPeers);
        auto get_handle = [&](int src, int dst, ze_ipc_mem_handle_t& h) -> bool {
            if (ipc_ready[size_t(src)]) {
                h = ipc_handles[size_t(src)];
                return true;
            }
            if (get_ipc_(ctx_[size_t(src)], own_[size_t(src)], &h) != ZE_RESULT_SUCCESS) {
                why_ = "zeMemGetIpcHandle failed on edge " + std::to_string(src) + "->" + std::to_string(dst);
                return false;
            }
            ipc_handles[size_t(src)] = h;
            ipc_ready[size_t(src)] = true;
            exported_[size_t(src)] = true;
            return true;
        };
#else
        auto get_handle = [&](int, int, int&) -> bool { return true; };
#endif
        for (int r = 0; r < kTpHeadPeers && why_.empty(); ++r) {
            owner_from_[size_t(r)] = map(r, kTpHeadPeers, get_handle);
            if (why_.empty()) peer_from_owner_[size_t(r)] = map(kTpHeadPeers, r, get_handle);
        }
    }

    uint32_t tag(int r) const noexcept { return gen_tag_ + uint32_t(r) + 1u; }
    static uint32_t next_gen_tag() noexcept {
        static std::atomic<uint32_t> g{1u};
        const uint32_t v = g.fetch_add(1u, std::memory_order_relaxed);
        return 0x3C000000u ^ ((v & 0x000FFFFFu) << 4);
    }

    // Rank src's region as rank dst reads and writes it; sets why_ on failure.
    template <class GetHandle>
    Region* map(int dst, int src, GetHandle& get_handle) {
        Region* p = nullptr;
        const std::string edge = std::to_string(src) + "->" + std::to_string(dst);
        if (shared_) {
            p = own_[size_t(src)];
        } else {
#if defined(B70_DSV41_EP_HAS_L0)
            ze_bool_t can = 0;
            if (can_peer_(dev_[size_t(dst)], dev_[size_t(src)], &can) != ZE_RESULT_SUCCESS || !can) {
                why_ = "no peer access on edge " + edge;
                return nullptr;
            }
            ze_ipc_mem_handle_t h{};
            void* m = nullptr;
            if (!get_handle(src, dst, h)) return nullptr;
            if (open_ipc_(ctx_[size_t(dst)], dev_[size_t(dst)], h, 0, &m) != ZE_RESULT_SUCCESS || !m) {
                why_ = "zeMemOpenIpcHandle failed on edge " + edge;
                return nullptr;
            }
            imports_.push_back({dst, m});
            p = static_cast<Region*>(m);
#endif
        }
        uint32_t got = 0;
        queue(dst).memcpy(&got, &p->tag, sizeof(got)).wait_and_throw();   // the queue is idle: a plain pageable read
        if (got != tag(src)) why_ = "tag mismatch on edge " + edge;
        return p;
    }

    void release() noexcept {
        ok_ = false;
        for (auto* q : q_) {
            try { if (q) q->wait_and_throw(); } catch (...) {}
        }
        // Invalidate exported tags before freeing so stale FD-keyed mappings can never pass tag validation.
        for (int r = 0; r < kRanks; ++r) {
            if (!own_[size_t(r)] || !q_[size_t(r)]) continue;
            try {
                q_[size_t(r)]->fill(&own_[size_t(r)]->tag, uint32_t{0}, 1);
                q_[size_t(r)]->wait_and_throw();
            } catch (...) {}
        }
#if defined(B70_DSV41_EP_HAS_L0)
        for (const auto& [r, p] : imports_) (void)close_ipc_(ctx_[size_t(r)], p);
        imports_.clear();
#endif
        for (int r = 0; r < kRanks; ++r) {
            Region*& p = own_[size_t(r)];
            if (!p) continue;
#if defined(B70_DSV41_EP_HAS_L0)
            if (!shared_) {
                (void)free_(ctx_[size_t(r)], p);
#if defined(__linux__)
                // As in Dsv41Ep6Comm::release: park the descriptor number of a freed exported allocation.
                if (exported_[size_t(r)]) {
                    static std::atomic<int> parked{0};
                    if (parked.fetch_add(1, std::memory_order_relaxed) < 128) (void)::open("/dev/null", O_RDONLY | O_CLOEXEC);
                    else parked.fetch_sub(1, std::memory_order_relaxed);
                }
#endif
                exported_[size_t(r)] = false;
                p = nullptr;
                continue;
            }
#endif
            try { sycl::free(p, *q_[size_t(r)]); } catch (...) {}
            p = nullptr;
        }
        owner_from_ = {};
        peer_from_owner_ = {};
    }

    std::array<sycl::queue*, kRanks> q_;
    bool host_sync_ = false, shared_ = true, ok_ = false;
    std::string why_;
    uint32_t seq_ = 0;
    const uint32_t gen_tag_ = next_gen_tag();
    std::array<Region*, kRanks> own_{};
    std::array<Region*, kTpHeadPeers> owner_from_{}, peer_from_owner_{};
#if defined(B70_DSV41_EP_HAS_L0)
    ZeDynLoader loader_;
    decltype(&zeDeviceCanAccessPeer) can_peer_ = nullptr;
    decltype(&zeMemGetIpcHandle) get_ipc_ = nullptr;
    decltype(&zeMemOpenIpcHandle) open_ipc_ = nullptr;
    decltype(&zeMemCloseIpcHandle) close_ipc_ = nullptr;
    decltype(&zeMemAllocDevice) alloc_ = nullptr;
    decltype(&zeMemFree) free_ = nullptr;
    std::array<ze_context_handle_t, kRanks> ctx_{};
    std::array<ze_device_handle_t, kRanks> dev_{};
    std::vector<std::pair<int, void*>> imports_;
    std::array<bool, kRanks> exported_{};
#endif
};

struct PeerBufs {
    const uint16_t* w2 = nullptr;               // [kTpHeadPeerVocab, 256] BF16
    float *head_in = nullptr;                   // [5, 5120]
    float *base = nullptr, *col = nullptr;      // [5, kTpHeadPeerVocab]
    float *pv = nullptr, *ps = nullptr;         // [kTpHeadPeerChunks]
    int32_t* pi = nullptr;
    Msg* msg = nullptr;                         // [kBlockSize + 1]; [kMsgSlots] with Args::dice
};
struct Args {
    int32_t anchor = 0;
    int M = 0;
    std::array<PeerBufs, kTpHeadPeers> peer{};
    // Owner. w1 is the whole table, w2 starts at row kTpHeadOwnerBase; base / col hold [M, kTpHeadOwnerVocab] floats and
    // pv / pi / ps kTpHeadOwnerChunks entries. tok, conf, alt_tok and alt_prob are MarkovDeviceArgs'.
    const uint16_t *w1 = nullptr, *w2 = nullptr;
    float *base = nullptr, *col = nullptr;
    float *pv = nullptr, *ps = nullptr;
    int32_t* pi = nullptr;
    int32_t* tok = nullptr;
    const float *hc_out = nullptr, *conf_proj = nullptr;
    float* conf = nullptr;
    int32_t* alt_tok = nullptr;
    float* alt_prob = nullptr;
    // Wave-30D: alt_tok and alt_prob (both required) hold min(M, kDiceAltDepths) rows, child_tok[d] is the draft that
    // follows alt_tok[d] and child_conf[d] its ConfHead confidence (with conf_proj), d < min(M - 1, kDiceChildren).
    bool dice = false;
    int32_t* child_tok = nullptr;
    float* child_conf = nullptr;
    uint32_t poll_limit = dsv41_ep::gpu_route_detail::kGpuPollLimit;
    // Wave-30E, B70_DSV41_DSPARK_PROF only: adds the seconds of {head rows, chain with siblings and confidences, dice
    // children}. All six queues are drained in between, and the children run after the chain instead of inside it.
    double* prof_s = nullptr;
};

// Runs the head and the chain for link.head_in() rows [0, M). project(rank, queue, x, y, rows) queues that rank's head
// rows: x [M, 5120] -> y [M, rows]. Returns with the work queued (host-synchronized links: mostly done). The owner's
// queue finishes last; read tok only after Link::drain(). On an exception every queue has been drained.
template <class Project>
inline void launch(Link& link, const Args& a, Project&& project) {
    using namespace detail;
    const auto aligned = [](const void* p, uintptr_t n) { return p && uintptr_t(p) % n == 0; };
    bool ok = link.ok() && a.M >= 1 && a.M <= kBlockSize && a.anchor >= 0 && a.anchor < kVocab && a.poll_limit > 0 &&
              aligned(a.w1, 4) && aligned(a.w2, 16) && aligned(a.base, 64) && aligned(a.col, 4) && a.pv && a.pi &&
              a.tok && (!a.conf_proj == !a.conf) && (!a.conf_proj == !a.hc_out) && (!a.alt_prob || (a.alt_tok && a.ps)) &&
              (!a.dice || (a.alt_prob && a.child_tok && (!a.conf_proj == !a.child_conf)));
    for (const PeerBufs& p : a.peer)
        ok = ok && aligned(p.w2, 16) && aligned(p.head_in, 64) && aligned(p.base, 64) && aligned(p.col, 4) && p.pv && p.pi &&
             p.ps && aligned(p.msg, 64);
    if (!ok) throw std::invalid_argument("dspark tp head: invalid arguments");
    const int n_alt = a.alt_tok ? std::min(a.M, a.dice ? kDiceAltDepths : kTreeBranchDepths) : 0;
    const int n_child = a.dice ? std::min(a.M - 1, kDiceChildren) : 0;

    using b70::dsv41_mxfp4::detail::ranges_disjoint;
    struct BufSpan { const void* p; size_t n; };
    const auto check_disjoint = [&](const BufSpan* outs, size_t n_outs, const BufSpan* ins, size_t n_ins) {
        for (size_t i = 0; i < n_outs; ++i) {
            if (!outs[i].n) continue;
            for (size_t j = i + 1; j < n_outs; ++j) {
                if (!outs[j].n) continue;
                if (!ranges_disjoint(outs[i].p, outs[i].n, outs[j].p, outs[j].n))
                    throw std::invalid_argument("dspark tp head: output buffers alias");
            }
            for (size_t j = 0; j < n_ins; ++j) {
                if (!ins[j].n) continue;
                if (!ranges_disjoint(outs[i].p, outs[i].n, ins[j].p, ins[j].n))
                    throw std::invalid_argument("dspark tp head: output buffer aliases input");
            }
        }
    };
    {
        const size_t mv_b = size_t(a.M) * size_t(kTpHeadOwnerVocab) * sizeof(float);
        const size_t w1_b = size_t(kVocab) * kMarkovRank * sizeof(uint16_t);
        const size_t w2_b = size_t(kTpHeadOwnerVocab) * kMarkovRank * sizeof(uint16_t);
        const size_t hc_b = a.hc_out ? size_t(a.M) * kHidden * sizeof(float) : 0;
        const size_t cp_b = a.conf_proj ? size_t(kConfIn) * sizeof(float) : 0;
        const size_t pv_b = size_t(kTpHeadOwnerChunks) * sizeof(float);
        const size_t pi_b = size_t(kTpHeadOwnerChunks) * sizeof(int32_t);
        const size_t n_alt_s = size_t(n_alt), n_child_s = size_t(n_child);
        const BufSpan o_outs[] = {
            {a.base, mv_b},
            {a.col, mv_b},
            {a.pv, pv_b},
            {a.pi, pi_b},
            {a.ps, a.alt_prob ? pv_b : 0},
            {a.tok, size_t(a.M + 1) * sizeof(int32_t)},
            {a.conf, a.conf ? size_t(a.M) * sizeof(float) : 0},
            {a.alt_tok, a.alt_tok ? n_alt_s * sizeof(int32_t) : 0},
            {a.alt_prob, a.alt_prob ? n_alt_s * sizeof(float) : 0},
            {a.child_tok, n_child_s * sizeof(int32_t)},
            {a.child_conf, a.child_conf ? n_child_s * sizeof(float) : 0},
        };
        const BufSpan o_ins[] = {
            {link.head_in(), size_t(a.M) * kHidden * sizeof(float)},
            {a.w1, w1_b},
            {a.w2, w2_b},
            {a.hc_out, hc_b},
            {a.conf_proj, cp_b},
        };
        check_disjoint(o_outs, std::size(o_outs), o_ins, std::size(o_ins));
        for (const PeerBufs& p : a.peer) {
            const size_t pmv_b = size_t(a.M) * size_t(kTpHeadPeerVocab) * sizeof(float);
            const size_t pw2_b = size_t(kTpHeadPeerVocab) * kMarkovRank * sizeof(uint16_t);
            const size_t ppv_b = size_t(kTpHeadPeerChunks) * sizeof(float);
            const size_t ppi_b = size_t(kTpHeadPeerChunks) * sizeof(int32_t);
            const size_t pmsg_b = size_t(a.dice ? kMsgSlots : a.M + 1) * sizeof(Msg);
            const BufSpan p_outs[] = {
                {p.head_in, size_t(a.M) * kHidden * sizeof(float)},
                {p.base, pmv_b},
                {p.col, pmv_b},
                {p.pv, ppv_b},
                {p.pi, ppi_b},
                {p.ps, a.alt_prob ? ppv_b : 0},
                {p.msg, pmsg_b},
            };
            const BufSpan p_ins[] = {{p.w2, pw2_b}};
            check_disjoint(p_outs, std::size(p_outs), p_ins, std::size(p_ins));
        }
    }

    constexpr int O = kTpHeadPeers;
    auto& qo = link.queue(O);
    Region* const own = link.own(O);
    const PeerRegions peers = link.peers_from_owner();
    const uint32_t seq = link.next_seq(), limit = a.poll_limit;
    const bool prob = a.alt_prob != nullptr;
    const sycl::nd_range<1> one{size_t(kSubGroup), size_t(kSubGroup)};
    const auto grid = [](int chunks) {
        return sycl::nd_range<1>{size_t((chunks + kRowsPerWg - 1) / kRowsPerWg) * kWg, size_t(kWg)};
    };
    const auto sync_owner = [&] { if (link.host_sync()) qo.wait_and_throw(); };
    const auto sync_peers = [&] {
        if (link.host_sync())
            for (int r = 0; r < O; ++r) link.queue(r).wait_and_throw();
    };
    const auto markov = [&]<bool Owner, bool Leaf = false>(sycl::queue& q, const PeerBufs* p, int rank, int step, int slot) {
        constexpr int rows = Owner ? kTpHeadOwnerVocab : kTpHeadPeerVocab;
        constexpr int chunks = Owner ? kTpHeadOwnerChunks : kTpHeadPeerChunks;
        q.submit([&](sycl::handler& h) {
            constexpr size_t wg = MarkovColArgmaxPartial::wg;
            sycl::local_accessor<float, 1> w1p(kMarkovRank, h), values(kSubGroup, h);
            sycl::local_accessor<int32_t, 1> indices(kSubGroup, h);
            h.parallel_for(sycl::nd_range<1>{size_t(chunks) * wg, wg},
                           MarkovShard<Owner, !Leaf>{
                               {}, Owner ? a.base : p->base, Owner ? a.w1 : nullptr, Owner ? a.w2 : p->w2,
                               Owner ? (Leaf ? a.alt_tok : a.tok) : nullptr, Owner ? nullptr : p->msg,
                               Leaf ? nullptr : Owner ? a.col : p->col, Owner ? a.pv : p->pv, Owner ? a.pi : p->pi, rows,
                               rank * kTpHeadPeerVocab, step, slot, w1p, values, indices});
        });
    };
    const auto wait_msg = [&](int r, int slot) {
        link.queue(r).parallel_for(one, WaitMsg{{}, link.own(r), a.peer[size_t(r)].msg, slot, seq, limit});
    };
    const auto peer_alt = [&](int r, int step) {
        const PeerBufs& p = a.peer[size_t(r)];
        auto& q = link.queue(r);
        q.parallel_for(grid(kTpHeadPeerChunks),
                       AltShard<false>{{}, p.col, nullptr, nullptr, p.msg, p.pv, p.pi, prob ? p.ps : nullptr,
                                       kTpHeadPeerVocab, r * kTpHeadPeerVocab, step, kTpHeadPeerChunks});
        q.parallel_for(one, SendReply<true>{{}, link.own(r), link.owner_from(r), p.pv, p.pi, prob ? p.ps : nullptr, r,
                                            step, seq});
    };
    const auto owner_alt = [&](int step) {
        qo.parallel_for(grid(kTpHeadOwnerChunks),
                        AltShard<true>{{}, a.col, a.tok, own, nullptr, a.pv, a.pi, prob ? a.ps : nullptr,
                                       kTpHeadOwnerVocab, kTpHeadOwnerBase, step, kTpHeadOwnerChunks});
        const AltReduce red{{}, own, a.pv, a.pi, a.ps, a.tok, a.alt_tok, a.alt_prob, step, seq, limit};
        if (step < n_child) qo.parallel_for(one, AltReduceSend{{}, red, peers, a.w1});
        else qo.parallel_for(one, red);
    };
    // Child d: row d + 1 again, after alt_tok[d] instead of the spine.
    const auto peer_child = [&](int r, int d) {
        const PeerBufs& p = a.peer[size_t(r)];
        wait_msg(r, kChildMsg + d);
        markov.template operator()<false, true>(link.queue(r), &p, r, d + 1, kChildMsg + d);
        link.queue(r).parallel_for(one, SendReply<false>{{}, link.own(r), link.owner_from(r), p.pv, p.pi, nullptr, r,
                                                        kChildReply + d, seq});
    };
    const auto owner_child = [&](int d) {
        markov.template operator()<true, true>(qo, nullptr, O, d + 1, d);
        qo.parallel_for(one, ChildReduce{{}, own, a.pv, a.pi, a.tok, a.child_tok, d, seq, limit});
    };

    std::chrono::steady_clock::time_point lap_t{};
    if (a.prof_s) lap_t = std::chrono::steady_clock::now();
    const auto lap = [&](int part) {
        if (!a.prof_s) return;
        link.drain();
        const auto now = std::chrono::steady_clock::now();
        a.prof_s[part] += std::chrono::duration<double>(now - lap_t).count();
        lap_t = now;
    };
    const int n_inline = a.prof_s ? 0 : n_child;   // children interleaved with the chain

    try {
        qo.parallel_for(one, Start{{}, peers, a.w1, a.tok, a.anchor, seq});
        sync_owner();
        const size_t n4 = size_t(a.M) * kHidden / 4;
        for (int r = 0; r < O; ++r) {
            const PeerBufs& p = a.peer[size_t(r)];
            wait_msg(r, 0);
            link.queue(r).parallel_for(sycl::nd_range<1>{(n4 + 127) / 128 * 128, 128},
                                       PullHeadIn{{}, link.owner_from(r)->head_in, &link.own(r)->timeout, p.head_in, n4});
            project(r, link.queue(r), static_cast<const float*>(p.head_in), p.base, kTpHeadPeerVocab);
        }
        project(O, qo, static_cast<const float*>(own->head_in), a.base, kTpHeadOwnerVocab);
        lap(0);
        for (int i = 0; i < a.M; ++i) {
            // Row i - 1's sibling pass comes after row i's argmax, so it never holds up the chain.
            const bool alt = i > 0 && i - 1 < n_alt;
            // A child waits one more round, for its sibling.
            const bool child = i > 1 && i - 2 < n_inline;
            for (int r = 0; r < O; ++r) {
                const PeerBufs& p = a.peer[size_t(r)];
                if (i > 0) wait_msg(r, i);
                markov.template operator()<false>(link.queue(r), &p, r, i, i);
                link.queue(r).parallel_for(one, SendReply<false>{{}, link.own(r), link.owner_from(r), p.pv, p.pi, nullptr,
                                                                r, i, seq});
                if (alt) peer_alt(r, i - 1);
                if (child) peer_child(r, i - 2);
            }
            sync_peers();
            markov.template operator()<true>(qo, nullptr, O, i, i);
            qo.parallel_for(one, Reduce{{}, own, peers, a.w1, a.pv, a.pi, a.tok, i, i + 1 < a.M || i < n_alt, seq, limit});
            if (alt) owner_alt(i - 1);
            if (child) owner_child(i - 2);
            sync_owner();
        }
        if (n_alt == a.M) {   // the last row has a sibling too; n_child > a.M - 2 only then
            const bool child = a.M > 1 && a.M - 2 < n_inline;
            for (int r = 0; r < O; ++r) {
                wait_msg(r, a.M);
                peer_alt(r, a.M - 1);
                if (child) peer_child(r, a.M - 2);
            }
            sync_peers();
            owner_alt(a.M - 1);
            if (child) owner_child(a.M - 2);
        }
        if (a.conf_proj)
            qo.parallel_for(sycl::nd_range<1>{size_t(a.M + n_child) * kSubGroup, size_t(kSubGroup)},
                            ConfHeadBlock{{}, a.hc_out, a.w1, a.conf_proj, a.tok, a.conf, a.alt_tok, a.child_conf, kHidden,
                                          a.M});
        lap(1);
        for (int d = n_inline; d < n_child; ++d) {
            for (int r = 0; r < O; ++r) peer_child(r, d);
            sync_peers();
            owner_child(d);
        }
        lap(2);
    } catch (...) {
        try { link.drain(); } catch (...) {}
        throw;
    }
}

}  // namespace tp_head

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
