#pragma once

#if __has_include("platform.hpp")
#include "platform.hpp"
#else
#include "../../include/runtime/platform.hpp"
#endif

#if defined(__linux__) && defined(O_DIRECT) && __has_include(<linux/io_uring.h>)
#include <linux/io_uring.h>
#include <poll.h>
#include <sys/syscall.h>
#if defined(SYS_io_uring_setup) && defined(SYS_io_uring_enter) && defined(IORING_FEAT_FAST_POLL)
#define B70_DSV41_HAS_URING 1
#endif
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <filesystem>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace b70::dsv41_engram {

inline constexpr size_t kModules = 2, kCols = 24, kWidth = 256, kRowBytes = 176;
// Embedded tables and --ple sidecars use the GGUF type. Q4_K and IQ4_NL both occupy 144 bytes.
inline constexpr uint32_t kTypeQ8_0 = 8;
inline constexpr uint32_t kTypeQ2K = 10, kTypeQ3K = 11, kTypeQ4K = 12, kTypeQ5K = 13;
inline constexpr uint32_t kTypeIq4Nl = 20, kTypeBf16 = 30, kTypeMxfp8 = 43;
inline constexpr size_t kRowBytesQ8_0 = 272;
inline constexpr size_t kRowBytesQ2K = 84, kRowBytesQ3K = 110, kRowBytesQ4K = 144, kRowBytesQ5K = kRowBytes;
inline constexpr size_t kRowBytesIq4Nl = 144, kRowBytesBf16 = 512, kRowBytesMxfp8 = 264;
inline constexpr uint64_t kMaxSplits = 64, kSplitTensors = 1043;
inline constexpr unsigned kAnySplit = ~0u;

// Bytes of one 256-element row, or 0 for an unsupported Engram tensor type.
constexpr size_t engram_row_bytes(uint32_t type) noexcept {
    switch (type) {
        case kTypeQ8_0:  return kRowBytesQ8_0;
        case kTypeQ2K:   return kRowBytesQ2K;
        case kTypeQ3K:   return kRowBytesQ3K;
        case kTypeQ4K:   return kRowBytesQ4K;
        case kTypeQ5K:   return kRowBytesQ5K;
        case kTypeIq4Nl: return kRowBytesIq4Nl;
        case kTypeBf16:  return kRowBytesBf16;
        case kTypeMxfp8: return kRowBytesMxfp8;
        default:         return 0;
    }
}
inline constexpr uint64_t kRows = 768022850;
inline constexpr uint32_t kRaw = 129280, kCompressed = 99092, kVocab = 16000000;

struct EngramMetadata {
    std::vector<int32_t> token_map;
    std::array<uint64_t, 8> mult{};
    std::array<uint64_t, kModules * kCols> primes{}, offsets{};
    std::array<uint32_t, kModules> layers{};
    uint32_t pad_token_id = 0;

    void validate() const {
        if (layers != std::array<uint32_t, 2>{1, 14} || token_map.size() != kRaw ||
            pad_token_id != 2 || token_map[pad_token_id] != 2)
            throw std::runtime_error("invalid DeepSeek41 layers, vocabulary or pad");
        std::vector<bool> seen(kCompressed);
        for (int32_t cid : token_map) {
            if (uint32_t(cid) >= kCompressed) throw std::runtime_error("bad compressed token id");
            seen[cid] = true;
        }
        if (std::find(seen.begin(), seen.end(), false) != seen.end())
            throw std::runtime_error("incomplete compressed vocabulary");
        constexpr uint64_t bound = (uint64_t(INT64_MAX) / kCompressed) / 2;
        for (auto m : mult)
            if (!(m & 1) || m > 2 * bound - 1) throw std::runtime_error("bad Engram multiplier");

        // Generate the expected moduli independently, in global column order.
        auto prime = [](uint64_t n) {
            for (uint64_t d = 3; d * d <= n; d += 2)
                if (n % d == 0) return false;
            return true;
        };
        uint64_t next = kVocab + 1, sum = 0;
        for (size_t i = 0; i < primes.size(); ++i) {
            while (!prime(next)) next += 2;
            if (primes[i] != next || offsets[i] != sum) throw std::runtime_error("bad Engram bucket");
            sum += next;
            next += 2;
        }
        static_assert(kRows <= INT32_MAX);
        if (sum != kRows || offsets[kCols] != 384006168) throw std::runtime_error("bad Engram row count");
    }
};

namespace detail {
// Views live only while parsing the mapped header. Skip tokenizer payloads in place.
class Header {
    static_assert(std::endian::native == std::endian::little);
    enum : uint32_t { U8, I8, U16, I16, U32, I32, F32, BOOL, STR, ARR, U64, I64, F64 };
    struct Value {
        uint32_t type;
        bool array;
        uint64_t count;
        const uint8_t* data;
    };
    const MappedFile& file_;
    uint64_t pos_ = 0;
    uint64_t n_tensors_ = 0, split_no_ = 0, split_count_ = 0;
    std::unordered_map<std::string_view, Value> kv_;

    const uint8_t* take(uint64_t n) {
        if (n > file_.size - pos_) throw std::runtime_error("truncated GGUF header");
        const auto* p = file_.data + pos_;
        pos_ += n;
        return p;
    }
    const Value& value(std::string_view key) const {
        auto it = kv_.find(key);
        if (it == kv_.end()) throw std::runtime_error("missing GGUF key " + std::string(key));
        return it->second;
    }
    static size_t width(uint32_t type) {
        constexpr size_t widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
        if (type > F64 || !widths[type]) throw std::runtime_error("invalid GGUF type");
        return widths[type];
    }
    uint64_t number(std::string_view key) const {
        const Value& v = value(key);
        if (v.array || (v.type > I32 && v.type != U64 && v.type != I64))
            throw std::runtime_error("expected integer " + std::string(key));
        if (v.type == I8 || v.type == I16 || v.type == I32 || v.type == I64) {
            int64_t s = 0;
            if (v.type == I8) {
                int8_t x = 0;
                std::memcpy(&x, v.data, 1);
                s = x;
            } else if (v.type == I16) {
                int16_t x = 0;
                std::memcpy(&x, v.data, 2);
                s = x;
            } else if (v.type == I32) {
                int32_t x = 0;
                std::memcpy(&x, v.data, 4);
                s = x;
            } else {
                std::memcpy(&s, v.data, 8);
            }
            if (s < 0) throw std::runtime_error("negative integer GGUF metadata " + std::string(key));
            return uint64_t(s);
        }
        uint64_t u = 0;
        std::memcpy(&u, v.data, width(v.type));
        return u;
    }

public:
    template<class T> T get() {
        T v;
        std::memcpy(&v, take(sizeof(T)), sizeof(T));
        return v;
    }
    std::string_view str() {
        const uint64_t n = get<uint64_t>();
        if (n > (1u << 26)) throw std::runtime_error("oversized GGUF string");
        return {reinterpret_cast<const char*>(take(n)), size_t(n)};
    }
    void expect(std::string_view key, uint64_t expected) const {
        if (number(key) != expected) throw std::runtime_error("unexpected " + std::string(key));
    }
    template<class Container> void integers(std::string_view key, Container& out) const {
        const Value& v = value(key);
        constexpr size_t size = sizeof(typename Container::value_type);
        if (!v.array || v.count != out.size() ||
            !(size == 4 ? (v.type == I32 || v.type == U32) : (v.type == I64 || v.type == U64)))
            throw std::runtime_error("bad integer array " + std::string(key));
        std::memcpy(out.data(), v.data, out.size() * size);
    }
    // Wave-17H (additive): an F32 array, or false when the key is absent. gguf.hpp skips float arrays.
    bool floats_if_present(std::string_view key, std::vector<float>& out) const {
        const auto it = kv_.find(key);
        if (it == kv_.end()) return false;
        const Value& v = it->second;
        if (!v.array || v.type != F32 || !v.data || v.count > (1u << 20))
            throw std::runtime_error("bad float array " + std::string(key));
        out.resize(size_t(v.count));
        if (v.count) std::memcpy(out.data(), v.data, out.size() * sizeof(float));
        return true;
    }
    // split == 0: the metadata shard (split.no 0). split == kAnySplit: any shard of the set; otherwise
    // split.no must equal `split`. split.count is read from the file (1017: 6, 1214: 7), never assumed.
    Header(const MappedFile& file, unsigned split) : file_(file) {
        if (get<uint32_t>() != 0x46554747 || get<uint32_t>() != 3)
            throw std::runtime_error("expected DeepSeek41 split GGUF v3");
        n_tensors_ = get<uint64_t>();
        if (n_tensors_ > kSplitTensors) throw std::runtime_error("oversized GGUF tensor table");
        const uint64_t count = get<uint64_t>();
        if (count > 100000) throw std::runtime_error("oversized GGUF dictionary");
        for (uint64_t i = 0; i < count; ++i) {
            const auto key = str();
            uint32_t type = get<uint32_t>();
            const bool array = type == ARR;
            if (array) type = get<uint32_t>();
            uint64_t n = array ? get<uint64_t>() : 1;
            if (n > (1u << 28)) throw std::runtime_error("oversized GGUF array");
            const uint8_t* data = nullptr;
            if (type == STR) {
                for (uint64_t j = 0; j < n; ++j) {
                    const auto s = str();
                    if (!array && key == "general.architecture" && s != "deepseek41")
                        throw std::runtime_error("wrong GGUF architecture");
                }
            } else {
                data = take(n * width(type));
            }
            if (!kv_.emplace(key, Value{type, array, n, data}).second)
                throw std::runtime_error("duplicate GGUF key");
        }
        split_count_ = number("split.count");
        split_no_ = number("split.no");
        if (split_count_ < 1 || split_count_ > kMaxSplits) throw std::runtime_error("unexpected split.count");
        if (split_no_ >= split_count_ || (split != kAnySplit && split_no_ != split))
            throw std::runtime_error("unexpected split.no");
        expect("split.tensors.count", kSplitTensors);
        if (split == 0) {
            const auto& arch = value("general.architecture");
            if (arch.array || arch.type != STR) throw std::runtime_error("bad architecture type");
            if (kv_.contains("tokenizer.ggml.tokens")) {
                const auto& tokens = value("tokenizer.ggml.tokens");
                if (!tokens.array || tokens.type != STR || tokens.count != kRaw)
                    throw std::runtime_error("tokenizer and token map disagree");
            }
        }
    }
    bool has(std::string_view key) const { return kv_.contains(key); }
    uint64_t split_no() const noexcept { return split_no_; }
    uint64_t split_count() const noexcept { return split_count_; }
    uint64_t n_tensors() const noexcept { return n_tensors_; }

    struct TableInfo {
        uint64_t offset;       // absolute file offset of row 0
        uint32_t tensor_type;
        size_t row_bytes;
    };
    // Walk this shard's tensor table (call once, right after construction). Returns false when the shard does
    // not hold per_layer_token_embd.weight; throws on a malformed table or a bad Engram descriptor.
    bool find_table(TableInfo& out) {
        static auto ggml_type_layout = [](uint32_t t, uint64_t& bs, uint64_t& tb) -> bool {
            switch (t) {
                case 0:  bs = 1;   tb = 4;   return true; // F32
                case 1:  bs = 1;   tb = 2;   return true; // F16
                case 2:  bs = 32;  tb = 18;  return true; // Q4_0
                case 3:  bs = 32;  tb = 20;  return true; // Q4_1
                case 6:  bs = 32;  tb = 22;  return true; // Q5_0
                case 7:  bs = 32;  tb = 24;  return true; // Q5_1
                case 8:  bs = 32;  tb = 34;  return true; // Q8_0
                case 9:  bs = 32;  tb = 36;  return true; // Q8_1
                case 10: bs = 256; tb = 84;  return true; // Q2_K
                case 11: bs = 256; tb = 110; return true; // Q3_K
                case 12: bs = 256; tb = 144; return true; // Q4_K
                case 13: bs = 256; tb = 176; return true; // Q5_K
                case 14: bs = 256; tb = 210; return true; // Q6_K
                case 15: bs = 256; tb = 292; return true; // Q8_K
                case 16: bs = 256; tb = 66;  return true; // IQ2_XXS
                case 17: bs = 256; tb = 74;  return true; // IQ2_XS
                case 18: bs = 256; tb = 98;  return true; // IQ3_XXS
                case 19: bs = 256; tb = 50;  return true; // IQ1_S
                case 20: bs = 32;  tb = 18;  return true; // IQ4_NL
                case 21: bs = 256; tb = 110; return true; // IQ3_S
                case 22: bs = 256; tb = 82;  return true; // IQ2_S
                case 23: bs = 256; tb = 136; return true; // IQ4_XS
                case 24: bs = 1;   tb = 1;   return true; // I8
                case 25: bs = 1;   tb = 2;   return true; // I16
                case 26: bs = 1;   tb = 4;   return true; // I32
                case 27: bs = 1;   tb = 8;   return true; // I64
                case 28: bs = 1;   tb = 8;   return true; // F64
                case 29: bs = 256; tb = 56;  return true; // IQ1_M
                case 30: bs = 1;   tb = 2;   return true; // BF16
                case 39: bs = 32;  tb = 17;  return true; // MXFP4
                case 43: bs = 32;  tb = 33;  return true; // MXFP8
                default: return false;
            }
        };
        struct OtherSpan {
            uint64_t off;
            uint64_t bytes;
        };
        std::vector<OtherSpan> others;
        others.reserve(n_tensors_);
        bool found = false;
        uint64_t rel = 0;
        for (uint64_t i = 0; i < n_tensors_; ++i) {
            const auto name = str();
            const uint32_t n_dims = get<uint32_t>();
            if (n_dims < 1 || n_dims > 4) throw std::runtime_error("bad GGUF tensor rank");
            uint64_t ne[4] = {1, 1, 1, 1};
            for (uint32_t d = 0; d < n_dims; ++d) ne[d] = get<uint64_t>();
            const uint32_t type = get<uint32_t>();
            const uint64_t offset = get<uint64_t>();
            if (name != "per_layer_token_embd.weight") {
                uint64_t bs = 0, tb = 0, span_bytes = 0;
                if (ggml_type_layout(type, bs, tb) && ne[0] % bs == 0) {
                    const uint64_t blocks = ne[0] / bs;
                    if (blocks <= UINT64_MAX / tb) {
                        uint64_t rb = blocks * tb;
                        bool ov = false;
                        for (uint32_t d = 1; d < 4; ++d) {
                            if (ne[d] > 0 && rb > UINT64_MAX / ne[d]) { ov = true; break; }
                            rb *= ne[d];
                        }
                        if (!ov) span_bytes = rb;
                    }
                }
                others.push_back({offset, span_bytes});
                continue;
            }
            if (found) throw std::runtime_error("duplicate Engram tensor");
            if (n_dims != 2 || ne[0] != kWidth || ne[1] != kRows || !engram_row_bytes(type))
                throw std::runtime_error("wrong Engram tensor descriptor (expected [256,768022850] Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/IQ4_NL/BF16/MXFP8)");
            found = true;
            rel = offset;
            out.tensor_type = type;
            out.row_bytes = engram_row_bytes(type);
        }
        if (!found) return false;
        const auto align = kv_.contains("general.alignment") ? number("general.alignment") : 32;
        if (!align || (align & (align - 1)) || rel % align)
            throw std::runtime_error("invalid GGUF alignment");
        take((0 - pos_) & (align - 1));
        const uint64_t table_bytes = kRows * out.row_bytes;
        if (rel > file_.size - pos_ || table_bytes > file_.size - pos_ - rel)
            throw std::runtime_error("Engram table outside its shard");
        for (const auto& sp : others) {
            if (sp.bytes > 0) {
                const uint64_t sp_end = sp.off <= UINT64_MAX - sp.bytes ? sp.off + sp.bytes : UINT64_MAX;
                if (sp.off < rel + table_bytes && rel < sp_end)
                    throw std::runtime_error("Engram table overlaps another tensor");
            } else if (sp.off >= rel && sp.off < rel + table_bytes) {
                throw std::runtime_error("Engram table overlaps another tensor");
            }
        }
        out.offset = pos_ + rel;
        return true;
    }
    TableInfo table_offset() {
        TableInfo t{};
        if (!find_table(t)) throw std::runtime_error("shard holds no per_layer_token_embd.weight");
        return t;
    }
};
} // namespace detail

inline EngramMetadata load_metadata(const std::filesystem::path& shard1) {
    MappedFile file(shard1.string());
    detail::Header h(file, 0);
    h.expect("deepseek41.block_count", 40);
    h.expect("deepseek41.embedding_length_per_layer_input", kWidth);
    // AtomicChat 1214 omits both sizes; validate() still derives and checks every bucket from the primes.
    if (h.has("deepseek41.engram.vocab_size")) h.expect("deepseek41.engram.vocab_size", kVocab);
    if (h.has("deepseek41.engram.compressed_vocab_size"))
        h.expect("deepseek41.engram.compressed_vocab_size", kCompressed);
    h.expect("deepseek41.engram.pad_token_id", 2);
    h.expect("deepseek41.ple.ngram_size", 4);
    h.expect("deepseek41.ple.heads_per_ngram", 8);
    EngramMetadata p;
    p.pad_token_id = 2;
    p.token_map.resize(kRaw);
    h.integers("deepseek41.engram.token_map", p.token_map);
    h.integers("deepseek41.ple.layers", p.layers);
    h.integers("deepseek41.ple.layer_multipliers", p.mult);
    h.integers("deepseek41.ple.head_vocab_sizes", p.primes);
    h.integers("deepseek41.ple.head_offsets", p.offsets);
    p.validate();
    return p;
}

// Wave-17H (additive): per-layer SwiGLU clamp limits (deepseek41.swiglu_clamp_{exp,shexp}, F32 [block_count]).
// llama.cpp deepseek4.cpp: a missing shexp array copies exp. A missing exp array falls back to `fallback` for every
// layer and is reported through exp_from_file = false. Limits <= 1e-6 mean "no clamp" in llama.cpp; the caller
// decides whether it supports that.
struct SwigluClampLimits {
    std::vector<float> exp, shexp;
    bool exp_from_file = false, shexp_from_file = false;
};

inline SwigluClampLimits load_swiglu_clamp_limits(const std::filesystem::path& shard1, size_t n_layers,
                                                  float fallback = 10.0f) {
    MappedFile file(shard1.string());
    detail::Header h(file, 0);
    SwigluClampLimits c;
    c.exp_from_file = h.floats_if_present("deepseek41.swiglu_clamp_exp", c.exp);
    c.shexp_from_file = h.floats_if_present("deepseek41.swiglu_clamp_shexp", c.shexp);
    if (!c.exp_from_file) c.exp.assign(n_layers, fallback);
    if (!c.shexp_from_file) c.shexp = c.exp;
    if (c.exp.size() < n_layers || c.shexp.size() < n_layers)
        throw std::runtime_error("DeepSeek41 SwiGLU clamp arrays are shorter than block_count");
    c.exp.resize(n_layers);
    c.shexp.resize(n_layers);
    return c;
}

struct EngramTable {
    std::shared_ptr<const MappedFile> file;
    uint64_t table_base_off;
    uint32_t tensor_type = kTypeQ5K;
    size_t row_bytes = kRowBytesQ5K;

    // expected_split: split.no the shard must carry, or kAnySplit.
    static EngramTable open(const std::filesystem::path& shard, unsigned expected_split = kAnySplit) {
        auto f = std::make_shared<const MappedFile>(shard.string(), true);
        detail::Header h(*f, expected_split);
        const auto t = h.table_offset();
        return {f, t.offset, t.tensor_type, t.row_bytes};
    }
};

namespace detail {
// "<stem>-00001-of-NNNNN.gguf" -> NNNNN (1..64) and the position of the first index; 0 when not split-named.
inline uint64_t split_name_count(const std::string& name, size_t& at) {
    at = name.rfind("-00001-of-");
    if (at == std::string::npos || name.size() < at + 15) return 0;
    uint64_t n = 0;
    for (size_t i = at + 10; i < at + 15; ++i) {
        if (name[i] < '0' || name[i] > '9') return 0;
        n = n * 10 + uint64_t(name[i] - '0');
    }
    if (name.compare(at + 15, std::string::npos, ".gguf") != 0) return 0;
    return n >= 1 && n <= kMaxSplits ? n : 0;
}
inline bool parse_split_suffix(const std::string& name, uint64_t& idx, uint64_t& count) {
    // Expect "...-NNNNN-of-MMMMM.gguf" at the tail of the filename (1+5+4+5+5 = 20 chars).
    constexpr size_t kSuffix = 20;
    const size_t n = name.size();
    if (n <= kSuffix || name.compare(n - 5, 5, ".gguf") != 0 ||
        name.compare(n - 14, 4, "-of-") != 0 || name[n - kSuffix] != '-')
        return false;
    auto parse5 = [&](size_t off, uint64_t& v) {
        v = 0;
        for (size_t i = 0; i < 5; ++i) {
            const char ch = name[off + i];
            if (ch < '0' || ch > '9') return false;
            v = v * 10 + uint64_t(ch - '0');
        }
        return v >= 1 && v <= kMaxSplits;
    };
    return parse5(n - 19, idx) && parse5(n - 10, count) && idx <= count;
}
} // namespace detail

struct EngramModel {
    EngramMetadata metadata;
    EngramTable table;

    // Without an explicit table shard, find the one shard of "<stem>-00001-of-NNNNN.gguf" that holds
    // per_layer_token_embd.weight: 1017 keeps it in the last shard (6 of 6), 1214 in shard 3 of 7. The last shard
    // is probed first, then 2..N-1, then shard 1; a candidate's split.no must match its file index.
    static EngramModel open(const std::filesystem::path& shard1, std::filesystem::path shard_override = {}) {
        auto metadata = load_metadata(shard1);
        uint64_t shard1_splits = 0;
        {
            MappedFile f(shard1.string(), true);
            shard1_splits = detail::Header(f, 0).split_count();
        }
        if (!shard_override.empty()) {
            uint64_t file_idx = 0, file_total = 0;
            unsigned expected_split = kAnySplit;
            const bool has_split_suffix = detail::parse_split_suffix(shard_override.filename().string(), file_idx, file_total);
            if (has_split_suffix) {
                if (file_total != shard1_splits)
                    throw std::runtime_error("shard override split.count disagrees with shard 1");
                expected_split = unsigned(file_idx - 1);
            }
            auto f = std::make_shared<const MappedFile>(shard_override.string(), true);
            detail::Header h(*f, expected_split);
            // Unsloth's standalone .gguf_file stores just the table as its own one-part split.
            const bool standalone_ple =
                !has_split_suffix && h.split_count() == 1 && h.split_no() == 0 && h.n_tensors() == 1;
            if (h.split_count() != shard1_splits && !standalone_ple)
                throw std::runtime_error("shard override split.count differs from shard 1");
            const auto t = h.table_offset();
            return {std::move(metadata), EngramTable{f, t.offset, t.tensor_type, t.row_bytes}};
        }
        const auto name = shard1.filename().string();
        size_t at = 0;
        const uint64_t n = detail::split_name_count(name, at);
        if (!n) throw std::invalid_argument("supply the Engram table shard path explicitly");
        if (shard1_splits != n)
            throw std::runtime_error("split.count disagrees with the shard file name");
        std::vector<uint64_t> order{n};
        for (uint64_t k = 2; k < n; ++k) order.push_back(k);
        if (n > 1) order.push_back(1);
        for (uint64_t k : order) {
            auto candidate = name;
            const auto idx = std::to_string(k);
            candidate.replace(at + 1, 5, std::string(5 - idx.size(), '0') + idx);
            const auto path = shard1.parent_path() / candidate;
            std::error_code ec;
            if (!std::filesystem::is_regular_file(path, ec)) continue;
            auto f = std::make_shared<const MappedFile>(path.string(), true);
            detail::Header h(*f, unsigned(k - 1));
            if (h.split_count() != n) throw std::runtime_error("split.count differs across shards: " + candidate);
            detail::Header::TableInfo t{};
            if (h.find_table(t)) return {std::move(metadata), EngramTable{f, t.offset, t.tensor_type, t.row_bytes}};
        }
        throw std::runtime_error("no shard of " + name + " holds per_layer_token_embd.weight");
    }
};

class EngramHistoryState {
    EngramMetadata p_;
    std::vector<int32_t> history_;

    int32_t mapped_token(int32_t token, bool is_text) const noexcept {
        const auto id = uint32_t(token);
        return is_text && id < kRaw ? p_.token_map[id] : -1;
    }
public:
    explicit EngramHistoryState(EngramMetadata p) : p_(std::move(p)) { p_.validate(); }

    size_t commit_pos() const noexcept { return history_.size(); }
    void rewind_to(size_t pos) {
        if (pos > commit_pos()) throw std::out_of_range("Engram rewind past prefix");
        history_.resize(pos);
        tree_pending_ = false;
    }
    void reset() noexcept {
        history_.clear();
        tree_pending_ = false;
    }
    bool valid(size_t pos) const { return history_.at(pos) >= 0; }

    // Restore a matched text prefix without hashing Engram rows that will not
    // be gathered. Keep the full mapped history for the existing rewind API.
    void restore_text_prefix(const int32_t* token_ids, size_t n) {
        if (n && !token_ids) throw std::invalid_argument("null Engram tokens");
        tree_pending_ = false;
        history_.resize(n);
        for (size_t i = 0; i < n; ++i) history_[i] = mapped_token(token_ids[i], true);
    }

    // Replace out_rows with [n,2,24]. DEAD positions retain their all-pad hash
    // for oracle parity. Exclude them via valid(start+i) before gathering rows.
    void push_batch(const int32_t* token_ids, const uint8_t* is_text_or_null, size_t n,
                    std::vector<int32_t>& out_rows) {
        if (n && !token_ids) throw std::invalid_argument("null Engram tokens");
        if (n > out_rows.max_size() / (kModules * kCols) || n > history_.max_size() - history_.size())
            throw std::length_error("Engram batch too large");
        out_rows.resize(n * kModules * kCols);
        const size_t start = history_.size();
        history_.resize(start + n);
        for (size_t i = 0; i < n; ++i) {
            const size_t pos = start + i;
            history_[pos] = mapped_token(token_ids[i], !is_text_or_null || is_text_or_null[i]);
            uint64_t t[4];
            std::fill_n(t, 4, p_.token_map[p_.pad_token_id]);
            for (size_t s = 0; s < 4 && s <= pos && history_[pos - s] >= 0; ++s)
                t[s] = history_[pos - s];
            hash_rows(t, out_rows.data() + i * kModules * kCols);
        }
    }

    // Wave-20X: the exact [n,2,24] rows a following push_batch(token_ids, is_text_or_null, n) would return, without
    // touching the history. Offset i looks back s positions into this batch (s <= i) or into the committed history.
    void peek_batch(const int32_t* token_ids, const uint8_t* is_text_or_null, size_t n,
                    std::vector<int32_t>& out_rows) const {
        if (n && !token_ids) throw std::invalid_argument("null Engram tokens");
        if (n > out_rows.max_size() / (kModules * kCols) || n > history_.max_size() - history_.size())
            throw std::length_error("Engram batch too large");
        out_rows.resize(n * kModules * kCols);
        const size_t start = history_.size();
        for (size_t i = 0; i < n; ++i) {
            const size_t pos = start + i;
            uint64_t t[4];
            std::fill_n(t, 4, p_.token_map[p_.pad_token_id]);
            for (size_t s = 0; s < 4 && s <= pos; ++s) {
                const int32_t v = s <= i ? mapped_token(token_ids[i - s], !is_text_or_null || is_text_or_null[i - s])
                                         : history_[pos - s];
                if (v < 0) break;
                t[s] = uint64_t(v);
            }
            hash_rows(t, out_rows.data() + i * kModules * kCols);
        }
    }

    // Wave-22D DDTree: rows [M,2,24] for a draft tree (all text). parent_idx[0] = -1, 0 <= parent_idx[m] < m. Row m
    // is the exact row push_batch would return as the last row of the root -> m path pushed after the committed
    // history. The history is not touched: the tree stays pending until commit_tree_path keeps one root-anchored
    // path (then the state is bit-identical to push_batch of only that path) or discard_tree / rewind_to drops it.
    void push_tree(const int32_t* tokens, const int8_t* parent_idx, size_t M, std::vector<int32_t>& out_rows) {
        if (M && (!tokens || !parent_idx)) throw std::invalid_argument("null Engram tree");
        if (M > kMaxTree) throw std::length_error("Engram tree too large");
        for (size_t m = 0; m < M; ++m) {
            const int p = parent_idx[m];
            if (m ? (p < 0 || size_t(p) >= m) : p != -1) throw std::invalid_argument("Engram tree parent_idx");
        }
        if (M > history_.max_size() - history_.size()) throw std::length_error("Engram tree past history");
        out_rows.resize(M * kModules * kCols);
        tree_base_ = history_.size();
        tree_M_ = M;
        for (size_t m = 0; m < M; ++m) {
            tree_tok_[m] = mapped_token(tokens[m], true);
            tree_parent_[m] = parent_idx[m];
        }
        for (size_t m = 0; m < M; ++m) {
            uint64_t t[4];
            std::fill_n(t, 4, p_.token_map[p_.pad_token_id]);
            // Walk s = 0, 1, ... back through the tree ancestors, then into the committed history.
            int node = int(m);
            size_t depth = 0;
            for (int a = int(m); a > 0; a = tree_parent_[size_t(a)]) ++depth;
            const size_t pos = tree_base_ + depth;
            for (size_t s = 0; s < 4 && s <= pos; ++s) {
                int32_t v;
                if (node >= 0) {
                    v = tree_tok_[size_t(node)];
                    node = tree_parent_[size_t(node)];
                } else {
                    v = history_[pos - s];
                }
                if (v < 0) break;
                t[s] = uint64_t(v);
            }
            hash_rows(t, out_rows.data() + m * kModules * kCols);
        }
        tree_pending_ = true;
    }

    // Keep tree nodes[0..n_acc) (root-anchored: nodes[0] = 0, parent(nodes[k]) = nodes[k - 1]) of the pending tree.
    void commit_tree_path(const int* nodes, size_t n_acc) {
        if (!tree_pending_ || tree_base_ != history_.size()) throw std::logic_error("no pending Engram tree");
        if (n_acc < 1 || n_acc > tree_M_ || !nodes || nodes[0] != 0)
            throw std::invalid_argument("Engram tree path must start at the root");
        for (size_t k = 1; k < n_acc; ++k)
            if (nodes[k] <= 0 || size_t(nodes[k]) >= tree_M_ || tree_parent_[size_t(nodes[k])] != nodes[k - 1])
                throw std::invalid_argument("Engram accepted nodes are not a tree path");
        history_.reserve(history_.size() + n_acc);
        for (size_t k = 0; k < n_acc; ++k) history_.push_back(tree_tok_[size_t(nodes[k])]);
        tree_pending_ = false;
    }
    void discard_tree() noexcept { tree_pending_ = false; }
    bool tree_pending() const noexcept { return tree_pending_; }

    static constexpr size_t kMaxTree = 8;

private:
    size_t tree_base_ = 0, tree_M_ = 0;
    bool tree_pending_ = false;
    std::array<int32_t, kMaxTree> tree_tok_{};
    std::array<int, kMaxTree> tree_parent_{};

    void hash_rows(const uint64_t (&t)[4], int32_t* out) const noexcept {
        for (size_t e = 0; e < kModules; ++e) {
            uint64_t rolling = t[0] * p_.mult[4 * e];
            for (size_t s = 1; s < 4; ++s) {
                rolling ^= t[s] * p_.mult[4 * e + s];
                for (size_t h = 0; h < 8; ++h) {
                    const size_t k = e * kCols + (s - 1) * 8 + h;
                    out[k] = int32_t(p_.offsets[k] + rolling % p_.primes[k]);
                }
            }
        }
    }
};

// Expand binary16 by bits so subnormals and signed zeros survive host FP modes.
inline float half_value(const uint8_t* p) {
    const uint32_t h = p[0] | (uint32_t(p[1]) << 8);
    const uint32_t sign = (h & 0x8000) << 16, frac = h & 1023, exp = (h >> 10) & 31;
    if (!exp) {
        if (!frac) return std::bit_cast<float>(sign);
        const unsigned shift = std::countl_zero(frac) - 21;
        return std::bit_cast<float>(sign | ((113 - shift) << 23) | (((frac << shift) & 1023) << 13));
    }
    return std::bit_cast<float>(sign | ((exp == 31 ? 255 : exp + 112) << 23) | (frac << 13));
}

// GGML ggml-quants.c::dequantize_row_q8_0. Eight independent F16-scale/int8 blocks per 256-element row.
inline void q8_0_dequant_row(const uint8_t* blk_272, float* dst_256) {
    for (size_t b = 0; b < kWidth / 32; ++b) {
        const uint8_t* blk = blk_272 + 34 * b;
        const float d = half_value(blk);
        for (size_t j = 0; j < 32; ++j)
            dst_256[b * 32 + j] = d * float(int8_t(blk[2 + j]));
    }
}

// GGML ggml-quants.c (7d7f0287530b), dequantize_row_q2_K through q5_K and get_scale_min_k4.
// Each row is one 256-element block laid out in little-endian bytes.
inline void q2_k_dequant_row(const uint8_t* row, float* dst) {
    const float d = half_value(row + 80), dmin = half_value(row + 82);
    for (int g = 0; g < 16; ++g) {
        const uint8_t scale = row[g];
        const float a = d * (scale & 15), b = dmin * (scale >> 4);
        const uint8_t* q = row + 16 + 32 * (g / 8) + 16 * (g & 1);
        const int shift = 2 * ((g / 2) & 3);
        for (int l = 0; l < 16; ++l)
            dst[16 * g + l] = a * ((q[l] >> shift) & 3) - b;
    }
}

inline void q3_k_dequant_row(const uint8_t* row, float* dst) {
    // The first 8 scale bytes hold the low nibbles, the last 4 hold two high bits per group.
    const uint8_t* scales = row + 96;
    const float d = half_value(row + 108);
    for (int g = 0; g < 16; ++g) {
        const int packed = ((scales[g & 7] >> (4 * (g / 8))) & 15) |
                           (((scales[8 + (g & 3)] >> (2 * (g / 4))) & 3) << 4);
        const float a = d * (packed - 32);
        const uint8_t* h = row + 16 * (g & 1);
        const uint8_t* q = h + 32 + 32 * (g / 8);
        const int shift = 2 * ((g / 2) & 3), mask = 1 << (g / 2);
        for (int l = 0; l < 16; ++l)
            dst[16 * g + l] = a * (((q[l] >> shift) & 3) - ((h[l] & mask) ? 0 : 4));
    }
}

// A Q4_K superblock is two F16 super-scales, 12 packed scale/min bytes, and 128 quant bytes.
inline void q4_k_dequant_row(const uint8_t* blk_144, float* dst_256) {
    const float d = half_value(blk_144), dmin = half_value(blk_144 + 2);
    const uint8_t *sc = blk_144 + 4, *qs = sc + 12;
    for (int g = 0; g < 8; ++g) {
        const int scale = g < 4 ? sc[g] & 63 : (sc[g+4] & 15) | ((sc[g-4] >> 6) << 4);
        const int min = g < 4 ? sc[g+4] & 63 : (sc[g+4] >> 4) | ((sc[g] >> 6) << 4);
        const float a = d * scale, b = dmin * min;
        for (int l = 0; l < 32; ++l) {
            const int q = (qs[(g / 2) * 32 + l] >> (4 * (g & 1))) & 15;
            dst_256[32 * g + l] = a * q - b;
        }
    }
}

inline void q5_k_dequant_row(const uint8_t* blk_176, float* dst_256) {
    const float d = half_value(blk_176), dmin = half_value(blk_176 + 2);
    const uint8_t *sc = blk_176 + 4, *qh = sc + 12, *qs = qh + 32;
    for (int g = 0; g < 8; ++g) {
        const int scale = g < 4 ? sc[g] & 63 : (sc[g+4] & 15) | ((sc[g-4] >> 6) << 4);
        const int min = g < 4 ? sc[g+4] & 63 : (sc[g+4] >> 4) | ((sc[g] >> 6) << 4);
        const float a = d * scale, b = dmin * min;
        for (int l = 0; l < 32; ++l) {
            const int low = (qs[(g / 2) * 32 + l] >> (4 * (g & 1))) & 15;
            const int high = ((qh[l] >> g) & 1) << 4;
            dst_256[32 * g + l] = a * (low | high) - b;
        }
    }
}

// GGML ggml-quants.c::dequantize_row_iq4_nl (block_iq4_nl: F16 d + 16 packed nibbles per 32 elements).
inline constexpr int8_t kValuesIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

inline void iq4_nl_dequant_row(const uint8_t* blk_144, float* dst_256) {
    for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = blk_144 + 18 * b;
        const float d = half_value(blk);
        const uint8_t* qs = blk + 2;
        float* y = dst_256 + 32 * b;
        for (int j = 0; j < 16; ++j) {
            y[j] = d * float(kValuesIq4Nl[qs[j] & 0xF]);
            y[j + 16] = d * float(kValuesIq4Nl[qs[j] >> 4]);
        }
    }
}

inline void bf16_dequant_row(const uint8_t* blk_512, float* dst_256) {
    for (size_t i = 0; i < kWidth; ++i) {
        const uint8_t* p = blk_512 + 2 * i;
        const uint16_t u16 = uint16_t(p[0]) | (uint16_t(p[1]) << 8);
        dst_256[i] = std::bit_cast<float>(uint32_t(u16) << 16);
    }
}

inline constexpr float e8m0_to_fp32(uint8_t e) {
    if (e == 255) return std::bit_cast<float>(0x7FC00000u);
    if (e == 0) return std::bit_cast<float>(0x00400000u); // 2^-127
    return std::bit_cast<float>(uint32_t(e) << 23);
}

// OCP E4M3FN reserves only the all-ones magnitude for NaN. Both zeros retain their sign.
inline constexpr auto kE4M3ToF32 = []() consteval {
    std::array<float, 256> table{};
    for (uint32_t q = 0; q < table.size(); ++q) {
        const uint32_t sign = (q & 0x80u) << 24;
        const uint32_t exp = (q >> 3) & 0xFu;
        uint32_t man = q & 7u;
        uint32_t bits = sign;
        if (exp == 15 && man == 7) {
            bits |= 0x7FC00000u;
        } else if (exp != 0) {
            bits |= ((exp + 120u) << 23) | (man << 20);
        } else if (man != 0) {
            // Normalize man * 2^-9, starting from the minimum normal exponent (-6).
            uint32_t biased = 121;
            while (man < 8) {
                man <<= 1;
                --biased;
            }
            bits |= (biased << 23) | ((man & 7u) << 20);
        }
        table[q] = std::bit_cast<float>(bits);
    }
    return table;
}();

inline void mxfp8_dequant_row(const uint8_t* blk_264, float* dst_256) {
    for (size_t b = 0; b < kWidth / 32; ++b) {
        const uint8_t* blk = blk_264 + 33 * b;
        const float scale = e8m0_to_fp32(blk[0]);
        const uint8_t* qs = blk + 1;
        for (size_t i = 0; i < 32; ++i)
            dst_256[32 * b + i] = scale * kE4M3ToF32[qs[i]];
    }
}

// Distinct decoder types, so each expansion instantiation inlines its own row decoder.
struct Q8_0Row {
    void operator()(const uint8_t* row, float* dst) const { q8_0_dequant_row(row, dst); }
};
struct Q2KRow {
    void operator()(const uint8_t* row, float* dst) const { q2_k_dequant_row(row, dst); }
};
struct Q3KRow {
    void operator()(const uint8_t* row, float* dst) const { q3_k_dequant_row(row, dst); }
};
struct Q4KRow {
    void operator()(const uint8_t* row, float* dst) const { q4_k_dequant_row(row, dst); }
};
struct Q5KRow {
    void operator()(const uint8_t* row, float* dst) const { q5_k_dequant_row(row, dst); }
};
struct Iq4NlRow {
    void operator()(const uint8_t* row, float* dst) const { iq4_nl_dequant_row(row, dst); }
};

struct Bf16Row {
    void operator()(const uint8_t* row, float* dst) const { bf16_dequant_row(row, dst); }
};
struct Mxfp8Row {
    void operator()(const uint8_t* row, float* dst) const { mxfp8_dequant_row(row, dst); }
};

inline void engram_dequant_row(uint32_t tensor_type, const uint8_t* row, float* dst_256) {
    if (tensor_type == kTypeQ8_0) q8_0_dequant_row(row, dst_256);
    else if (tensor_type == kTypeQ2K) q2_k_dequant_row(row, dst_256);
    else if (tensor_type == kTypeQ3K) q3_k_dequant_row(row, dst_256);
    else if (tensor_type == kTypeQ4K) q4_k_dequant_row(row, dst_256);
    else if (tensor_type == kTypeQ5K) q5_k_dequant_row(row, dst_256);
    else if (tensor_type == kTypeIq4Nl) iq4_nl_dequant_row(row, dst_256);
    else if (tensor_type == kTypeBf16) bf16_dequant_row(row, dst_256);
    else if (tensor_type == kTypeMxfp8) mxfp8_dequant_row(row, dst_256);
    else throw std::invalid_argument("unsupported Engram tensor type (expected Q8_0/Q2_K/Q3_K/Q4_K/Q5_K/IQ4_NL/BF16/MXFP8)");
}

namespace detail {
#ifdef B70_DSV41_HAS_URING
// Linux direct-read batching inspired by steveseguin/b70-soft-mxfp4
// 63b3d0be, csrc/dsv41_direct.hpp. Each worker owns its SQ/CQ. Only
// private staging pages are submitted, never cache or decoder storage.
class DirectRows {
    static constexpr unsigned page = 4096, stride = 2 * page;
    static_assert(kRowBytesBf16 <= page);
    struct Mapping {
        Mapping() = default;
        Mapping(const Mapping&) = delete;
        Mapping& operator=(const Mapping&) = delete;
        uint8_t* base = nullptr;
        size_t bytes = 0;
        bool map(int fd, size_t n, off_t offset) {
            void* p = ::mmap(nullptr, n, PROT_READ | PROT_WRITE,
                             MAP_SHARED | (fd < 0 ? MAP_ANONYMOUS : 0), fd, offset);
            if (p == MAP_FAILED) return false;
            base = static_cast<uint8_t*>(p);
            bytes = n;
            return true;
        }
        ~Mapping() { if (base) ::munmap(base, bytes); }
        std::atomic_ref<unsigned> word(unsigned off) {
            return std::atomic_ref<unsigned>(*reinterpret_cast<unsigned*>(base + off));
        }
    };

    struct Ring {
        io_uring_params p{};
        int fd = -1;
        Mapping sq, cq, entries;
        ~Ring() { if (fd >= 0) ::close(fd); }

        bool setup(unsigned depth) {
            do { fd = ::syscall(SYS_io_uring_setup, depth, &p); } while (fd < 0 && errno == EINTR);
            if (fd < 0) return false;
            // Separate mappings also work when SINGLE_MMAP is advertised.
            return sq.map(fd, p.sq_off.array + p.sq_entries * sizeof(unsigned), IORING_OFF_SQ_RING) &&
                   cq.map(fd, p.cq_off.cqes + p.cq_entries * sizeof(io_uring_cqe), IORING_OFF_CQ_RING) &&
                   entries.map(fd, p.sq_entries * sizeof(io_uring_sqe), IORING_OFF_SQES);
        }

        int enter(unsigned submit, unsigned wait) const {
            int rc;
            do {
                rc = ::syscall(SYS_io_uring_enter, fd, submit, wait,
                               wait ? IORING_ENTER_GETEVENTS : 0, nullptr, 0);
            } while (rc < 0 && errno == EINTR);
            return rc;
        }

        // One bounded wave. No allocation, cache lock, callback or exception
        // until every submitted request (including failures) is accounted for.
        bool read(int file, uint8_t* pages, const uint64_t* offsets, unsigned count, size_t rb) {
            auto tail = sq.word(p.sq_off.tail);
            unsigned pos = tail.load(std::memory_order_relaxed);
            if (pos != sq.word(p.sq_off.head).load(std::memory_order_acquire)) return false;
            auto* array = reinterpret_cast<unsigned*>(sq.base + p.sq_off.array);
            auto* requests = reinterpret_cast<io_uring_sqe*>(entries.base);
            for (unsigned i = 0; i < count; ++i) {
                const unsigned index = pos++ & (p.sq_entries - 1);
                array[index] = index;
                auto& r = requests[index];
                r = {};
                r.opcode = IORING_OP_READ;
                r.fd = file;
                r.off = offsets[i] & ~uint64_t(page - 1);
                r.addr = uintptr_t(pages + i * stride);
                r.user_data = offsets[i] % page + rb; // minimum complete result, even at EOF
                r.len = r.user_data <= page ? page : stride;
            }
            tail.store(pos, std::memory_order_release);
            unsigned sent = 0;
            while (sent < count) {
                const int n = enter(count - sent, 0);
                if (n <= 0) break;
                sent += unsigned(n);
            }
            bool ok = sent == count;
            auto head = cq.word(p.cq_off.head);
            unsigned cursor = head.load(std::memory_order_relaxed);
            auto ready = cq.word(p.cq_off.tail);
            auto* results = reinterpret_cast<io_uring_cqe*>(cq.base + p.cq_off.cqes);
            while (sent) {
                if (ready.load(std::memory_order_acquire) - cursor < sent && enter(0, sent) < 0) {
                    // Failed waits do not cancel submitted reads. Drain via poll
                    // before retiring this ring, including on partial submission.
                    ok = false;
                    pollfd event{fd, POLLIN, 0};
                    ::poll(&event, 1, -1);
                }
                const unsigned end = ready.load(std::memory_order_acquire);
                sent -= end - cursor;
                while (cursor != end) {
                    const auto& result = results[cursor++ & (p.cq_entries - 1)];
                    if (result.res < int(result.user_data)) ok = false;
                }
                head.store(cursor, std::memory_order_release);
            }
            return ok;
        }
    };

public:
    static constexpr unsigned max_depth = (2u << 20) / stride;
    DirectRows() = default;
    DirectRows(const DirectRows&) = delete;
    DirectRows& operator=(const DirectRows&) = delete;
    ~DirectRows() {
        rings_.reset();
        if (file_ >= 0) ::close(file_);
    }

    bool setup(const MappedFile& source, unsigned workers) {
        do { file_ = ::open(source.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC); }
        while (file_ < 0 && errno == EINTR);
        struct stat a{}, b{};
        if (file_ < 0 || ::fstat(source.fd, &a) || ::fstat(file_, &b) ||
            a.st_dev != b.st_dev || a.st_ino != b.st_ino || !S_ISREG(b.st_mode)) return false;
        if (!workers || workers > max_depth) return false;
        depth_ = std::clamp(env_int("B70_DSV41_ENGRAM_URING_QD", int(max_depth)), 1, int(max_depth / workers));
        if (!budget_.reserve(workers * depth_)) return false;
        rings_ = std::make_unique<Ring[]>(workers);
        for (unsigned i = 0; i < workers; ++i)
            if (!rings_[i].setup(depth_)) return false;
        return pages_.map(-1, workers * depth_ * stride, 0);
    }

    unsigned depth() const { return enabled_ ? depth_ : 0; }
    const uint8_t* row(size_t worker, unsigned i, uint64_t offset) const {
        return pages_.base + (worker * depth_ + i) * stride + offset % page;
    }
    bool read(size_t worker, const uint64_t* offsets, unsigned count, size_t rb) {
        if (!enabled_ || count > depth_ || rb > page) return false;
        if (rings_[worker].read(file_, pages_.base + worker * depth_ * stride, offsets, count, rb)) return true;
        // Unsupported direct I/O, short data or failed submission. Never
        // resubmit leftover SQEs. Re-read the entire wave via read_at().
        enabled_ = false;
        return false;
    }

private:
    int file_ = -1;
    unsigned depth_ = 0;
    std::atomic<bool> enabled_{true};
    // Bound staging across both modules and concurrent readers. Destroy
    // the mapping before releasing its share, including on setup failure.
    struct Budget {
        inline static std::atomic<unsigned> used{0};
        unsigned slots = 0;
        bool reserve(unsigned n) {
            unsigned old = used.load();
            do {
                if (n > max_depth - old) return false;
            } while (!used.compare_exchange_weak(old, old + n));
            slots = n;
            return true;
        }
        ~Budget() { used -= slots; }
    } budget_;
    Mapping pages_;
    std::unique_ptr<Ring[]> rings_;
};
#endif

// launch() numbers unique rows in order of first appearance. A repeated
// index therefore always names an already expanded destination in this batch.
template<class Index, class Decode>
inline void expand_duplicate_rows(const uint8_t* slab, size_t row_bytes, Decode decode, const size_t* indices,
                                  size_t count, float* out_f32, Index* first_dst) {
    size_t seen_unique = 0;
    for (size_t i = 0; i < count; ++i) {
        const size_t u = indices[i];
        float* dst = out_f32 + i * kWidth;
        if (u == seen_unique) {
            first_dst[u] = Index(i);
            ++seen_unique;
            decode(slab + u * row_bytes, dst);
        } else {
            std::memcpy(dst, out_f32 + size_t(first_dst[u]) * kWidth, kWidth * sizeof(float));
        }
    }
}

template<class Index>
inline void expand_duplicate_q5_k_rows(const uint8_t* slab, const size_t* indices, size_t count,
                                       float* out_f32, Index* first_dst) {
    expand_duplicate_rows(slab, kRowBytesQ5K, Q5KRow{}, indices, count, out_f32, first_dst);
}

template<class Index>
inline void expand_duplicate_iq4_nl_rows(const uint8_t* slab, const size_t* indices, size_t count,
                                         float* out_f32, Index* first_dst) {
    expand_duplicate_rows(slab, kRowBytesIq4Nl, Iq4NlRow{}, indices, count, out_f32, first_dst);
}
} // namespace detail

// One reusable slot per module. The input is one module's compact [n_text,24] slice of global row numbers.
// Generation zero requests a synchronous read. A new fast batch can reuse matching decoded rows from
// the same module's pending batch. Consumption, failure and rollback end that eligibility.
//
// Wave-20X: B70_DSV41_ENGRAM_FAST (default 1) switches to a shared pool of B70_DSV41_ENGRAM_WORKERS readers
// (default 32, clamped 1..32) that serves both modules in launch order, a module with a waiting consumer first. launch()
// deduplicates through a reusable sorted scratch, so every worker reads a contiguous run of ascending file offsets,
// and each worker decodes its rows into FP32 as soon as they arrive. consume_or_read() then only gathers rows by
// index. start_prefetch() of the rows already pending returns the pending generation. The decoders are the same
// functions, so the output is bit-identical. The default of 32 comes from the 1214 IQ2_XXS shard-3 ABBA in
// arcane/tests/test_dsv41_w20x_engram_fast_cpu.cpp (M=256, module 0: 103 ms legacy, 28 ms x16, 17 ms x32); the
// NVMe still scales with queue depth there and idle readers cost no host memory. B70_DSV41_ENGRAM_FAST=0 keeps the
// earlier reader: four (WORKERS) readers bound to each module, first-appearance dedup, raw slab and serial expansion
// on the consumer thread.
// Linux: B70_DSV41_ENGRAM_URING_DIRECT=0 forces buffered reads. The default
// batches cache misses per worker, up to B70_DSV41_ENGRAM_URING_QD reads
// each (8 at 32 workers), always within a shared 2 MiB staging budget.
//
// Wave-28V: raw_out keeps the file bytes of an MXFP8 table (264 instead of 1024 per row) through the fast pool, the
// carry-forward and the gather; consume_or_read_raw() returns them and the device decodes. Other tables and the
// legacy reader ignore the request, see raw_out().
class DeepSeek41EngramReader {
public:
    static constexpr size_t kMaxPositions = 4096;
    static constexpr size_t kWorkers = 4;  // legacy readers per module
    static constexpr size_t kDefaultFastWorkers = 32, kMaxWorkers = 32, kMaxRowBytes = 512;
    static_assert(kRowBytesBf16 == kMaxRowBytes && kRowBytesMxfp8 <= kMaxRowBytes && kRowBytesQ8_0 <= kMaxRowBytes &&
                  kRowBytesQ5K <= kMaxRowBytes && kRowBytesQ4K <= kMaxRowBytes && kRowBytesIq4Nl <= kMaxRowBytes &&
                  kRowBytesQ3K <= kMaxRowBytes && kRowBytesQ2K <= kMaxRowBytes);
    static_assert(kMaxPositions * kCols <= UINT32_MAX);

    struct CacheStats {
        uint64_t hits = 0, misses = 0, evictions = 0;
        size_t bytes_used = 0, capacity_rows = 0;
    };

private:
    // Both raw and decoded rows depend on the same file version, even with the raw cache off.
    // Only updated between batches, once every worker for this module has drained.
    struct TableVersion {
        uint32_t version = 0;
#ifndef _WIN32
        struct stat stamp{};
#endif
        bool begin_batch(const MappedFile& file) {
            const auto previous = version;
#ifdef _WIN32
            // MappedFile opens the table with FILE_SHARE_READ only.
            (void)file;
            version = 1;
#else
            // One metadata check per launch. An edited or truncated table must
            // not return old bytes or hide a short read after a rollback.
            struct stat now{};
            if (::fstat(file.fd, &now)) throw std::runtime_error("cannot stat Engram table");
            if (!version || now.st_size != stamp.st_size ||
                now.st_mtim.tv_sec != stamp.st_mtim.tv_sec || now.st_mtim.tv_nsec != stamp.st_mtim.tv_nsec ||
                now.st_ctim.tv_sec != stamp.st_ctim.tv_sec || now.st_ctim.tv_nsec != stamp.st_ctim.tv_nsec) {
                if (version == UINT32_MAX) throw std::overflow_error("Engram table version exhausted");
                stamp = now;
                ++version;
            }
#endif
            return previous == version;
        }
    };

    // One cache per immutable (open file, table offset, type, row width). Global row
    // numbers include head offsets. Reset cancels tickets, but these raw bytes stay
    // valid until the module's file version changes or the reader is destroyed.
    class RowCache {
        static constexpr size_t ways = 4, stripes = 128;
        struct Set {
            uint64_t tags[ways]{};
            uint8_t order[ways]{0, 1, 2, 3};  // MRU first, unused ways at the back

            void touch(size_t way) noexcept {
                size_t pos = 0;
                while (order[pos] != way) ++pos;
                for (; pos; --pos) order[pos] = order[pos - 1];
                order[0] = uint8_t(way);
            }
        };
        struct alignas(64) Stripe {
            std::mutex mu;
            uint64_t hits = 0, misses = 0, evictions = 0;
        };
        Stripe locks_[stripes];
        size_t count_;
        std::unique_ptr<Set[]> sets_;
        std::unique_ptr<uint8_t[]> data_;
        size_t bytes_;

    public:
        static size_t budget() {
            const char* value = std::getenv("B70_DSV41_ENGRAM_CACHE_MB");
            if (!value || !*value) value = std::getenv("B70_DSV41_ENGRAM_CACHE_MIB"); // older launchers
            char* end = nullptr;
            const long mib = value && *value ? std::strtol(value, &end, 10) : 64;
            if (end && *end) return 0;
            return size_t(std::clamp(mib, 0L, 512L)) << 20;
        }

        static size_t compute_sets(size_t budget, size_t rb) noexcept {
            if (!rb || rb > (SIZE_MAX - sizeof(Set)) / ways || budget <= sizeof(RowCache)) return 0;
            const size_t per_set = sizeof(Set) + ways * rb;
            return std::bit_floor((budget - sizeof(RowCache)) / per_set);
        }

        RowCache(size_t budget, size_t rb)
            : count_(compute_sets(budget, rb)),
              sets_(count_ ? std::make_unique<Set[]>(count_) : nullptr),
              data_(count_ ? std::make_unique_for_overwrite<uint8_t[]>(count_ * ways * rb) : nullptr),
              bytes_(count_ ? sizeof(RowCache) + count_ * (sizeof(Set) + ways * rb) : 0) {}

        // No lock across I/O. Each module has only one active batch and
        // launch() deduplicates keys. Publish only complete rows.
        bool access(size_t module, uint32_t version, uint32_t row, uint8_t* raw, size_t rb, bool publish) {
            static_assert(kModules == 2 && kRows <= INT32_MAX);
            const uint32_t key = (uint32_t(module) << 31) | row;
            const uint64_t tag = (uint64_t(version) << 32) | key;
            const size_t i = (row ^ (module * 0x9e3779b9u)) & (count_ - 1);
            auto& set = sets_[i];
            auto& stripe = locks_[i % stripes];
            uint8_t* base = data_.get() + i * ways * rb;
            std::lock_guard lock(stripe.mu);
            if (!publish) {
                for (size_t w = 0; w < ways; ++w) {
                    if (set.tags[w] == tag) {
                        std::memcpy(raw, base + w * rb, rb);
                        set.touch(w);
                        ++stripe.hits;
                        return true;
                    }
                }
                ++stripe.misses;
                return false;
            }
            const size_t w = set.order[ways - 1];
            if (set.tags[w]) ++stripe.evictions;
            std::memcpy(base + w * rb, raw, rb);
            set.tags[w] = tag;
            set.touch(w);
            return true;
        }

        CacheStats stats() {
            CacheStats result{};
            result.bytes_used = bytes_;
            result.capacity_rows = count_ * ways;
            for (auto& stripe : locks_) {
                std::lock_guard lock(stripe.mu);
                result.hits += stripe.hits;
                result.misses += stripe.misses;
                result.evictions += stripe.evictions;
            }
            return result;
        }
    };

    struct Slot {
        std::mutex api;  // serialize producers and consumers of this buffer only
        std::condition_variable work, idle;  // `work` wakes this module's legacy readers
        TableVersion table;
        std::vector<int32_t> rows, unique;
        std::vector<size_t> indices;
        std::vector<uint64_t> order;         // fast: (row << 32 | position) sort scratch, reused across launches
        PageAlignedBuffer<uint8_t> slab;     // legacy: raw rows in first-appearance order; raw_out: ascending order
        PageAlignedBuffer<float> dequant;    // fast: FP32 rows in ascending row order, [unique, 256]
        // Fast workers own disjoint slices. Keep the previous buffers for the sorted merge.
        std::vector<uint8_t> done, carry_done;
        std::vector<int32_t> carry_unique;
        PageAlignedBuffer<float> carry_dequant;
        PageAlignedBuffer<uint8_t> carry_slab;  // raw_out
        uint64_t epoch = 0;  // worker launch serial, distinct from the valid generation
        uint64_t draft_epoch = 0;  // survives cancellation until the draft workers drain
        uint64_t gen = 0;
        uint64_t queued = 0;  // reader-wide launch order, for the fast pool's priority
        size_t active = 0, consumer_waiting = 0;
        std::atomic<bool> cancel{false};
        std::exception_ptr failure;
        std::vector<size_t> reads;
    };
    const EngramTable table_;
    std::unique_ptr<RowCache> cache_;
#ifdef B70_DSV41_HAS_URING
    std::unique_ptr<detail::DirectRows> direct_;
#endif
    const bool draft_prefetch_ = env_flag("B70_DSV41_ENGRAM_DRAFT_PREFETCH",
                                          env_flag("B70_DSV41_ENGRAM_DRAFT_OVERLAP", true));
    bool fast_ = true;
    bool raw_out_ = false;  // fast MXFP8 only: rows stay encoded in Slot::slab, nothing is decoded here
    size_t n_workers_ = kDefaultFastWorkers;
    Slot slots_[kModules];
    std::mutex mu_;
    std::condition_variable work_;  // fast: wakes the shared pool
    uint64_t serial_ = 0;
    uint64_t cancel_epoch_ = 0;
    uint64_t prefetch_hits_ = 0, launches_ = 0, prefix_waits_ = 0;
    bool stopping_ = false;
    std::vector<std::thread> threads_;

    // The row type is fixed per table, so the decoder is a template argument and hot loops have no type branch.
    template<class F>
    void with_decoder(F&& f) const {
        switch (table_.tensor_type) {
            case kTypeQ8_0:  f(Q8_0Row{}); break;
            case kTypeIq4Nl: f(Iq4NlRow{}); break;
            case kTypeBf16:  f(Bf16Row{}); break;
            case kTypeMxfp8: f(Mxfp8Row{}); break;
            case kTypeQ2K:   f(Q2KRow{}); break;
            case kTypeQ3K:   f(Q3KRow{}); break;
            case kTypeQ4K:   f(Q4KRow{}); break;
            default:         f(Q5KRow{}); break;
        }
    }

    // Requires mu_. Module whose current epoch this worker has not served yet, or -1. A module with a waiting
    // consumer goes first, then launch order: start_engram() launches module 0 before module 1, and a next-chunk
    // lookahead launched after module e is consumed does not overtake the other module's current-chunk read.
    int pick(const std::array<uint64_t, kModules>& seen, int only) const {
        if (only >= 0) return slots_[only].epoch != seen[size_t(only)] ? only : -1;
        int best = -1;
        for (size_t e = 0; e < kModules; ++e) {
            const Slot& s = slots_[e];
            if (!s.active || s.epoch == seen[e]) continue;  // skip epochs served entirely by carry-forward
            if (best < 0) {
                best = int(e);
                continue;
            }
            const Slot& b = slots_[size_t(best)];
            if ((s.consumer_waiting && !b.consumer_waiting) ||
                (bool(s.consumer_waiting) == bool(b.consumer_waiting) && s.queued < b.queued))
                best = int(e);
        }
        return best;
    }

    // Fast workers own contiguous sorted slices. Legacy workers stride
    // through first appearances and leave decoding to the consumer.
    template<class Decode>
    void read_rows(Slot& s, size_t id, size_t& done, Decode decode) {
        const size_t module = size_t(&s - slots_), rb = table_.row_bytes;
        const size_t n = s.unique.size();
        const size_t begin = fast_ ? id * n / n_workers_ : id;
        const size_t end = fast_ ? (id + 1) * n / n_workers_ : n;
        const size_t step = fast_ ? 1 : n_workers_;
        alignas(64) uint8_t raw[kMaxRowBytes];
        auto finish = [&](size_t j, bool miss) {
            if (miss && cache_) cache_->access(module, s.table.version, s.unique[j], raw, rb, true);
            if (fast_) {
                if (raw_out_) std::memcpy(s.slab.data() + j * rb, raw, rb);
                else decode(raw, s.dequant.data() + j * kWidth);
                s.done[j] = 1;
            } else {
                std::memcpy(s.slab.data() + j * rb, raw, rb);
            }
            ++done;
        };
#ifdef B70_DSV41_HAS_URING
        const size_t worker = fast_ ? id : module * n_workers_ + id;
        const unsigned depth = direct_ ? direct_->depth() : 0;
        uint64_t offsets[detail::DirectRows::max_depth];
        size_t indices[detail::DirectRows::max_depth];
        unsigned pending = 0;
        auto flush = [&] {
            if (!pending || s.cancel.load()) return;
            const bool direct = direct_->read(worker, offsets, pending, rb);
            for (unsigned i = 0; i < pending && !s.cancel.load(); ++i) {
                if (direct) std::memcpy(raw, direct_->row(worker, i, offsets[i]), rb);
                else table_.file->read_at(raw, rb, offsets[i]);
                finish(indices[i], true);
            }
            pending = 0;
        };
#endif
        for (size_t j = begin; j < end && !s.cancel.load(); j += step) {
            if (fast_ && s.done[j]) { ++done; continue; }
            const uint32_t row = uint32_t(s.unique[j]);
            if (cache_ && cache_->access(module, s.table.version, row, raw, rb, false)) {
                finish(j, false);
                continue;
            }
            const uint64_t offset = table_.table_base_off + uint64_t(row) * rb;
#ifdef B70_DSV41_HAS_URING
            if (depth) {
                offsets[pending] = offset;
                indices[pending++] = j;
                if (pending == depth) flush();
                continue;
            }
#endif
            table_.file->read_at(raw, rb, offset);
            finish(j, true);
        }
#ifdef B70_DSV41_HAS_URING
        flush();
#endif
    }

    // only < 0: a shared fast-pool worker serving both modules; otherwise a legacy reader bound to module `only`.
    void worker(size_t id, int only) {
        std::array<uint64_t, kModules> seen{};
        std::condition_variable& cv = only < 0 ? work_ : slots_[only].work;
        std::unique_lock lock(mu_);
        for (;;) {
            int e = -1;
            cv.wait(lock, [&] { return stopping_ || (e = pick(seen, only)) >= 0; });
            if (stopping_) return;
            Slot& s = slots_[e];
            seen[size_t(e)] = s.epoch;
            lock.unlock();
            size_t done = 0;
            try {
                with_decoder([&](auto decode) { read_rows(s, id, done, decode); });
                lock.lock();
            } catch (...) {
                lock.lock();
                s.cancel = true;
                if (!s.failure) s.failure = std::current_exception();
            }
            s.reads[id] = done;
            if (--s.active == 0) s.idle.notify_all();
        }
    }

    void stop() {
        {
            std::lock_guard lock(mu_);
            stopping_ = true;
            for (auto& s : slots_) {
                s.cancel = true;
                s.work.notify_all();
                s.idle.notify_all();
            }
            work_.notify_all();
        }
        for (auto& t : threads_) t.join();
    }

    Slot& checked(int module, const int32_t* rows, size_t n) {
        if (unsigned(module) >= kModules || !rows || !n || n > kMaxPositions)
            throw std::invalid_argument("invalid Engram module or batch");
        for (size_t j = 0; j < n * kCols; ++j)
            if (uint64_t(rows[j]) >= kRows) throw std::out_of_range("Engram row");
        return slots_[module];
    }

    // Fast dedup: sort (row, position), keep each row once in ascending order (= ascending file offset) and point
    // every position at its row. Rows are validated non-negative, so the packed key orders like the pair.
    static void dedup_sorted(Slot& s, size_t count) {
        s.order.resize(count);
        for (size_t i = 0; i < count; ++i) s.order[i] = (uint64_t(uint32_t(s.rows[i])) << 32) | uint64_t(i);
        std::sort(s.order.begin(), s.order.end());
        for (size_t k = 0; k < count; ++k) {
            const auto row = int32_t(uint32_t(s.order[k] >> 32));
            if (s.unique.empty() || s.unique.back() != row) s.unique.push_back(row);
            s.indices[size_t(uint32_t(s.order[k]))] = s.unique.size() - 1;
        }
    }

    // Both sets are sorted by file row, independent of the gather order and duplicates.
    size_t carry_rows(Slot& s) const {
        const size_t rb = table_.row_bytes;
        size_t copied = 0, old = 0;
        for (size_t j = 0; j < s.unique.size(); ++j) {
            while (old < s.carry_unique.size() && s.carry_unique[old] < s.unique[j]) ++old;
            if (old == s.carry_unique.size()) break;
            if (s.carry_unique[old] != s.unique[j] || !s.carry_done[old]) continue;
            if (raw_out_)
                std::memcpy(s.slab.data() + j * rb, s.carry_slab.data() + old * rb, rb);
            else
                std::memcpy(s.dequant.data() + j * kWidth, s.carry_dequant.data() + old * kWidth,
                            kWidth * sizeof(float));
            s.done[j] = 1;
            ++copied;
        }
        return copied;
    }

    // Requires s.api and mu_. No vector or buffer may move until every reader
    // from the previous epoch has acknowledged completion (even on failure).
    uint64_t launch(Slot& s, const int32_t* rows, size_t count, std::unique_lock<std::mutex>& lock) {
        const uint64_t epoch0 = cancel_epoch_;
        const auto interrupted = [&] { return stopping_ || cancel_epoch_ != epoch0; };
        const auto pending = [&] { return fast_ && s.gen && !s.failure && !s.cancel.load(); };
        if (s.active) {
            // Let the draft anchor finish. A mismatched batch still cancels outstanding work.
            if (pending() && s.unique.size() <= kCols && s.rows.size() < count &&
                std::equal(s.rows.begin(), s.rows.end(), rows))
                ++prefix_waits_;
            else
                s.cancel = true;
            s.idle.wait(lock, [&] { return !s.active || interrupted(); });
        }
        if (interrupted()) return 0;
        // s.api excludes other launches and consumes. Retire the old ticket before
        // rebuilding outside mu_, then check the rollback epoch again before publication.
        const bool eligible = pending();
        s.gen = 0;
        lock.unlock();
        const bool unchanged = (fast_ || cache_) && s.table.begin_batch(*table_.file);
        const bool carry = eligible && unchanged && std::find(s.done.begin(), s.done.end(), 1) != s.done.end();
        if (carry) {
            s.unique.swap(s.carry_unique);
            s.done.swap(s.carry_done);
            if (raw_out_) std::swap(s.slab, s.carry_slab);
            else std::swap(s.dequant, s.carry_dequant);
        }
        s.rows.assign(rows, rows + count);
        s.indices.resize(count);
        s.unique.clear();
        bool all_done = false;
        if (fast_) {
            dedup_sorted(s, count);
            if (raw_out_) {
                const size_t bytes = s.unique.size() * table_.row_bytes;
                if (bytes > s.slab.count) s.slab.resize(bytes);
            } else {
                const size_t floats = s.unique.size() * kWidth;
                if (floats > s.dequant.count) s.dequant.resize(floats);
            }
            s.done.assign(s.unique.size(), 0);
            all_done = carry && carry_rows(s) == s.unique.size();
        } else {
            std::unordered_map<int32_t, size_t> lookup;
            lookup.reserve(count);
            for (size_t i = 0; i < count; ++i) {
                auto [it, fresh] = lookup.emplace(rows[i], s.unique.size());
                if (fresh) s.unique.push_back(rows[i]);
                s.indices[i] = it->second;
            }
            const size_t bytes = s.unique.size() * table_.row_bytes;
            if (bytes > s.slab.count) s.slab.resize(bytes);
        }
        lock.lock();
        if (interrupted()) {
            s.gen = 0;
            s.cancel = true;
            return 0;
        }
        s.failure = nullptr;
        s.cancel = false;
        s.gen = ++serial_;
        ++s.epoch;
        s.queued = ++launches_;
        if (all_done) {
            // No worker will see this epoch. Report the same logical slices as read_rows().
            const size_t n = s.unique.size();
            for (size_t i = 0; i < n_workers_; ++i)
                s.reads[i] = (i + 1) * n / n_workers_ - i * n / n_workers_;
            return s.gen;
        }
        s.active = n_workers_;
        (fast_ ? work_ : s.work).notify_all();
        return s.gen;
    }

    // Legacy: decode on the consumer thread. Requires first-appearance indices from the legacy launch().
    template<class Decode>
    void expand(Slot& s, size_t count, float* out_f32, Decode decode) {
        const size_t rb = table_.row_bytes;
        if (s.unique.size() == count) {
            for (size_t i = 0; i < count; ++i)
                decode(s.slab.data() + i * rb, out_f32 + i * kWidth);
        } else if (count <= size_t(UINT16_MAX) + 1) {
            std::array<uint16_t, kMaxPositions * kCols> first_dst;
            detail::expand_duplicate_rows(s.slab.data(), rb, decode, s.indices.data(), count, out_f32,
                                          first_dst.data());
        } else {
            // Up to 4096 * 24 rows. Reuse consumed indices for wide destinations:
            // u <= i and launch() rebuilds every index before the next consume.
            detail::expand_duplicate_rows(s.slab.data(), rb, decode, s.indices.data(), count, out_f32,
                                          s.indices.data());
        }
    }

    // Requires s.api: only launch() writes s.rows, and it holds s.api.
    static bool same_rows(const Slot& s, const int32_t* rows, size_t count) {
        return s.rows.size() == count && std::equal(s.rows.begin(), s.rows.end(), rows);
    }

public:
    // fast < 0: B70_DSV41_ENGRAM_FAST (default 1). workers <= 0: B70_DSV41_ENGRAM_WORKERS (default 32 fast, 4 legacy).
    // raw_out: see raw_out().
    explicit DeepSeek41EngramReader(EngramTable table, int fast = -1, int workers = 0, bool raw_out = false)
        : table_(std::move(table)) {
        if (!table_.file || !engram_row_bytes(table_.tensor_type) ||
            table_.row_bytes != engram_row_bytes(table_.tensor_type) || table_.table_base_off > table_.file->size ||
            kRows * table_.row_bytes > table_.file->size - table_.table_base_off)
            throw std::invalid_argument("invalid Engram table extent");
        if (const size_t budget = RowCache::budget()) {
            if (RowCache::compute_sets(budget, table_.row_bytes) > 0)
                cache_ = std::make_unique<RowCache>(budget, table_.row_bytes);
        }
        fast_ = fast < 0 ? env_flag("B70_DSV41_ENGRAM_FAST", true) : fast != 0;
        raw_out_ = raw_out && fast_ && table_.tensor_type == kTypeMxfp8;
        if (workers <= 0)
            workers = env_int("B70_DSV41_ENGRAM_WORKERS", int(fast_ ? kDefaultFastWorkers : kWorkers));
        n_workers_ = size_t(std::clamp(workers, 1, int(kMaxWorkers)));
#ifdef B70_DSV41_HAS_URING
        if (env_flag("B70_DSV41_ENGRAM_URING_DIRECT", true)) {
            auto direct = std::make_unique<detail::DirectRows>();
            if (direct->setup(*table_.file, unsigned(fast_ ? n_workers_ : kModules * n_workers_)))
                direct_ = std::move(direct);
        }
#endif
        for (auto& s : slots_) s.reads.assign(n_workers_, 0);
        try {
            if (fast_) {
                threads_.reserve(n_workers_);
                for (size_t i = 0; i < n_workers_; ++i) threads_.emplace_back([this, i] { worker(i, -1); });
            } else {
                threads_.reserve(kModules * n_workers_);
                for (size_t e = 0; e < kModules; ++e)
                    for (size_t i = 0; i < n_workers_; ++i)
                        threads_.emplace_back([this, e, i] { worker(i, int(e)); });
            }
        } catch (...) {
            stop();
            throw;
        }
    }
    ~DeepSeek41EngramReader() {
        stop();
        if (env_flag("B70_DSV41_ENGRAM_CACHE_STATS", false)) {
            const auto s = cache_stats();
            std::fprintf(stderr, "[DeepSeek41] Engram cache bytes=%zu hits=%llu misses=%llu evictions=%llu\n",
                         s.bytes_used, (unsigned long long)s.hits, (unsigned long long)s.misses,
                         (unsigned long long)s.evictions);
        }
    }

    unsigned direct_depth() const noexcept {
#ifdef B70_DSV41_HAS_URING
        return direct_ ? direct_->depth() : 0;
#else
        return 0;
#endif
    }
    bool fast_mode() const noexcept { return fast_; }
    // True: only consume_or_read_raw() works. False (not requested, legacy reader or not MXFP8): only consume_or_read().
    bool raw_out() const noexcept { return raw_out_; }
    size_t workers() const noexcept { return n_workers_; }
    size_t thread_count() const noexcept { return threads_.size(); }
    // Per unique worker lookup, including prefetches. bytes_used is allocated
    // cache storage. All fields are zero when disabled.
    CacheStats cache_stats() const { return cache_ ? cache_->stats() : CacheStats{}; }
    uint64_t prefetch_hits() {
        std::lock_guard lock(mu_);
        return prefetch_hits_;
    }
    uint64_t launches() {
        std::lock_guard lock(mu_);
        return launches_;
    }
    uint64_t prefix_waits() {
        std::lock_guard lock(mu_);
        return prefix_waits_;
    }

    // Fast mode: a request for exactly the rows still pending in this module (reading or read, not yet consumed,
    // invalidated or failed) keeps its generation instead of cancelling and reading them again.
    uint64_t start_prefetch(int module_idx, const int32_t* rows_flat, size_t n_pos) {
        auto& s = checked(module_idx, rows_flat, n_pos);
        const size_t count = n_pos * kCols;
        std::lock_guard guard(s.api);
        const bool same = fast_ && same_rows(s, rows_flat, count);
        std::unique_lock lock(mu_);
        if (same && s.gen && !s.failure && !s.cancel.load()) {
            ++prefetch_hits_;
            return s.gen;
        }
        return launch(s, rows_flat, count, lock);
    }

    // Wave-24F: both the linear verifier and the DDTree root start at commit_pos().
    // Only the caller touches history. launch copies the keys before waking readers.
    bool prefetch_draft(const EngramHistoryState& history, int32_t anchor, std::vector<int32_t>& rows) {
        if (!cache_ || !draft_prefetch_) return false;
        // Never wait behind a consume, lookahead or cancelled batch.
        static_assert(kModules == 2);
        std::unique_lock first(slots_[0].api, std::try_to_lock);
        std::unique_lock second(slots_[1].api, std::try_to_lock);
        if (!first || !second) return false;
        std::unique_lock lock(mu_);
        for (const auto& s : slots_)
            if (s.active || s.gen) return false;
        history.peek_batch(&anchor, nullptr, 1, rows);
        for (size_t e = 0; e < kModules; ++e) {
            auto& s = slots_[e];
            // If reset interrupted the second launch, the first still needs a drain.
            if (!launch(s, rows.data() + e * kCols, kCols, lock)) return e != 0;
            s.draft_epoch = s.epoch;
        }
        return true;
    }

private:
    void drain_draft(std::unique_lock<std::mutex>& lock) {
        const std::array epochs{slots_[0].draft_epoch, slots_[1].draft_epoch};
        for (size_t e = 0; e < kModules; ++e) {
            auto& s = slots_[e];
            s.idle.wait(lock, [&] { return !s.active || s.epoch != epochs[e]; });
        }
    }

public:
    // Keep the completed generations for fast carry into verification. Legacy
    // readers reuse the raw cache instead. Failed reads follow the usual retry path.
    void drain_draft() {
        std::unique_lock lock(mu_);
        drain_draft(lock);
    }

    void invalidate_pending() {
        std::unique_lock lock(mu_);
        ++cancel_epoch_;
        ++serial_;
        for (auto& s : slots_) {
            s.gen = 0;
            s.cancel = true;
            s.idle.notify_all();
        }
        // Reset drains draft I/O only. Ordinary rollback must still interrupt
        // a waiting consumer without blocking on unrelated reads.
        drain_draft(lock);
    }

    // Wait measures the consumer stall before FP32 expansion (legacy) or the gather (fast). A rollback
    // racing a waiting consumer aborts it before it can write partial output.
    void consume_or_read(uint64_t gen, int module_idx, const int32_t* rows_flat, size_t n_pos,
                         float* out_f32, uint64_t* out_wait_ns = nullptr) {
        if (raw_out_) throw std::logic_error("Engram reader holds raw rows");
        if (!out_f32) throw std::invalid_argument("null Engram output");
        consume(gen, module_idx, rows_flat, n_pos, out_wait_ns, [&](Slot& s, size_t count) {
            if (fast_) {
                const float* src = s.dequant.data();
                for (size_t i = 0; i < count; ++i)
                    std::memcpy(out_f32 + i * kWidth, src + s.indices[i] * kWidth, kWidth * sizeof(float));
            } else {
                with_decoder([&](auto decode) { expand(s, count, out_f32, decode); });
            }
        });
    }

    // The same rows as [n_pos, 24, 264] MXFP8 file bytes. Needs raw_out().
    void consume_or_read_raw(uint64_t gen, int module_idx, const int32_t* rows_flat, size_t n_pos,
                             uint8_t* out_raw, uint64_t* out_wait_ns = nullptr) {
        if (!raw_out_) throw std::logic_error("Engram reader holds decoded rows");
        if (!out_raw) throw std::invalid_argument("null Engram output");
        consume(gen, module_idx, rows_flat, n_pos, out_wait_ns, [&](Slot& s, size_t count) {
            const uint8_t* src = s.slab.data();
            for (size_t i = 0; i < count; ++i)
                std::memcpy(out_raw + i * kRowBytesMxfp8, src + s.indices[i] * kRowBytesMxfp8, kRowBytesMxfp8);
        });
    }

private:
    // Take the finished batch `gen` of these rows (or read them now), then gather(slot, rows) under the module's lock.
    template<class Gather>
    void consume(uint64_t gen, int module_idx, const int32_t* rows_flat, size_t n_pos, uint64_t* out_wait_ns,
                 Gather&& gather) {
        using Clock = std::chrono::steady_clock;
        auto& s = checked(module_idx, rows_flat, n_pos);
        const auto begin = Clock::now();
        std::lock_guard guard(s.api);
        const size_t count = n_pos * kCols;
        const bool same = same_rows(s, rows_flat, count);
        std::unique_lock lock(mu_);
        if (!gen || s.gen != gen || !same) {
            gen = launch(s, rows_flat, count, lock);
            if (!gen) throw std::runtime_error("Engram request invalidated");
        }
        if (s.active) {
            ++s.consumer_waiting;  // the shared pool serves this module first
            s.idle.wait(lock, [&] { return !s.active; });
            --s.consumer_waiting;
        }
        if (s.gen != gen) throw std::runtime_error("Engram request invalidated");
        s.gen = 0;
        if (s.failure) std::rethrow_exception(s.failure);
        lock.unlock();
        if (out_wait_ns)
            *out_wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
        gather(s, count);
    }

public:
    // Logical rows served per worker slice, including cache hits and carried rows.
    std::vector<size_t> read_counts(int module_idx) {
        if (unsigned(module_idx) >= kModules) throw std::invalid_argument("invalid Engram module");
        std::lock_guard lock(mu_);
        const auto& s = slots_[module_idx];
        if (s.active) throw std::logic_error("Engram reads still pending");
        return s.reads;
    }
};

// Borrow the graph's reader only for the duration of the draft, including
// unwinding after a partial enqueue. Cacheless lookup-only readers have no work.
class DraftPrefetch {
    DeepSeek41EngramReader* owner_ = nullptr;
public:
    DraftPrefetch() = default;
    DraftPrefetch(const DraftPrefetch&) = delete;
    DraftPrefetch& operator=(const DraftPrefetch&) = delete;

    template<class Reader>
    bool start(Reader& reader, const EngramHistoryState& history, int32_t anchor, std::vector<int32_t>& rows) {
        if (owner_) return false;
        if constexpr (requires { reader.prefetch_draft(history, anchor, rows); }) {
            owner_ = &reader;
            if (reader.prefetch_draft(history, anchor, rows)) return true;
            owner_ = nullptr;
        }
        return false;
    }

    ~DraftPrefetch() { if (owner_) owner_->drain_draft(); }
};

} // namespace b70::dsv41_engram

#ifdef B70_DSV41_HAS_URING
#undef B70_DSV41_HAS_URING
#endif
