#pragma once

#if __has_include("platform.hpp")
#include "platform.hpp"
#else
#include "../../include/runtime/platform.hpp"
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdint>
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
    Header(const MappedFile& file, unsigned split) : file_(file) {
        if (get<uint32_t>() != 0x46554747 || get<uint32_t>() != 3 ||
            get<uint64_t>() != (split == 0 ? 0u : 1u))
            throw std::runtime_error("expected DeepSeek41 split GGUF v3");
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
        expect("split.no", split);
        expect("split.count", 6);
        expect("split.tensors.count", 1043);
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
    uint64_t table_offset() {
        if (str() != "per_layer_token_embd.weight" || get<uint32_t>() != 2 ||
            get<uint64_t>() != kWidth || get<uint64_t>() != kRows || get<uint32_t>() != 13)
            throw std::runtime_error("wrong Engram tensor descriptor");
        const auto offset = get<uint64_t>();
        const auto align = kv_.contains("general.alignment") ? number("general.alignment") : 32;
        if (!align || (align & (align - 1)) || offset % align)
            throw std::runtime_error("invalid GGUF alignment");
        take((0 - pos_) & (align - 1));
        if (offset > file_.size - pos_ || kRows * kRowBytes > file_.size - pos_ - offset)
            throw std::runtime_error("Engram Q5_K table outside shard 6");
        return pos_ + offset;
    }
};
} // namespace detail

inline EngramMetadata load_metadata(const std::filesystem::path& shard1) {
    MappedFile file(shard1.string());
    detail::Header h(file, 0);
    h.expect("deepseek41.block_count", 40);
    h.expect("deepseek41.embedding_length_per_layer_input", kWidth);
    h.expect("deepseek41.engram.vocab_size", kVocab);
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

    static EngramTable open(const std::filesystem::path& shard6) {
        auto f = std::make_shared<const MappedFile>(shard6.string(), true);
        return {f, detail::Header(*f, 5).table_offset()};
    }
};

struct EngramModel {
    EngramMetadata metadata;
    EngramTable table;

    static EngramModel open(const std::filesystem::path& shard1, std::filesystem::path shard6 = {}) {
        if (shard6.empty()) {
            auto name = shard1.filename().string();
            const auto at = name.rfind("-00001-of-");
            if (at == std::string::npos) throw std::invalid_argument("supply explicit shard 6 path");
            shard6 = shard1.parent_path() / name.replace(at + 1, 5, "00006");
        }
        return {load_metadata(shard1), EngramTable::open(shard6)};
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
    }
    void reset() noexcept { history_.clear(); }
    bool valid(size_t pos) const { return history_.at(pos) >= 0; }

    // Restore a matched text prefix without hashing Engram rows that will not
    // be gathered. Keep the full mapped history for the existing rewind API.
    void restore_text_prefix(const int32_t* token_ids, size_t n) {
        if (n && !token_ids) throw std::invalid_argument("null Engram tokens");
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
            for (size_t e = 0; e < kModules; ++e) {
                uint64_t rolling = t[0] * p_.mult[4 * e];
                for (size_t s = 1; s < 4; ++s) {
                    rolling ^= t[s] * p_.mult[4 * e + s];
                    for (size_t h = 0; h < 8; ++h) {
                        const size_t k = e * kCols + (s - 1) * 8 + h;
                        out_rows[i * kModules * kCols + k] = int32_t(p_.offsets[k] + rolling % p_.primes[k]);
                    }
                }
            }
        }
    }
};

// GGML ggml-quants.c::dequantize_row_q5_K and get_scale_min_k4 (7d7f0287530b).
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

namespace detail {
// launch() numbers unique rows in order of first appearance. A repeated
// index therefore always names an already expanded destination in this batch.
template<class Index>
inline void expand_duplicate_q5_k_rows(const uint8_t* slab, const size_t* indices, size_t count,
                                       float* out_f32, Index* first_dst) {
    size_t seen_unique = 0;
    for (size_t i = 0; i < count; ++i) {
        const size_t u = indices[i];
        float* dst = out_f32 + i * kWidth;
        if (u == seen_unique) {
            first_dst[u] = Index(i);
            ++seen_unique;
            q5_k_dequant_row(slab + u * kRowBytes, dst);
        } else {
            std::memcpy(dst, out_f32 + size_t(first_dst[u]) * kWidth, kWidth * sizeof(float));
        }
    }
}
} // namespace detail

// One reusable slab per module, four persistent readers per slab. The input
// is one module's compact [n_text,24] slice, containing global row numbers.
// Generation zero requests a synchronous read. A miss always reads the
// caller's rows again, never the contents of a superseded request.
class DeepSeek41EngramReader {
public:
    static constexpr size_t kMaxPositions = 4096;
    static constexpr size_t kWorkers = 4;

private:
    struct Slot {
        std::mutex api;  // serialize producers and consumers of this slab only
        std::condition_variable work, idle;
        std::vector<int32_t> rows, unique;
        std::vector<size_t> indices;
        PageAlignedBuffer<uint8_t> slab;
        uint64_t epoch = 0;  // worker launch serial, distinct from the valid generation
        uint64_t gen = 0;
        size_t active = 0;
        std::atomic<bool> cancel{false};
        std::exception_ptr failure;
        std::array<size_t, kWorkers> reads{};
    };
    EngramTable table_;
    Slot slots_[kModules];
    std::mutex mu_;
    uint64_t serial_ = 0;
    uint64_t cancel_epoch_ = 0;
    bool stopping_ = false;
    std::vector<std::thread> threads_;

    void worker(Slot& s, size_t id) {
        uint64_t seen = 0;
        std::unique_lock lock(mu_);
        for (;;) {
            s.work.wait(lock, [&] { return stopping_ || s.epoch != seen; });
            if (stopping_) return;
            seen = s.epoch;
            lock.unlock();
            size_t done = 0;
            try {
                for (size_t j = id; j < s.unique.size() && !s.cancel.load(); j += kWorkers) {
                    const uint64_t off = table_.table_base_off + uint64_t(s.unique[j]) * kRowBytes;
                    table_.file->read_at(s.slab.data() + j * kRowBytes, kRowBytes, off);
                    ++done;
                }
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
            }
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

    // Requires s.api and mu_. No vector or slab may move until every reader
    // from the previous epoch has acknowledged completion (even on failure).
    uint64_t launch(Slot& s, const int32_t* rows, size_t count, std::unique_lock<std::mutex>& lock) {
        s.gen = 0;
        s.cancel = true;
        s.idle.wait(lock, [&] { return !s.active; });
        const uint64_t epoch0 = cancel_epoch_;
        lock.unlock();
        s.rows.assign(rows, rows + count);
        s.indices.resize(count);
        s.unique.clear();
        std::unordered_map<int32_t, size_t> lookup;
        lookup.reserve(count);
        for (size_t i = 0; i < count; ++i) {
            auto [it, fresh] = lookup.emplace(rows[i], s.unique.size());
            if (fresh) s.unique.push_back(rows[i]);
            s.indices[i] = it->second;
        }
        const size_t bytes = s.unique.size() * kRowBytes;
        if (bytes > s.slab.count) s.slab.resize(bytes);
        lock.lock();
        if (stopping_ || cancel_epoch_ != epoch0) {
            s.gen = 0;
            s.cancel = true;
            return 0;
        }
        s.failure = nullptr;
        s.cancel = false;
        s.gen = ++serial_;
        ++s.epoch;
        s.active = kWorkers;
        s.work.notify_all();
        return s.gen;
    }

public:
    explicit DeepSeek41EngramReader(EngramTable table) : table_(std::move(table)) {
        if (!table_.file || table_.table_base_off > table_.file->size ||
            kRows * kRowBytes > table_.file->size - table_.table_base_off)
            throw std::invalid_argument("invalid Engram table extent");
        try {
            threads_.reserve(kModules * kWorkers);
            for (auto& s : slots_)
                for (size_t i = 0; i < kWorkers; ++i)
                    threads_.emplace_back([this, &s, i] { worker(s, i); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~DeepSeek41EngramReader() { stop(); }

    uint64_t start_prefetch(int module_idx, const int32_t* rows_flat, size_t n_pos) {
        auto& s = checked(module_idx, rows_flat, n_pos);
        std::lock_guard guard(s.api);
        std::unique_lock lock(mu_);
        return launch(s, rows_flat, n_pos * kCols, lock);
    }

    void invalidate_pending() {
        std::lock_guard lock(mu_);
        ++cancel_epoch_;
        ++serial_;
        for (auto& s : slots_) {
            s.gen = 0;
            s.cancel = true;
        }
    }

    // Wait measures the consumer stall before FP32 expansion. A rollback
    // racing a waiting consumer aborts it before it can write partial output.
    void consume_or_read(uint64_t gen, int module_idx, const int32_t* rows_flat, size_t n_pos,
                         float* out_f32, uint64_t* out_wait_ns = nullptr) {
        using Clock = std::chrono::steady_clock;
        if (!out_f32) throw std::invalid_argument("null Engram output");
        auto& s = checked(module_idx, rows_flat, n_pos);
        const auto begin = Clock::now();
        std::lock_guard guard(s.api);
        std::unique_lock lock(mu_);
        const size_t count = n_pos * kCols;
        if (!gen || s.gen != gen || s.rows.size() != count ||
            !std::equal(s.rows.begin(), s.rows.end(), rows_flat)) {
            gen = launch(s, rows_flat, count, lock);
            if (!gen) throw std::runtime_error("Engram request invalidated");
        }
        s.idle.wait(lock, [&] { return !s.active; });
        if (s.gen != gen) throw std::runtime_error("Engram request invalidated");
        s.gen = 0;
        if (s.failure) std::rethrow_exception(s.failure);
        lock.unlock();
        if (out_wait_ns)
            *out_wait_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count();
        if (s.unique.size() == count) {
            for (size_t i = 0; i < count; ++i)
                q5_k_dequant_row(s.slab.data() + i * kRowBytes, out_f32 + i * kWidth);
        } else if (count <= size_t(UINT16_MAX) + 1) {
            std::array<uint16_t, kMaxPositions * kCols> first_dst;
            detail::expand_duplicate_q5_k_rows(s.slab.data(), s.indices.data(), count, out_f32, first_dst.data());
        } else {
            // Up to 4096 * 24 rows. Reuse consumed indices for wide destinations:
            // u <= i and launch() rebuilds every index before the next consume.
            detail::expand_duplicate_q5_k_rows(s.slab.data(), s.indices.data(), count, out_f32, s.indices.data());
        }
    }

    // Per-worker successful preads in the most recently completed batch.
    std::array<size_t, kWorkers> read_counts(int module_idx) {
        if (unsigned(module_idx) >= kModules) throw std::invalid_argument("invalid Engram module");
        std::lock_guard lock(mu_);
        const auto& s = slots_[module_idx];
        if (s.active) throw std::logic_error("Engram reads still pending");
        return s.reads;
    }
};

} // namespace b70::dsv41_engram
