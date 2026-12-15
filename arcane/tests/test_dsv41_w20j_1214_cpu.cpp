// arcane/tests/test_dsv41_w20j_1214_cpu.cpp
//
// Wave-20J Track B (J3): DeepSeek-V4.1-Flash-1214 format readiness, host CPU only (no SYCL, no real checkpoint).
//
//   g++ -O2 -std=c++20 -pthread -ffp-contract=off -DB70_SHARED_HOST_ONLY -Wall -Wextra -Werror -I arcane/include/runtime arcane/tests/test_dsv41_w20j_1214_cpu.cpp -o /tmp/test_dsv41_w20j_1214_cpu
//   g++ -O1 -g -std=c++20 -pthread -ffp-contract=off -DB70_SHARED_HOST_ONLY -Wall -Wextra -Werror -I arcane/include/runtime -fsanitize=address,undefined -fno-omit-frame-pointer -fno-sanitize-recover=undefined -no-pie arcane/tests/test_dsv41_w20j_1214_cpu.cpp -o /tmp/test_dsv41_w20j_1214_cpu_asan
//
// Synthetic files are sparse (up to 162 GB logical Engram tables, ~8.5 GB logical DSpark file) and live under
// $TMPDIR (default /tmp); set TMPDIR to a filesystem with sparse-file support.
//
// (a) iq4_nl_dequant_row vs an independent ggml dequantize_row_iq4_nl mirror: every binary16 scale bit pattern
//     except NaN (signed zeros, subnormals, +/-inf), all 16 codes in both nibbles, 8 blocks, random rows.
// (a2, a3) Q4_K, Q2_K and Q3_K vs independent element-wise decoders and sparse shard reads.
// (b) 1214 Engram: synthetic 7-shard set, IQ4_NL table in shard 3 (split.no 2) behind another tensor, metadata
//     without engram.vocab_size / compressed_vocab_size. EngramModel::open(shard1) discovery, explicit override,
//     reader batches (unique, duplicate, >65536-row duplicate path, history-driven rows) bit-exact against the
//     mirror, and rejections (wrong type, truncated shard, wrong split.no, no table in any shard, split.count
//     disagreement, wrong present vocab size, bad file names). Also 1017-style 6-shard Q5_K discovery.
// (c) 1214 DSpark: synthetic 54-KV, 27 x BF16 dense+Markov file through DsparkHeader::parse_bytes (over a
//     mapping of the sparse file) and DsparkHeader::parse; 1017 57-KV Q8_0 compatibility; rejections.

#if !defined(SYCL_LANGUAGE_VERSION) && !defined(B70_SHARED_HOST_ONLY)
#define B70_SHARED_HOST_ONLY 1
#endif

#include "../src/models/deepseek41_engram.hpp"
#include "../src/models/deepseek41_weight_upload.hpp"
#include "../src/models/deepseek41_dspark_core.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

int g_checks = 0;
int g_failures = 0;

#define CHECK(cond, ...)                                                                \
    do {                                                                                \
        ++g_checks;                                                                     \
        if (!(cond)) {                                                                  \
            ++g_failures;                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s: ", __FILE__, __LINE__, #cond);        \
            std::fprintf(stderr, __VA_ARGS__);                                          \
            std::fputc('\n', stderr);                                                   \
        }                                                                               \
    } while (0)

namespace fs = std::filesystem;
namespace eg = b70::dsv41_engram;
namespace dk = b70::dsv41_dspark;

struct SplitMix64 {
    uint64_t s;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
};

// Rejects with an exception whose message contains `sub` (empty: any message).
// Prints the PASS line only when no check failed since `before`.
void section(int before, const char* line) {
    if (g_failures == before) std::printf("PASS %s\n", line);
    else std::printf("FAILED %s (%d failed checks)\n", line, g_failures - before);
}

template <class F> void must_reject(F call, const char* label, std::string_view sub = {}) {
    std::string what;
    bool rejected = false;
    try {
        call();
    } catch (const std::exception& e) {
        rejected = true;
        what = e.what();
    }
    CHECK(rejected && (sub.empty() || what.find(sub) != std::string::npos), "%s: rejected=%d what='%s'", label,
          int(rejected), what.c_str());
}

struct TempDir {
    fs::path dir;
    TempDir() {
        auto path = (fs::temp_directory_path() / "dsv41-w20j-XXXXXX").string();
        if (!::mkdtemp(path.data())) throw std::runtime_error("mkdtemp");
        dir = path;
    }
    TempDir(const TempDir&) = delete;
    TempDir& operator=(const TempDir&) = delete;
    TempDir(TempDir&& other) noexcept : dir(std::move(other.dir)) { other.dir.clear(); }
    TempDir& operator=(TempDir&& other) noexcept {
        if (this != &other) {
            if (!dir.empty()) {
                std::error_code ec;
                fs::remove_all(dir, ec);
            }
            dir = std::move(other.dir);
            other.dir.clear();
        }
        return *this;
    }
    ~TempDir() {
        if (!dir.empty()) {
            std::error_code ec;
            fs::remove_all(dir, ec);
        }
    }
};

// =====================================================================================================================
// (a) IQ4_NL row decoder
// =====================================================================================================================
// ggml-common.h kvalues_iq4nl, copied independently of the header under test.
constexpr int8_t kRefIq4Nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

// Arithmetic binary16 decode (no bit tricks). NaN is excluded by the callers.
float ref_half(uint16_t h) {
    const unsigned e = (h >> 10) & 31, f = h & 1023;
    float v;
    if (e == 31) v = std::numeric_limits<float>::infinity();
    else v = std::ldexp(float(f + (e ? 1024u : 0u)), e ? int(e) - 25 : -24);
    return (h & 0x8000) ? -v : v;
}
bool half_is_nan(uint16_t h) { return ((h >> 10) & 31) == 31 && (h & 1023); }

// dequantize_row_iq4_nl written element-major instead of block-major.
std::array<float, 256> ref_iq4_nl(const uint8_t* row) {
    std::array<float, 256> out;
    for (int i = 0; i < 256; ++i) {
        const int b = i / 32, w = i % 32;
        const uint8_t* blk = row + 18 * b;
        const float d = ref_half(uint16_t(blk[0] | (blk[1] << 8)));
        const uint8_t byte = blk[2 + w % 16];
        out[size_t(i)] = d * float(kRefIq4Nl[w < 16 ? byte & 15 : byte >> 4]);
    }
    return out;
}

bool same_bits(const float* a, const float* b, size_t n) { return std::memcmp(a, b, n * sizeof(float)) == 0; }

void test_iq4_nl_decoder() {
    int before = g_failures;
    // Every non-NaN scale bit pattern through the shared binary16 expansion.
    size_t halves = 0;
    bool halves_ok = true;
    for (uint32_t h = 0; h < 65536; ++h) {
        if (half_is_nan(uint16_t(h))) continue;
        const uint8_t p[2] = {uint8_t(h), uint8_t(h >> 8)};
        const float got = eg::half_value(p), want = ref_half(uint16_t(h));
        halves_ok = halves_ok && std::bit_cast<uint32_t>(got) == std::bit_cast<uint32_t>(want);
        ++halves;
    }
    CHECK(halves_ok && halves == 63490, "half_value vs arithmetic decode over %zu patterns", halves);

    static_assert(eg::engram_row_bytes(eg::kTypeIq4Nl) == 144 && eg::engram_row_bytes(eg::kTypeQ5K) == 176 &&
                  eg::engram_row_bytes(eg::kTypeQ4K) == 144 && eg::engram_row_bytes(14) == 0 && eg::kRowBytes == 176);

    // All 16 codes in both nibbles of every block, under special scales.
    const uint16_t scales[] = {0x0000, 0x8000, 0x0001, 0x8001, 0x03FF, 0x83FF, 0x0400, 0x3C00,
                               0xBC00, 0x7BFF, 0xFBFF, 0x7C00, 0xFC00, 0x1234, 0x2E66, 0xB555};
    size_t rows = 0;
    for (size_t first = 0; first < std::size(scales); ++first) {
        std::array<uint8_t, 144> row{};
        for (int b = 0; b < 8; ++b) {
            const uint16_t d = scales[(first + size_t(b)) % std::size(scales)];
            row[size_t(18 * b)] = uint8_t(d);
            row[size_t(18 * b + 1)] = uint8_t(d >> 8);
            for (int j = 0; j < 16; ++j) row[size_t(18 * b + 2 + j)] = uint8_t(((j + b) & 15) | ((15 - j) << 4));
        }
        std::array<float, 256> got;
        got.fill(NAN);
        eg::iq4_nl_dequant_row(row.data(), got.data());
        const auto want = ref_iq4_nl(row.data());
        CHECK(same_bits(got.data(), want.data(), 256), "special-scale row %zu", first);
        std::array<float, 256> via{};
        eg::engram_dequant_row(eg::kTypeIq4Nl, row.data(), via.data());
        CHECK(same_bits(via.data(), want.data(), 256), "dispatch row %zu", first);
        ++rows;
    }
    // Every code value appears with the scale 1.0.
    {
        std::array<uint8_t, 144> row{};
        row[0] = 0x00;
        row[1] = 0x3C;
        for (int j = 0; j < 16; ++j) row[size_t(2 + j)] = uint8_t(j | ((15 - j) << 4));
        std::array<float, 256> got{};
        eg::iq4_nl_dequant_row(row.data(), got.data());
        bool table = true;
        for (int j = 0; j < 16; ++j)
            table = table && got[size_t(j)] == float(kRefIq4Nl[j]) && got[size_t(16 + j)] == float(kRefIq4Nl[15 - j]);
        CHECK(table, "unit-scale code table");
    }
    SplitMix64 rng{0x1214};
    bool random_ok = true;
    for (int t = 0; t < 4096; ++t) {
        std::array<uint8_t, 144> row;
        for (auto& v : row) v = uint8_t(rng.next());
        for (int b = 0; b < 8; ++b)
            if (half_is_nan(uint16_t(row[size_t(18 * b)] | (row[size_t(18 * b + 1)] << 8)))) row[size_t(18 * b + 1)] ^= 0x7C;
        std::array<float, 256> got;
        eg::iq4_nl_dequant_row(row.data(), got.data());
        const auto want = ref_iq4_nl(row.data());
        random_ok = random_ok && same_bits(got.data(), want.data(), 256);
        ++rows;
    }
    CHECK(random_ok, "random IQ4_NL rows");
    must_reject([] { float o[256]; uint8_t r[210]{}; eg::engram_dequant_row(14, r, o); },
                "unsupported Q6_K Engram row dispatch");

    // Duplicate expansion helper: same bits as per-row decode, first destinations out of order.
    constexpr size_t kUnique = 24, kCount = 6 * 24;
    std::vector<uint8_t> slab(kUnique * 144);
    for (auto& v : slab) v = uint8_t(rng.next());
    for (size_t u = 0; u < kUnique; ++u) slab[u * 144 + 1] = 0x29;   // finite scales for block 0
    std::vector<size_t> indices(kCount);
    size_t next = 0;
    for (size_t i = 0; i < kCount; ++i) indices[i] = (i % 3 == 0 && next < kUnique) ? next++ : (i * 7) % std::max<size_t>(next, 1);
    std::vector<float> direct(kCount * 256), dedup(kCount * 256, NAN);
    for (size_t i = 0; i < kCount; ++i) eg::iq4_nl_dequant_row(slab.data() + indices[i] * 144, direct.data() + i * 256);
    std::array<uint16_t, kCount> first_dst{};
    eg::detail::expand_duplicate_iq4_nl_rows(slab.data(), indices.data(), kCount, dedup.data(), first_dst.data());
    CHECK(same_bits(direct.data(), dedup.data(), direct.size()), "IQ4_NL duplicate expansion parity");
    const std::string line = "(a) IQ4_NL decoder: " + std::to_string(halves) + " binary16 scales, " +
                             std::to_string(rows) + " rows (16 codes x both nibbles, signed zero, subnormal, inf, "
                             "random), duplicate expansion parity";
    section(before, line.c_str());
}

// =====================================================================================================================
// (b) 1214 Engram split set
// =====================================================================================================================
enum : uint32_t { U32 = 4, I32 = 5, F32 = 6, BOOL = 7, STR = 8, ARR = 9, U64 = 10 };

struct Bytes {
    std::vector<uint8_t> b;
    template <class T> void put(T v) {
        const auto* p = reinterpret_cast<const uint8_t*>(&v);
        b.insert(b.end(), p, p + sizeof(T));
    }
    void str(std::string_view s) {
        put<uint64_t>(s.size());
        b.insert(b.end(), s.begin(), s.end());
    }
    void kv_u32(std::string_view k, uint32_t v) { str(k); put(U32); put(v); }
    void kv_str(std::string_view k, std::string_view v) { str(k); put(STR); str(v); }
    void kv_bool(std::string_view k, bool v) { str(k); put(BOOL); put<uint8_t>(v); }
    void kv_f32(std::string_view k, float v) { str(k); put(F32); put(v); }
    template <class T> void kv_arr(std::string_view k, uint32_t et, const std::vector<T>& a) {
        str(k);
        put(ARR);
        put(et);
        put<uint64_t>(a.size());
        const auto* p = reinterpret_cast<const uint8_t*>(a.data());
        b.insert(b.end(), p, p + a.size() * sizeof(T));
    }
    void kv_str_arr(std::string_view k, uint64_t n) {
        str(k);
        put(ARR);
        put(STR);
        put<uint64_t>(n);
        for (uint64_t i = 0; i < n; ++i) str("");
    }
    void tensor(std::string_view name, std::vector<uint64_t> ne, uint32_t type, uint64_t offset) {
        str(name);
        put<uint32_t>(uint32_t(ne.size()));
        for (uint64_t d : ne) put(d);
        put(type);
        put(offset);
    }
    void pad(uint64_t align) { b.resize((b.size() + align - 1) / align * align, 0); }
};

void write_file(const fs::path& p, const std::vector<uint8_t>& b) {
    std::ofstream f(p, std::ios::binary | std::ios::trunc);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.write(reinterpret_cast<const char*>(b.data()), std::streamsize(b.size()));
}

eg::EngramMetadata synthetic_metadata(SplitMix64& rng) {
    eg::EngramMetadata p;
    p.layers = {1, 14};
    p.pad_token_id = 2;
    p.token_map.resize(eg::kRaw);
    for (uint32_t t = 0; t < eg::kRaw; ++t)
        p.token_map[t] = int32_t(t < eg::kCompressed ? t : uint32_t(rng.next() % eg::kCompressed));
    const uint64_t bound = (uint64_t(INT64_MAX) / eg::kCompressed) / 2;
    for (auto& m : p.mult) m = (rng.next() % bound) * 2 + 1;
    auto prime = [](uint64_t n) {
        for (uint64_t d = 3; d * d <= n; d += 2)
            if (n % d == 0) return false;
        return true;
    };
    uint64_t next = eg::kVocab + 1, sum = 0;
    for (size_t i = 0; i < p.primes.size(); ++i) {
        while (!prime(next)) next += 2;
        p.primes[i] = next;
        p.offsets[i] = sum;
        sum += next;
        next += 2;
    }
    p.validate();
    return p;
}

struct ShardOpts {
    unsigned split_no = 0, split_count = 7;
    bool metadata = false;                // KV metadata (split 0)
    bool with_sizes = false;              // write engram.vocab_size / compressed_vocab_size
    uint32_t vocab_size = eg::kVocab;     // value written when with_sizes
    int engram_type = -1;                 // -1: no Engram tensor
    uint64_t engram_rows = eg::kRows;
    uint32_t align = 32;
    int dummies_before = 1, dummies_after = 0;
};

// Writes one shard. Returns the absolute file offset of Engram row 0 (0 when the shard has no table).
uint64_t write_shard(const fs::path& path, const ShardOpts& o, const eg::EngramMetadata* md) {
    Bytes h;
    const int n_dummies = o.dummies_before + o.dummies_after;
    const uint64_t n_tensors = uint64_t(n_dummies + (o.engram_type >= 0 ? 1 : 0));
    h.put<uint32_t>(0x46554747);
    h.put<uint32_t>(3);
    h.put<uint64_t>(n_tensors);
    Bytes kv;
    uint64_t n_kv = 0;
    auto count = [&](auto&& fn) { fn(); ++n_kv; };
    if (o.metadata) count([&] { kv.kv_str("general.architecture", "deepseek41"); });
    count([&] { kv.kv_u32("split.no", o.split_no); });
    count([&] { kv.kv_u32("split.count", o.split_count); });
    count([&] { kv.kv_u32("split.tensors.count", 1043); });
    if (o.align != 32) count([&] { kv.kv_u32("general.alignment", o.align); });
    if (o.metadata) {
        count([&] { kv.kv_u32("deepseek41.block_count", 40); });
        count([&] { kv.kv_u32("deepseek41.embedding_length_per_layer_input", 256); });
        if (o.with_sizes) {
            count([&] { kv.kv_u32("deepseek41.engram.vocab_size", o.vocab_size); });
            count([&] { kv.kv_u32("deepseek41.engram.compressed_vocab_size", eg::kCompressed); });
        }
        count([&] { kv.kv_u32("deepseek41.engram.pad_token_id", md->pad_token_id); });
        count([&] { kv.kv_u32("deepseek41.ple.ngram_size", 4); });
        count([&] { kv.kv_u32("deepseek41.ple.heads_per_ngram", 8); });
        count([&] { kv.kv_arr("deepseek41.ple.layers", U32, std::vector<uint32_t>(md->layers.begin(), md->layers.end())); });
        count([&] { kv.kv_arr("deepseek41.ple.layer_multipliers", U64, std::vector<uint64_t>(md->mult.begin(), md->mult.end())); });
        count([&] { kv.kv_arr("deepseek41.ple.head_vocab_sizes", U64, std::vector<uint64_t>(md->primes.begin(), md->primes.end())); });
        count([&] { kv.kv_arr("deepseek41.ple.head_offsets", U64, std::vector<uint64_t>(md->offsets.begin(), md->offsets.end())); });
        count([&] { kv.kv_arr("deepseek41.engram.token_map", I32, md->token_map); });
        std::vector<float> clamp(40);
        for (size_t i = 0; i < clamp.size(); ++i) clamp[i] = 7.0f + float(i) / 8.0f;
        count([&] { kv.kv_arr("deepseek41.swiglu_clamp_exp", F32, clamp); });
    }
    h.put<uint64_t>(n_kv);
    h.b.insert(h.b.end(), kv.b.begin(), kv.b.end());

    // Dummy F32 [8] tensors occupy one alignment unit each; the Engram tensor follows the leading ones.
    const uint64_t unit = std::max<uint64_t>(o.align, 32);
    uint64_t rel = 0, engram_rel = 0;
    for (int i = 0; i < o.dummies_before; ++i, rel += unit)
        h.tensor("blk." + std::to_string(o.split_no) + ".dummy" + std::to_string(i) + ".weight", {8}, 0, rel);
    if (o.engram_type >= 0) {
        // The unsupported Q6_K fixture must still have a valid physical extent.
        const size_t rb = o.engram_type == 14 ? 210 : eg::engram_row_bytes(uint32_t(o.engram_type));
        engram_rel = rel;
        h.tensor("per_layer_token_embd.weight", {256, o.engram_rows}, uint32_t(o.engram_type), rel);
        rel += (o.engram_rows * rb + unit - 1) / unit * unit;
    }
    for (int i = 0; i < o.dummies_after; ++i, rel += unit)
        h.tensor("blk." + std::to_string(o.split_no) + ".tail" + std::to_string(i) + ".weight", {8}, 0, rel);
    h.pad(o.align);
    const uint64_t data_start = h.b.size();
    write_file(path, h.b);
    fs::resize_file(path, data_start + std::max<uint64_t>(rel, 32));
    return o.engram_type >= 0 ? data_start + engram_rel : 0;
}

void put_row(const fs::path& path, uint64_t base, uint64_t row, const std::vector<uint8_t>& bytes) {
    std::fstream f(path, std::ios::in | std::ios::out | std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f.seekp(std::streamoff(base + row * bytes.size()));
    f.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
}

fs::path shard_path(const fs::path& dir, unsigned k, unsigned n, std::string_view stem = "DeepSeek-V4.1-Flash-1214-IQ2_XXS") {
    char buf[32];
    std::snprintf(buf, sizeof buf, "-%05u-of-%05u.gguf", k, n);
    return dir / (std::string(stem) + buf);
}

struct Set {
    fs::path dir;
    unsigned n = 7, table_shard = 3;
    uint64_t base = 0;
};

// The 1214 layout: metadata in shard 1 (with one tensor of its own), IQ4_NL table in shard 3 behind a dummy tensor
// and followed by one, alignment 64, every other shard holding two ordinary tensors.
Set write_1214_set(const fs::path& dir, const eg::EngramMetadata& md, unsigned table_shard = 3,
                   int engram_type = int(eg::kTypeIq4Nl), unsigned table_split_no = ~0u) {
    Set s{dir, 7, table_shard, 0};
    for (unsigned k = 1; k <= s.n; ++k) {
        ShardOpts o;
        o.split_no = k - 1;
        o.split_count = s.n;
        o.metadata = k == 1;
        o.dummies_before = 1;
        o.dummies_after = 1;
        if (k == table_shard) {
            o.engram_type = engram_type;
            o.align = 64;
            if (table_split_no != ~0u) o.split_no = table_split_no;
        }
        const uint64_t base = write_shard(shard_path(dir, k, s.n), o, &md);
        if (k == table_shard) s.base = base;
    }
    return s;
}

struct RefTable {
    fs::path path;
    uint64_t base;
    std::map<int32_t, std::vector<uint8_t>> rows;   // written rows; all others read as zeros
    std::array<float, 256> decode(int32_t row) const {
        const auto it = rows.find(row);
        const std::vector<uint8_t> zero(144, 0);
        return ref_iq4_nl(it == rows.end() ? zero.data() : it->second.data());
    }
};

void check_batch(eg::DeepSeek41EngramReader& reader, const RefTable& ref, uint64_t gen, int module,
                 const std::vector<int32_t>& rows, const char* label) {
    std::vector<float> out(rows.size() * 256, NAN);
    reader.consume_or_read(gen, module, rows.data(), rows.size() / eg::kCols, out.data());
    const auto counts = reader.read_counts(module);
    const std::set<int32_t> unique(rows.begin(), rows.end());
    CHECK(std::accumulate(counts.begin(), counts.end(), size_t{0}) == unique.size(), "%s: pread dedup", label);
    bool ok = true, parity = true;
    std::map<int32_t, size_t> first;
    for (size_t i = 0; i < rows.size(); ++i) {
        const auto want = ref.decode(rows[i]);
        ok = ok && same_bits(want.data(), out.data() + i * 256, 256);
        const auto [it, fresh] = first.emplace(rows[i], i);
        if (!fresh) parity = parity && same_bits(out.data() + it->second * 256, out.data() + i * 256, 256);
    }
    CHECK(ok, "%s: rows bit-exact vs ggml IQ4_NL mirror", label);
    CHECK(parity, "%s: duplicate rows equal their first expansion", label);
}

void test_engram_1214() {
    int before = g_failures;
    SplitMix64 rng{0x20261214};
    const auto md = synthetic_metadata(rng);
    TempDir tmp;
    const Set set = write_1214_set(tmp.dir, md);
    const fs::path shard1 = shard_path(tmp.dir, 1, 7), shard3 = shard_path(tmp.dir, 3, 7);

    RefTable ref{shard3, set.base, {}};
    std::vector<int32_t> written = {0, 1, 2, 23, 47, 1000, 384006167, 384006168, 768022848, 768022849};
    for (int i = 0; i < 40; ++i) written.push_back(int32_t(rng.next() % eg::kRows));
    for (int32_t row : written) {
        std::vector<uint8_t> b(144);
        for (auto& v : b) v = uint8_t(rng.next());
        for (int k = 0; k < 8; ++k) b[size_t(18 * k + 1)] = uint8_t((b[size_t(18 * k + 1)] & 0x83) | 0x28);  // finite
        if (row == 1) b[1] = 0x80, b[0] = 0;          // -0 scale in block 0
        if (row == 2) b[1] = 0x00, b[0] = 0x07;       // subnormal scale in block 0
        put_row(shard3, set.base, uint64_t(row), b);
        ref.rows[row] = b;
    }
    CHECK(fs::file_size(shard3) >= set.base + eg::kRows * 144, "sparse IQ4_NL table extent");

    // Metadata without the two vocabulary sizes; clamps still load.
    const auto loaded = eg::load_metadata(shard1);
    CHECK(loaded.token_map == md.token_map && loaded.mult == md.mult && loaded.primes == md.primes &&
              loaded.offsets == md.offsets && loaded.layers == md.layers && loaded.pad_token_id == 2,
          "1214 metadata round trip");
    const auto clamps = eg::load_swiglu_clamp_limits(shard1, 40);
    CHECK(clamps.exp_from_file && !clamps.shexp_from_file && clamps.exp[39] == 7.0f + 39.0f / 8.0f &&
              clamps.shexp == clamps.exp, "1214 SwiGLU clamps");

    auto model = eg::EngramModel::open(shard1);
    CHECK(model.table.tensor_type == eg::kTypeIq4Nl && model.table.row_bytes == 144 &&
              model.table.table_base_off == set.base && model.table.file &&
              fs::path(model.table.file->path).filename() == shard3.filename(),
          "auto-discovered IQ4_NL table in shard 3 of 7 (base %llu want %llu)",
          (unsigned long long)model.table.table_base_off, (unsigned long long)set.base);
    auto explicit_model = eg::EngramModel::open(shard1, shard3);
    CHECK(explicit_model.table.table_base_off == set.base && explicit_model.table.tensor_type == eg::kTypeIq4Nl,
          "explicit shard override");
    CHECK(eg::EngramTable::open(shard3, 2).table_base_off == set.base, "EngramTable::open with split.no 2");
    must_reject([&] { eg::EngramTable::open(shard3, 5); }, "EngramTable::open with the 1017 split.no", "split.no");
    must_reject([&] { eg::EngramTable::open(shard_path(tmp.dir, 4, 7)); }, "table open on a shard without it",
                "per_layer_token_embd");

    {
        eg::DeepSeek41EngramReader reader(model.table);
        // Unique rows (all written rows, padded to whole positions).
        std::vector<int32_t> uniq(written.begin(), written.end());
        while (uniq.size() % eg::kCols) uniq.push_back(int32_t(5000 + uniq.size()));
        check_batch(reader, ref, reader.start_prefetch(0, uniq.data(), uniq.size() / eg::kCols), 0, uniq, "unique");
        // Duplicates interleaved with first occurrences (first_dst[u] != u).
        std::vector<int32_t> dup(6 * eg::kCols);
        for (size_t i = 0; i < dup.size(); ++i) dup[i] = written[(i / 2 + (i % 3)) % written.size()];
        check_batch(reader, ref, reader.start_prefetch(1, dup.data(), 6), 1, dup, "duplicate");
        check_batch(reader, ref, 0, 1, dup, "duplicate synchronous");
        // A stale ticket after invalidation rereads the caller's rows.
        const auto stale = reader.start_prefetch(0, uniq.data(), uniq.size() / eg::kCols);
        reader.invalidate_pending();
        std::rotate(dup.begin(), dup.begin() + 5, dup.end());
        check_batch(reader, ref, stale, 0, dup, "stale ticket");
        // Wide duplicate path: first destination of row 1 lies past the uint16_t range.
        constexpr size_t late = size_t(UINT16_MAX) + 1;
        std::vector<int32_t> wide((late / eg::kCols + 1) * eg::kCols, 0);
        wide[late] = wide[late + 1] = 1;
        wide[3] = 768022849;
        check_batch(reader, ref, reader.start_prefetch(1, wide.data(), wide.size() / eg::kCols), 1, wide, "wide");
        // History-driven rows: hash a token sequence and gather both modules.
        eg::EngramHistoryState hist(model.metadata);
        const std::vector<int32_t> tokens = {0, 1, 2, 100, 99091, 99092, 129279, 7, 7, 7, 42, 5};
        std::vector<int32_t> hashed;
        hist.push_batch(tokens.data(), nullptr, tokens.size(), hashed);
        for (int e = 0; e < 2; ++e) {
            std::vector<int32_t> mod;
            for (size_t i = 0; i < tokens.size(); ++i)
                mod.insert(mod.end(), hashed.begin() + long(i * 48 + size_t(e) * 24),
                           hashed.begin() + long(i * 48 + size_t(e) * 24 + 24));
            check_batch(reader, ref, reader.start_prefetch(e, mod.data(), tokens.size()), e, mod, "history rows");
        }
    }
    section(before, "(b) 1214 7-shard IQ4_NL Engram: metadata without vocab sizes, shard-3 discovery, override, "
              "unique/duplicate/wide/stale/history batches bit-exact");
    before = g_failures;

    // ---- rejections, one defect at a time on a fresh set.
    auto fresh = [&](auto mutate) {
        TempDir d;
        Set s = write_1214_set(d.dir, md);
        mutate(d.dir, s);
        return d;
    };
    {
        TempDir d;
        write_1214_set(d.dir, md, 3, 14);   // unsupported Q6_K table
        must_reject([&] { eg::EngramModel::open(shard_path(d.dir, 1, 7)); }, "unsupported Q6_K Engram tensor", "descriptor");
    }
    {
        TempDir d;
        const Set s = write_1214_set(d.dir, md);
        fs::resize_file(shard_path(d.dir, 3, 7), s.base + eg::kRows * 144 - 1);
        must_reject([&] { eg::EngramModel::open(shard_path(d.dir, 1, 7)); }, "truncated shard 3", "outside");
    }
    {
        TempDir d;
        write_1214_set(d.dir, md, 3, int(eg::kTypeIq4Nl), 5);   // shard 3 claims split.no 5
        must_reject([&] { eg::EngramModel::open(shard_path(d.dir, 1, 7)); }, "wrong split.no in shard 3", "split.no");
    }
    {
        TempDir d;
        write_1214_set(d.dir, md, 99);   // no shard holds the table
        must_reject([&] { eg::EngramModel::open(shard_path(d.dir, 1, 7)); }, "no Engram tensor in all 7 shards",
                    "no shard");
    }
    {
        auto d = fresh([&](const fs::path& dir, Set&) { fs::remove(shard_path(dir, 3, 7)); });
        must_reject([&] { eg::EngramModel::open(shard_path(d.dir, 1, 7)); }, "missing shard 3 file", "no shard");
    }
    {
        // Another shard missing does not hide the table.
        auto d = fresh([&](const fs::path& dir, Set&) { fs::remove(shard_path(dir, 7, 7)); });
        CHECK(eg::EngramModel::open(shard_path(d.dir, 1, 7)).table.tensor_type == eg::kTypeIq4Nl,
              "discovery with shard 7 absent");
    }
    {
        auto d = fresh([&](const fs::path& dir, Set&) {
            ShardOpts o;
            o.split_no = 6;
            o.split_count = 8;   // disagrees with the 7-shard name and shard 1
            write_shard(shard_path(dir, 7, 7), o, &md);
        });
        must_reject([&] { eg::EngramModel::open(shard_path(d.dir, 1, 7)); }, "split.count disagreement", "split.count");
    }
    {
        auto d = fresh([&](const fs::path& dir, Set&) {
            ShardOpts o;
            o.metadata = true;
            o.with_sizes = true;
            o.vocab_size = eg::kVocab + 2;
            write_shard(shard_path(dir, 1, 7), o, &md);
        });
        must_reject([&] { eg::load_metadata(shard_path(d.dir, 1, 7)); }, "present but wrong engram.vocab_size",
                    "vocab_size");
    }
    {
        auto d = fresh([&](const fs::path& dir, Set&) {
            ShardOpts o;
            o.metadata = true;
            o.with_sizes = true;
            write_shard(shard_path(dir, 1, 7), o, &md);
        });
        CHECK(eg::EngramModel::open(shard_path(d.dir, 1, 7)).table.table_base_off != 0, "present and correct sizes");
    }
    {
        auto d = fresh([&](const fs::path& dir, Set&) {
            fs::copy_file(shard_path(dir, 1, 7), dir / "metadata.gguf");
            fs::copy_file(shard_path(dir, 1, 7), shard_path(dir, 1, 99));
        });
        must_reject([&] { eg::EngramModel::open(d.dir / "metadata.gguf"); }, "non-split file name", "explicitly");
        must_reject([&] { eg::EngramModel::open(shard_path(d.dir, 1, 99)); }, "split count above 64", "explicitly");
    }
    {
        // Table moved to shard 4 with a wrong row count; shard 3 removed.
        TempDir d;
        const Set s = write_1214_set(d.dir, md);
        (void)s;
        ShardOpts o;
        o.split_no = 3;
        o.split_count = 7;
        o.engram_type = int(eg::kTypeIq4Nl);
        o.engram_rows = 16;   // wrong shape: descriptor rejected before any bounds check
        write_shard(shard_path(d.dir, 4, 7), o, &md);
        fs::remove(shard_path(d.dir, 3, 7));
        must_reject([&] { eg::EngramModel::open(shard_path(d.dir, 1, 7)); }, "short Engram shape", "descriptor");
    }
    {
        // Explicit override must agree with shard 1 split.count and its own file index when split-named.
        TempDir d;
        write_1214_set(d.dir, md);
        ShardOpts bad6;
        bad6.split_no = 5;
        bad6.split_count = 6;
        bad6.engram_type = int(eg::kTypeQ5K);
        const fs::path alt6 = d.dir / "Alt-00006-of-00006.gguf";
        write_shard(alt6, bad6, &md);
        must_reject([&] { eg::EngramModel::open(shard_path(d.dir, 1, 7), alt6); },
                    "override 6-shard vs 7-shard", "split.count");
        ShardOpts bad_idx;
        bad_idx.split_no = 5;
        bad_idx.split_count = 7;
        bad_idx.engram_type = int(eg::kTypeIq4Nl);
        const fs::path misnamed = shard_path(d.dir, 3, 7);
        write_shard(misnamed, bad_idx, &md);
        must_reject([&] { eg::EngramModel::open(shard_path(d.dir, 1, 7), misnamed); },
                    "override filename index mismatch", "split.no");
    }
    section(before, "(b) 1214 rejections: unsupported quant type, truncated shard, wrong split.no, no table, missing table shard, "
              "split.count disagreement, wrong present vocab size, bad names, wrong shape, override mismatch");
    before = g_failures;

    // ---- 1017 layout: six shards, Q5_K table alone in shard 6, metadata with both sizes and no tensors.
    {
        TempDir d;
        const unsigned n = 6;
        uint64_t base = 0;
        for (unsigned k = 1; k <= n; ++k) {
            ShardOpts o;
            o.split_no = k - 1;
            o.split_count = n;
            o.metadata = k == 1;
            o.with_sizes = k == 1;
            o.dummies_before = (k == 1 || k == n) ? 0 : 2;
            if (k == n) {
                o.engram_type = int(eg::kTypeQ5K);
                o.align = 128;
            }
            const auto b = write_shard(shard_path(d.dir, k, n, "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS"), o, &md);
            if (k == n) base = b;
        }
        std::vector<uint8_t> row(176);
        for (auto& v : row) v = uint8_t(rng.next());
        row[1] = 0x29;
        row[3] = 0x34;
        const auto p6 = shard_path(d.dir, n, n, "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS");
        put_row(p6, base, 12345, row);
        auto m = eg::EngramModel::open(shard_path(d.dir, 1, n, "DeepSeek-V4.1-Flash-1017-UD-IQ2_XXS"));
        CHECK(m.table.tensor_type == eg::kTypeQ5K && m.table.row_bytes == 176 && m.table.table_base_off == base,
              "1017 Q5_K table discovered in shard 6");
        eg::DeepSeek41EngramReader reader(m.table);
        std::vector<int32_t> rows(eg::kCols, 12345);
        rows[0] = 0;
        std::vector<float> out(rows.size() * 256);
        reader.consume_or_read(0, 0, rows.data(), 1, out.data());
        std::array<float, 256> want{}, zero_want{};
        eg::q5_k_dequant_row(row.data(), want.data());
        const std::vector<uint8_t> zeros(176, 0);
        eg::q5_k_dequant_row(zeros.data(), zero_want.data());
        bool ok = same_bits(out.data(), zero_want.data(), 256);
        for (size_t i = 1; i < rows.size(); ++i) ok = ok && same_bits(out.data() + i * 256, want.data(), 256);
        CHECK(ok, "1017 Q5_K reader rows");
    }
    section(before, "(b) 1017 6-shard Q5_K discovery and reader still exact");
}

// =====================================================================================================================
// (c) DSpark 1214 / 1017 headers
// =====================================================================================================================
struct DTensor {
    std::string name;
    std::vector<uint64_t> ne;
    uint32_t type;
};

std::vector<DTensor> dspark_tensors(uint32_t dense_type) {
    using namespace dk;
    const uint32_t D = dense_type;
    std::vector<DTensor> t;
    for (int b = 0; b < kStages; ++b) {
        const std::string p = "blk." + std::to_string(b) + ".";
        const uint64_t H = kHidden, F = kFfn, E = kExperts;
        t.push_back({p + "ffn_gate_exps.weight", {H, F, E}, kGgmlMxfp4});
        t.push_back({p + "ffn_up_exps.weight", {H, F, E}, kGgmlMxfp4});
        t.push_back({p + "ffn_down_exps.weight", {F, H, E}, kGgmlMxfp4});
        t.push_back({p + "attn_norm.weight", {H}, kGgmlF32});
        t.push_back({p + "attn_sinks.weight", {uint64_t(kHeads)}, kGgmlF32});
        t.push_back({p + "attn_q_a_norm.weight", {uint64_t(kQLora)}, kGgmlF32});
        t.push_back({p + "attn_kv_a_norm.weight", {uint64_t(kHeadDim)}, kGgmlF32});
        t.push_back({p + "hc_attn_fn.weight", {4 * H, 24}, kGgmlF32});
        t.push_back({p + "hc_attn_base.weight", {24}, kGgmlF32});
        t.push_back({p + "hc_attn_scale.weight", {3}, kGgmlF32});
        t.push_back({p + "hc_ffn_fn.weight", {4 * H, 24}, kGgmlF32});
        t.push_back({p + "hc_ffn_base.weight", {24}, kGgmlF32});
        t.push_back({p + "hc_ffn_scale.weight", {3}, kGgmlF32});
        t.push_back({p + "ffn_norm.weight", {H}, kGgmlF32});
        t.push_back({p + "ffn_gate_inp.weight", {H, E}, kGgmlF32});
        t.push_back({p + "exp_probs_b.bias", {E}, kGgmlF32});
        t.push_back({p + "attn_q_a.weight", {H, uint64_t(kQLora)}, D});
        t.push_back({p + "attn_q_b.weight", {uint64_t(kQLora), uint64_t(kQDim)}, D});
        t.push_back({p + "attn_kv.weight", {H, uint64_t(kHeadDim)}, D});
        t.push_back({p + "attn_output_a.weight", {uint64_t(kOGroupIn), uint64_t(kOCat)}, D});
        t.push_back({p + "attn_output_b.weight", {uint64_t(kOCat), H}, D});
        t.push_back({p + "ffn_gate_shexp.weight", {H, F}, D});
        t.push_back({p + "ffn_up_shexp.weight", {H, F}, D});
        t.push_back({p + "ffn_down_shexp.weight", {F, H}, D});
    }
    t.push_back({"fc.weight", {uint64_t(kTapWidth), uint64_t(kHidden)}, D});
    t.push_back({"markov_w1.weight", {uint64_t(kMarkovRank), uint64_t(kVocab)}, kGgmlBF16});
    t.push_back({"markov_w2.weight", {uint64_t(kMarkovRank), uint64_t(kVocab)}, kGgmlBF16});
    t.push_back({"conf_proj.weight", {uint64_t(kConfIn)}, kGgmlF32});
    t.push_back({"enc.output_norm.weight", {uint64_t(kHidden)}, kGgmlF32});
    t.push_back({"output_norm.weight", {uint64_t(kHidden)}, kGgmlF32});
    return t;
}

DTensor& find(std::vector<DTensor>& t, std::string_view name) {
    for (auto& x : t)
        if (x.name == name) return x;
    throw std::logic_error("test: no tensor " + std::string(name));
}

uint64_t tensor_bytes(const DTensor& t) {
    uint64_t be = 0, bb = 0;
    if (!dk::type_block(t.type, be, bb)) throw std::logic_error("test: type");
    uint64_t n = t.ne[0] / be * bb;
    for (size_t i = 1; i < t.ne.size(); ++i) n *= t.ne[i];
    return n;
}

// Writes header bytes and extends the file sparsely to cover every tensor. Returns the file path.
fs::path write_dspark(const fs::path& path, const std::vector<DTensor>& tensors, uint64_t n_kv) {
    Bytes h;
    h.put<uint32_t>(0x46554747);
    h.put<uint32_t>(3);
    h.put<uint64_t>(tensors.size());
    h.put<uint64_t>(n_kv);
    uint64_t kv = 0;
    auto count = [&](auto&& fn) { fn(); ++kv; };
    count([&] { h.kv_str("general.architecture", "dflash"); });
    count([&] { h.kv_u32("general.alignment", 32); });
    count([&] { h.kv_u32("dflash.block_count", dk::kStages); });
    count([&] { h.kv_u32("dflash.embedding_length", dk::kHidden); });
    count([&] { h.kv_u32("dflash.feed_forward_length", dk::kFfn); });
    count([&] { h.kv_u32("dflash.expert_count", dk::kExperts); });
    count([&] { h.kv_u32("dflash.expert_used_count", dk::kExpertsUsed); });
    count([&] { h.kv_u32("dflash.expert_feed_forward_length", dk::kFfn); });
    count([&] { h.kv_u32("dflash.expert_shared_count", 1); });
    count([&] { h.kv_u32("dflash.block_size", dk::kBlockSize); });
    count([&] { h.kv_u32("tokenizer.ggml.mask_token_id", dk::kMaskToken); });
    count([&] { h.kv_f32("dflash.expert_weights_scale", 1.5f); });
    count([&] { h.kv_bool("dflash.sample_from_anchor", true); });
    count([&] { h.kv_bool("dflash.has_confidence_head", true); });
    count([&] { h.kv_arr("dflash.target_layers", I32, std::vector<int32_t>{37, 38, 39}); });
    count([&] { h.kv_str_arr("tokenizer.ggml.tokens", dk::kVocab); });
    if (kv > n_kv) throw std::logic_error("test: too few KVs requested");
    for (uint64_t i = 0; kv < n_kv; ++i) count([&] { h.kv_str("general.filler." + std::to_string(i), "x"); });
    uint64_t rel = 0;
    for (const auto& t : tensors) {
        h.tensor(t.name, t.ne, t.type, rel);
        rel += (tensor_bytes(t) + 31) / 32 * 32;
    }
    h.pad(32);
    const uint64_t data_start = h.b.size();
    write_file(path, h.b);
    fs::resize_file(path, data_start + rel);
    return path;
}

dk::DsparkHeader parse_both(const fs::path& p) {
    b70::MappedFile f(p.string(), true);
    auto a = dk::DsparkHeader::parse_bytes(f.data, f.size, p);
    auto b = dk::DsparkHeader::parse(p);
    CHECK(a.data_start == b.data_start && a.tensors.size() == b.tensors.size() && a.n_kv == b.n_kv &&
              a.count_bf16 == b.count_bf16 && a.count_q8_0 == b.count_q8_0,
          "parse_bytes and parse agree on %s", p.filename().c_str());
    return a;
}

void test_dspark() {
    int before = g_failures;
    TempDir tmp;
    // 1214: 54 KVs, every dense projection BF16.
    {
        const auto p = write_dspark(tmp.dir / "DeepSeek-V4.1-Flash-1214-DSpark.gguf", dspark_tensors(dk::kGgmlBF16), 54);
        const auto h = parse_both(p);
        CHECK(h.n_kv == 54 && h.tensors.size() == 78 && h.count_mxfp4 == 9 && h.count_f32 == 42 &&
                  h.count_bf16 == 27 && h.count_q8_0 == 0, "1214 counts: kv %llu bf16 %d q8 %d",
              (unsigned long long)h.n_kv, h.count_bf16, h.count_q8_0);
        const auto& fc = h.tensor("fc.weight");
        const auto& woa = h.tensor("blk.2.attn_output_a.weight");
        CHECK(fc.type == dk::kGgmlBF16 && fc.row_bytes == 2u * dk::kTapWidth && fc.nbytes == fc.row_bytes * dk::kHidden,
              "1214 fc BF16 geometry");
        CHECK(woa.type == dk::kGgmlBF16 && woa.row_bytes == 2u * dk::kOGroupIn &&
                  ((size_t(dk::kOLora) * woa.row_bytes) & 3u) == 0, "1214 attn_output_a group alignment");
    }
    // 1017: 57 KVs, 25 Q8_0 + 2 BF16.
    {
        const auto p = write_dspark(tmp.dir / "DeepSeek-V4.1-Flash-1017-DSpark.gguf", dspark_tensors(dk::kGgmlQ8_0),
                                    dk::kKvCount);
        const auto h = parse_both(p);
        CHECK(h.n_kv == 57 && h.count_q8_0 == dk::kCountQ8_0 && h.count_bf16 == dk::kCountBF16 &&
                  h.tensor("fc.weight").type == dk::kGgmlQ8_0 &&
                  h.tensor("fc.weight").row_bytes == uint64_t(dk::kTapWidth) / 32 * 34, "1017 Q8_0 compatibility");
    }
    // Mixed Q8_0 / BF16 dense projections are accepted per tensor.
    {
        auto t = dspark_tensors(dk::kGgmlQ8_0);
        find(t, "blk.1.attn_kv.weight").type = dk::kGgmlBF16;
        find(t, "fc.weight").type = dk::kGgmlBF16;
        const auto h = parse_both(write_dspark(tmp.dir / "mixed.gguf", t, 54));
        CHECK(h.count_q8_0 == 23 && h.count_bf16 == 4, "mixed dense types");
    }
    auto reject = [&](const char* label, std::vector<DTensor> t, uint64_t n_kv, std::string_view sub) {
        const auto p = write_dspark(tmp.dir / "bad.gguf", t, n_kv);
        b70::MappedFile f(p.string(), true);
        must_reject([&] { (void)dk::DsparkHeader::parse_bytes(f.data, f.size, p); }, label, sub);
        must_reject([&] { (void)dk::DsparkHeader::parse(p); }, label, sub);
    };
    {
        auto t = dspark_tensors(dk::kGgmlBF16);
        find(t, "markov_w1.weight").type = dk::kGgmlQ8_0;   // 26 BF16 + 1 Q8_0: counts pass, type check fails
        reject("markov_w1 Q8_0 in 1214", t, 54, "markov_w1.weight");
    }
    {
        auto t = dspark_tensors(dk::kGgmlQ8_0);
        find(t, "markov_w2.weight").type = dk::kGgmlQ8_0;   // 26 Q8_0 + 1 BF16
        reject("markov_w2 Q8_0 in 1017", t, 57, "missing BF16 Markov");
    }
    {
        auto t = dspark_tensors(dk::kGgmlBF16);
        find(t, "blk.0.ffn_up_shexp.weight").type = dk::kGgmlF32;   // 26 dense+Markov, 43 F32
        reject("wrong dense tensor count", t, 54, "tensor count");
    }
    {
        auto t = dspark_tensors(dk::kGgmlBF16);
        find(t, "blk.1.attn_kv.weight").ne = {uint64_t(dk::kHidden), 256};
        reject("wrong dense shape", t, 54, "attn_kv.weight");
    }
    {
        auto t = dspark_tensors(dk::kGgmlBF16);
        t.pop_back();
        reject("77 tensors", t, 54, "78 tensors");
    }
    reject("19 KVs", dspark_tensors(dk::kGgmlBF16), 19, "KVs");
    reject("10001 KVs", dspark_tensors(dk::kGgmlBF16), 10001, "KVs");
    {
        // Truncated 1214 file: the last tensor extends past the end.
        const auto p = write_dspark(tmp.dir / "short.gguf", dspark_tensors(dk::kGgmlBF16), 54);
        fs::resize_file(p, fs::file_size(p) - 1);
        must_reject([&] { (void)dk::DsparkHeader::parse(p); }, "truncated DSpark file", "past end");
    }
    section(before, "(c) DSpark: 1214 54-KV 27xBF16 and 1017 57-KV Q8_0 via parse_bytes and parse, mixed dense; "
                    "rejects Q8_0 Markov, wrong dense count/shape, 77 tensors, 19/10001 KVs, truncation");
}

// Element-major oracle for ggml Q4_K (llama.cpp ggml-quants.c @ 7d7f0287530b).
// Independently unpack scales/mins into arrays before looking up each quant nibble.
std::array<float, 256> ref_q4_k(const uint8_t* row) {
    std::array<unsigned, 8> scales{}, mins{};
    for (size_t j = 0; j < 4; ++j) {
        const unsigned a = row[4+j], b = row[8+j], hi = row[12+j];
        scales[j] = a % 64;
        mins[j] = b % 64;
        scales[j+4] = (a / 64) * 16 + hi % 16;
        mins[j+4] = (b / 64) * 16 + hi / 16;
    }
    const float d = ref_half(uint16_t(row[0] + 256u * row[1]));
    const float mn = ref_half(uint16_t(row[2] + 256u * row[3]));
    std::array<float, 256> out{};
    for (size_t i = 0; i < out.size(); ++i) {
        const unsigned pair = row[16 + (i / 64) * 32 + i % 32];
        const unsigned q = (i % 64 < 32) ? pair % 16 : pair / 16;
        out[i] = (d * float(scales[i / 32])) * float(q) - mn * float(mins[i / 32]);
    }
    return out;
}

void test_low_bit_engram() {
    const int before = g_failures;
    // Include signed zero, a subnormal and both signs of the largest finite scale.
    constexpr uint16_t scales[] = {0x3c00, 0x3800, 0x8000, 0x0001, 0x7bff, 0xfbff, 0xb555, 0x43ab};
    for (const bool q3 : {false, true}) {
        const uint32_t type = q3 ? eg::kTypeQ3K : eg::kTypeQ2K;
        const size_t width = q3 ? 110 : 84;
        const char* name = q3 ? "Q3_K" : "Q2_K";
        CHECK(eg::engram_row_bytes(type) == width, "%s row width", name);
        SplitMix64 rng{0xdcd8c3bc24c384a0ULL};
        const auto md = synthetic_metadata(rng);
        TempDir tmp;
        const auto set = write_1214_set(tmp.dir, md, 3, int(type));
        const auto shard3 = shard_path(tmp.dir, 3, 7);
        const auto model = eg::EngramModel::open(shard_path(tmp.dir, 1, 7));
        CHECK(model.table.tensor_type == type && model.table.row_bytes == width &&
              model.table.table_base_off == set.base, "%s sparse descriptor", name);
        std::array<int32_t, eg::kCols> ids{};
        std::array<std::array<float, eg::kWidth>, std::size(scales)> expected{};
        // Every packed plane and scale group is different. The last and first
        // row also detect a stride error or a read that crosses the table end.
        for (size_t j = 0; j < expected.size(); ++j) {
            std::vector<uint8_t> row(width);
            for (auto& b : row) b = uint8_t(rng.next());
            const uint16_t d = scales[j], mn = scales[(j + 1) % expected.size()];
            std::memcpy(row.data() + (q3 ? 108 : 80), &d, sizeof d);
            if (!q3) std::memcpy(row.data() + 82, &mn, sizeof mn);
            const float scale = ref_half(d), minimum = ref_half(mn);
            for (size_t i = 0; i < eg::kWidth; ++i) {
                const size_t packed_byte = (i / 128) * 32 + i % 32;
                const int shift = 2 * ((i % 128) / 32);
                if (q3) {
                    const size_t g = i / 16;
                    const int low = g < 8 ? row[96 + g] & 15 : row[88 + g] >> 4;
                    const int high = (row[104 + g % 4] >> (2 * (g / 4))) & 3;
                    const int code = (row[32 + packed_byte] >> shift) & 3;
                    const int correction = (row[i % 32] >> (i / 32)) & 1;
                    expected[j][i] = scale * (low + 16 * high - 32) * (code - 4 * (1 - correction));
                } else {
                    const int code = (row[16 + packed_byte] >> shift) & 3;
                    expected[j][i] = scale * (row[i / 16] & 15) * code - minimum * (row[i / 16] >> 4);
                }
            }
            std::array<float, eg::kWidth> output{};
            eg::engram_dequant_row(type, row.data(), output.data());
            CHECK(same_bits(output.data(), expected[j].data(), output.size()), "%s direct row %zu", name, j);
            ids[j] = j + 1 == expected.size() ? int32_t(eg::kRows - 1) : int32_t(j);
            put_row(shard3, set.base, uint64_t(ids[j]), row);
        }
        for (size_t i = expected.size(); i < ids.size(); ++i) ids[i] = ids[i % expected.size()];
        eg::DeepSeek41EngramReader reader(model.table);
        std::array<float, eg::kCols * eg::kWidth> output{};
        const auto gen = reader.start_prefetch(0, ids.data(), 1);
        CHECK(gen != 0, "%s prefetch started", name);
        reader.consume_or_read(gen, 0, ids.data(), 1, output.data());
        for (size_t i = 0; i < ids.size(); ++i)
            CHECK(same_bits(output.data() + i * eg::kWidth, expected[i % expected.size()].data(), eg::kWidth),
                  "%s sparse reader row %zu", name, i);
        const auto counts = reader.read_counts(0);
        CHECK(std::accumulate(counts.begin(), counts.end(), size_t{0}) == expected.size(),
              "%s deduplicated reads", name);
    }
    section(before, "(a3) Q2_K and Q3_K Engram: split discovery, packed planes, sparse stride and dedup");
}

void test_q4_k_engram() {
    const int before = g_failures;
    SplitMix64 rng{0x1214AD1C};
    bool exact = true;
    std::vector<uint8_t> row(144);
    for (uint32_t trial = 0; trial < 65536; ++trial) {
        // Across the sweep every finite binary16 appears in each scale slot.
        const uint16_t d = uint16_t(trial), mn = uint16_t(trial ^ 0x83ffu);
        if ((d & 0x7c00) == 0x7c00 || (mn & 0x7c00) == 0x7c00) continue;
        for (auto& v : row) v = uint8_t(rng.next());
        row[0] = uint8_t(d); row[1] = uint8_t(d >> 8);
        row[2] = uint8_t(mn); row[3] = uint8_t(mn >> 8);
        const auto want = ref_q4_k(row.data());
        std::array<float, 256> got{};
        eg::engram_dequant_row(eg::kTypeQ4K, row.data(), got.data());
        exact = exact && same_bits(got.data(), want.data(), got.size());
    }
    CHECK(exact, "Q4_K randomized finite dequantization is bit exact");

    // Match the actual AD-IQ1_M shard 3 envelope: one tensor, split.no=2,
    // split.count=7, default alignment, relative offset 0. Keep it sparse.
    const auto md = synthetic_metadata(rng);
    TempDir tmp;
    auto set = write_1214_set(tmp.dir, md, 3, eg::kTypeQ4K);
    const fs::path first = shard_path(tmp.dir, 1, 7), third = shard_path(tmp.dir, 3, 7);
    ShardOpts opts;
    opts.split_no = 2;
    opts.split_count = 7;
    opts.dummies_before = opts.dummies_after = 0;
    opts.engram_type = eg::kTypeQ4K;
    set.base = write_shard(third, opts, &md);
    CHECK(set.base == 192 && fs::file_size(third) == 110595290592ull, "AD-IQ1_M shard-3 envelope");
    const auto model = eg::EngramModel::open(first);
    const auto forced = eg::EngramModel::open(first, third);
    CHECK(model.table.tensor_type == eg::kTypeQ4K && model.table.row_bytes == 144 &&
          model.table.table_base_off == set.base && forced.table.tensor_type == model.table.tensor_type &&
          forced.table.table_base_off == set.base, "Q4_K Engram discovery and explicit shard");
    std::map<int32_t, std::array<float, 256>> expected;
    for (const int32_t id : {0, 2, 384006168, 768022849}) {
        for (auto& v : row) v = uint8_t(rng.next());
        row[1] = 0x35; row[3] = 0x28;
        put_row(third, set.base, uint64_t(id), row);
        expected.emplace(id, ref_q4_k(row.data()));
    }
    std::array<int32_t, eg::kCols> rows{};
    const int32_t pattern[] = {0, 384006168, 0, 2, 768022849, 2};
    for (size_t i = 0; i < rows.size(); ++i) rows[i] = pattern[i % std::size(pattern)];
    {
        eg::DeepSeek41EngramReader reader(model.table);
        std::vector<float> out(rows.size() * eg::kWidth);
        const auto batch = [&](uint64_t gen, int module) {
            reader.consume_or_read(gen, module, rows.data(), 1, out.data());
            const auto counts = reader.read_counts(module);
            CHECK(std::accumulate(counts.begin(), counts.end(), size_t{0}) == expected.size(), "Q4_K pread dedup");
            for (size_t i = 0; i < rows.size(); ++i)
                CHECK(same_bits(out.data() + i * eg::kWidth, expected.at(rows[i]).data(), eg::kWidth),
                      "Q4_K streamed row %zu, module %d", i, module);
        };
        batch(reader.start_prefetch(0, rows.data(), 1), 0);
        batch(0, 1);
        const auto stale = reader.start_prefetch(1, rows.data(), 1);
        reader.invalidate_pending();
        std::rotate(rows.begin(), rows.begin() + 1, rows.end());
        batch(stale, 1);
    }
    fs::resize_file(third, fs::file_size(third) - 1);
    must_reject([&] { eg::EngramModel::open(first); }, "truncated Q4_K table", "outside");
    section(before, "(a2) Q4_K Engram: bit-exact rows, AD-IQ1_M shard-3 envelope, duplicate/prefetch/stale batches");
}

void test_q8_fp32_staging() {
    using namespace b70::dsv41_weight_upload;
    const int before = g_failures;
    SplitMix64 rng{0xad1214};
    for (size_t blocks : {size_t(1), size_t(2), size_t(3), size_t(257)}) {
        const size_t stored = blocks * kQ8StoredBytes;
        std::vector<uint8_t> stage(blocks * kQ8FloatBytes + 7, 0xed);
        std::vector<float> want(blocks * kQ8Values), got(want.size());
        for (size_t i = 0; i < blocks; ++i) {
            uint8_t* block = stage.data() + i * kQ8StoredBytes;
            const uint16_t scale = i == 0 ? 0x8000 : i == 1 ? 0x0001 : uint16_t(rng.next() & 0x7bff);
            block[0] = uint8_t(scale); block[1] = uint8_t(scale >> 8);
            for (size_t j = 0; j < kQ8Values; ++j) {
                const int q = j == 0 ? -128 : j == 1 ? 127 : int(rng.next() & 255) - 128;
                block[j+2] = uint8_t(q);
                want[i*kQ8Values + j] = ref_half(scale) * float(q);
            }
        }
        CHECK(q8_input_capacity(stage.size()) == stored, "Q8 staging whole-block capacity");
        widen_q8_0_inplace(stage, stored, eg::half_value);
        std::memcpy(got.data(), stage.data(), got.size() * sizeof(float));
        CHECK(same_bits(got.data(), want.data(), want.size()), "overlapping Q8_0 expansion (%zu blocks)", blocks);
        CHECK(std::all_of(stage.end() - 7, stage.end(), [](uint8_t v) { return v == 0xed; }), "Q8 staging canary");
    }
    std::array<uint8_t, 128> small{};
    must_reject([&] { widen_q8_0_inplace(small, 33, eg::half_value); }, "fractional Q8 block", "whole blocks");
    must_reject([&] { widen_q8_0_inplace(small, 68, eg::half_value); }, "undersized Q8 slab", "room");
    section(before, "(a3) Q8_0 FP32 weight staging: bit-exact overlap and bounds checks");
}

}  // namespace

int main() {
    try {
        test_iq4_nl_decoder();
        test_q4_k_engram();
        test_q8_fp32_staging();
        test_low_bit_engram();
        test_engram_1214();
        test_dspark();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: exception: %s\n", e.what());
        return 2;
    }
    if (g_failures) {
        std::printf("FAILED: %d of %d checks\n", g_failures, g_checks);
        return 1;
    }
    std::printf("ALL PASS: %d checks\n", g_checks);
    return 0;
}
