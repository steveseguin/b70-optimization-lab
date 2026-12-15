// Wave-20S: CPU-only DeepSeek-V4.1 Engram sidecars. Large logical extents are sparse under $TMPDIR.
#include "gguf.hpp"
#include "../src/models/deepseek41_engram.hpp"

#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace eg = b70::dsv41_engram;
namespace fs = std::filesystem;
using Row = std::array<float, 256>;
constexpr auto kTable = "per_layer_token_embd.weight";
int checks = 0;

#define CHECK(expr) do { \
    if (!(expr)) throw std::runtime_error("line " + std::to_string(__LINE__) + " failed: " #expr); \
    ++checks; \
} while (false)

template<size_t N>
consteval auto hex(const char (&s)[N]) {
    static_assert(N % 2 == 1);
    auto digit = [](char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        throw "invalid hex";
    };
    std::array<uint8_t, N / 2> bytes{};
    for (size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = uint8_t(digit(s[2 * i]) * 16 + digit(s[2 * i + 1]));
    return bytes;
}

// Unsloth DeepSeek-V4.1-Flash-1214-engram-{MXFP8,BF16}.gguf_file, tensor row 0.
// SHA256 8d0e098a0ff174e1f62f3fd5d4eac02883ec911673c51e27fb142d0ee64c84e2
constexpr auto MX0 = hex(
    "78e26aed51c1d9f5e8e0f6f2715af1c9e27b46f94de4d2f0ee745d6370dbd7ed31"
    "78ef7470d9ec72e4f577716b55f8625debeef0f8d3f8ef7478de5b6cdfdf75686a"
    "7766717965705b5b726c61fc7a74ef72e3e57cd878daf370ea7571f7ecf175a721"
    "785ae6e26264f5eae86ceb6de36d70f654e7506a586fee76ece77377fae874ea66"
    "786c7669f3f26775ebefd6e4f8eddaf071e077f04d6761d96ddff06af1f6e54b78"
    "78d26b75e973e7eaf6725dece4e859f8ec5bebf1e7646853666672ec7276f164f4"
    "78f15bd95468e970f5726a52f46edb62ec6ade6768e6f070725dd976eaddf9e95d"
    "786962cf75e4f6f0da4eed4edbf171edf2f4f770efd56bee6ce3eb69627061f554");
// SHA256 ba02c3ae0273663e1bf7ca32df8a4387dbfb5f340764b9cebd22c42bed3a5b63
constexpr auto BF0 = hex(
    "a0be203f50bf903d90bc10bed0bf00bf80bee0bfa0bf903f203e90bf10bda0be3040e03c10c0503dc0bea0bd80bf60bf"
    "c03f503eb03e803f30bef0bd50bf903b70bfc03f803f10be40bfa03fc0bed0bff03f903f303fd03d00c0a03e503e30bf"
    "60bf80bf00c0b0bd00c070bfc03f004060be303e403f70be70bed03f003f203f603e103f903f503e003fb03db03d203f"
    "c03e103ec0bfa03f403ff0be203f30be50bec03f80bd803fa0bd30bf003fa0be503f103f70bfc0be10bf503f70ba103a"
    "203ee0bea0bea03ec03ed0bf20bf00bf403f30bf503fb0be503f803fe0bfc03df0be803d203f003e703f60bfe03f40bf"
    "f0beb03ff03f20c000bfc03f20bfe03e403fe03f103fb0bfa0bff03ed03f30bf70bfe0bdc0be00c050bf20be80bf903f"
    "80bef03f80bf503df03e903e10be503f70be80bf203f90bfe0bfd0be303d0040a0bd303fd03f10bfb03ff0be20bfe0bf"
    "a03f503e40bfc0be00bf103e00c040bf303e30bf90bff0bec03e003fb03de03ee03ea03f40bfa03fe03f90bfc03ec0bf"
    "90bf303e10bec03d003f10bf803fd0bfa03f203fa03dc0bf603f30bea03e40bf203f60bef03e003fe0be80bf803fa03f"
    "503e10bee03f20bf50be10c010bf503e103fa03e70bdd03fc0bee0bf80bf20be603d50bf603d30be90bf903f50bfa0bf"
    "c0bff0bf803f70bfd0bd303f60bf403fb0be30bf103fa03e803f903ed0bfc03d");
static_assert(MX0.size() == 264 && BF0.size() == 512);

uint32_t bits(float x) { return std::bit_cast<uint32_t>(x); }

// Independent arithmetic oracle. Apply the scale as an exponent adjustment.
float reference(int q, int scale) {
    const int exp = (q >> 3) & 15, man = q & 7;
    if (scale == 255 || (q & 127) == 127) return std::nanf("");
    const float magnitude = std::ldexp(float(exp ? 8 + man : man), (exp ? exp - 10 : -9) + scale - 127);
    return (q & 128) ? -magnitude : magnitude;
}

Row test_decoders() {
    Row mx{}, bf{};
    std::array<uint8_t, 264> encoded{};
    for (int q = 0; q < 256; ++q) {
        encoded[33 * (q / 32) + 1 + q % 32] = uint8_t(q);
        const uint32_t expected = (q & 127) == 127 ? (q == 127 ? 0x7FC00000u : 0xFFC00000u)
                                                   : bits(reference(q, 127));
        CHECK(bits(eg::kE4M3ToF32[q]) == expected);
    }
    for (int e = 0; e < 256; ++e) {
        CHECK(bits(eg::e8m0_to_fp32(e)) == (e == 255 ? 0x7FC00000u : bits(std::ldexp(1.0f, e - 127))));
        for (int b = 0; b < 8; ++b) encoded[33 * b] = uint8_t(e);
        eg::mxfp8_dequant_row(encoded.data(), mx.data());
        for (int q = 0; q < 256; ++q) {
            const float expected = reference(q, e);
            // A NaN product can inherit either NaN operand's sign.
            CHECK(std::isnan(expected) ? std::isnan(mx[q]) : bits(mx[q]) == bits(expected));
        }
    }

    // All BF16 encodings, including signed zeros and signaling NaN payloads.
    std::array<uint8_t, 512> raw{};
    for (unsigned hi = 0; hi < 256; ++hi) {
        for (unsigned lo = 0; lo < 256; ++lo) {
            raw[2 * lo] = uint8_t(lo);
            raw[2 * lo + 1] = uint8_t(hi);
        }
        eg::bf16_dequant_row(raw.data(), bf.data());
        for (unsigned lo = 0; lo < 256; ++lo)
            CHECK(bits(bf[lo]) == ((hi * 256 + lo) << 16));
    }

    eg::mxfp8_dequant_row(MX0.data(), mx.data());
    eg::bf16_dequant_row(BF0.data(), bf.data());
    for (size_t i = 0; i < mx.size(); ++i) CHECK(bits(mx[i]) == bits(bf[i]));
    std::puts("PASS MXFP8 256 x 256 codes, BF16 65536 patterns, row 0 bit-identical 256/256");
    return bf;
}

struct TempDir {
    fs::path path;
    TempDir() {
        auto name = (fs::temp_directory_path() / "dsv41-w20s-XXXXXX").string();
        if (!::mkdtemp(name.data())) throw std::runtime_error("mkdtemp failed");
        path = name;
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

struct Writer {
    std::ofstream f;
    explicit Writer(const fs::path& path) : f(path, std::ios::binary) {
        f.exceptions(std::ios::badbit | std::ios::failbit);
    }
    template<class T> void put(T v) { f.write(reinterpret_cast<const char*>(&v), sizeof(v)); }
    void str(std::string_view s) {
        put<uint64_t>(s.size());
        f.write(s.data(), s.size());
    }
    void scalar(std::string_view key, uint32_t value) {
        str(key);
        put<uint32_t>(4); // U32
        put(value);
    }
    template<class Container> void array(std::string_view key, const Container& a) {
        str(key);
        put<uint32_t>(9); // ARRAY
        put<uint32_t>(sizeof(a[0]) == 8 ? 10 : 4); // U64 or U32
        put<uint64_t>(a.size());
        f.write(reinterpret_cast<const char*>(a.data()), a.size() * sizeof(a[0]));
    }
    void metadata() {
        str("general.architecture");
        put<uint32_t>(8);
        str("deepseek41");
        scalar("deepseek41.block_count", 40);
        scalar("deepseek41.embedding_length_per_layer_input", 256);
        scalar("deepseek41.engram.pad_token_id", 2);
        scalar("deepseek41.ple.ngram_size", 4);
        scalar("deepseek41.ple.heads_per_ngram", 8);
        array("deepseek41.ple.layers", std::array<uint32_t, 2>{1, 14});
        array("deepseek41.ple.layer_multipliers", std::array<uint64_t, 8>{1,3,5,7,9,11,13,15});
        std::vector<uint32_t> tokens(eg::kRaw);
        for (size_t i = 0; i < tokens.size(); ++i) tokens[i] = i % eg::kCompressed;
        array("deepseek41.engram.token_map", tokens);
        std::array<uint64_t, 48> primes{}, offsets{};
        uint64_t candidate = eg::kVocab + 1, sum = 0;
        auto prime = [](uint64_t n) {
            for (uint64_t d = 3; d * d <= n; d += 2)
                if (n % d == 0) return false;
            return true;
        };
        for (size_t i = 0; i < primes.size(); ++i) {
            while (!prime(candidate)) candidate += 2;
            primes[i] = candidate;
            offsets[i] = sum;
            sum += candidate;
            candidate += 2;
        }
        array("deepseek41.ple.head_vocab_sizes", primes);
        array("deepseek41.ple.head_offsets", offsets);
    }
    void tensor(std::string_view name, uint32_t type, uint64_t cols, uint64_t rows, uint64_t offset) {
        str(name);
        put<uint32_t>(2);
        put(cols);
        put(rows);
        put(type);
        put(offset);
    }
};

struct Shard {
    uint32_t type;
    uint32_t splits = 1, index = 0;
    bool primary = false;
    uint64_t cols = 256, rows = eg::kRows;
    uint64_t offset = 0; // When nonzero, put another tensor before the table.
    uint32_t prefix_type = b70::GGML_MXFP8;
    uint64_t prefix_blocks = 1;
};

uint64_t write_shard(const fs::path& path, Shard s) {
    Writer w(path);
    w.put<uint32_t>(0x46554747);
    w.put<uint32_t>(3);
    w.put<uint64_t>(s.offset ? 2 : 1);
    w.put<uint64_t>(s.primary ? 14 : 3);
    w.scalar("split.no", s.index);
    w.scalar("split.count", s.splits);
    w.scalar("split.tensors.count", 1043);
    if (s.primary) w.metadata();
    if (s.offset) w.tensor("other.weight", s.prefix_type, b70::ggml_block_elems(s.prefix_type), s.prefix_blocks, 0);
    w.tensor(kTable, s.type, s.cols, s.rows, s.offset);
    const uint64_t base = ((uint64_t(w.f.tellp()) + 31) & ~uint64_t(31)) + s.offset;
    w.f.close();
    fs::resize_file(path, base + s.rows * b70::ggml_row_bytes(s.type, s.cols));
    return base;
}

template<size_t N>
void test_sidecar(const fs::path& shard1, const fs::path& ple, uint32_t type,
                  const std::array<uint8_t, N>& bytes, const Row& expected) {
    const auto base = write_shard(ple, {type});
    constexpr int32_t last = eg::kRows - 1;
    {
        std::fstream f(ple, std::ios::in | std::ios::out | std::ios::binary);
        f.exceptions(std::ios::failbit | std::ios::badbit);
        f.seekp(base);
        f.write(reinterpret_cast<const char*>(bytes.data()), N);
        auto neg = bytes;
        for (size_t i = 0; i < 256; ++i) {
            const size_t sign_byte = type == 43 ? i + 1 + i / 32 : 2 * i + 1;
            neg[sign_byte] ^= 0x80;
        }
        f.seekp(base + last * N);
        f.write(reinterpret_cast<const char*>(neg.data()), N);
    }
    {
        const b70::GGUFFile original(shard1.string());
        CHECK(original.require(kTable).type != type);
        const b70::GGUFFile replaced(shard1.string(), ple.string());
        const auto& t = replaced.require(kTable);
        CHECK(t.type == type && t.ne[0] == 256 && t.ne[1] == eg::kRows);
        CHECK(t.nbytes == N * eg::kRows && t.file_ptr->path == ple.string());
        CHECK(std::memcmp(t.host_ptr, bytes.data(), N) == 0);
        Row decoded{};
        eg::engram_dequant_row(t.type, t.host_ptr, decoded.data());
        CHECK(std::memcmp(decoded.data(), expected.data(), sizeof(Row)) == 0);
    }

    const auto model = eg::EngramModel::open(shard1, ple);
    CHECK(model.table.tensor_type == type && model.table.row_bytes == N);
    CHECK(model.table.table_base_off == base && model.table.file->path == ple.string());
    eg::DeepSeek41EngramReader reader(model.table);
    using Batch = std::array<int32_t, eg::kCols>;
    auto consume = [&](uint64_t gen, int module, const Batch& ids, size_t unique) {
        std::array<float, eg::kCols * 256> out;
        out.fill(42.0f);
        reader.consume_or_read(gen, module, ids.data(), 1, out.data());
        const auto reads = reader.read_counts(module);
        CHECK(std::accumulate(reads.begin(), reads.end(), size_t{0}) == unique);
        for (size_t i = 0; i < ids.size(); ++i) {
            for (size_t j = 0; j < 256; ++j) {
                const float want = ids[i] == 0 ? expected[j] : ids[i] == last ? -expected[j] : 0.0f;
                CHECK(bits(out[256 * i + j]) == bits(want));
            }
        }
    };
    Batch repeated{}, distinct{};
    for (size_t i = 0; i < repeated.size(); ++i) repeated[i] = i % 3 == 0 ? last : i % 3 == 1 ? 0 : 1;
    std::iota(distinct.begin(), distinct.end(), 0);
    distinct.back() = last;
    const auto gen = reader.start_prefetch(0, repeated.data(), 1);
    CHECK(gen != 0);
    consume(gen, 0, repeated, 3);
    consume(0, 1, distinct, distinct.size());
    const auto stale = reader.start_prefetch(1, distinct.data(), 1);
    CHECK(stale != 0);
    consume(stale, 1, repeated, 3); // Row mismatch must force a fresh read.
    std::printf("PASS %s sidecar replacement, prefetch, synchronous fallback and duplicates\n",
                b70::ggml_type_name(type));
}

void test_rejections(const fs::path& shard1) {
    auto reject = [&](const char* filename, Shard shard, std::string_view reason, bool truncate = false) {
        const auto path = shard1.parent_path() / filename;
        write_shard(path, shard);
        if (truncate) fs::resize_file(path, fs::file_size(path) - 1);
        try {
            eg::EngramModel::open(shard1, path);
        } catch (const std::runtime_error& e) {
            CHECK(std::string_view(e.what()).find(reason) != std::string_view::npos);
            return;
        }
        throw std::runtime_error("accepted invalid override " + path.string());
    };
    reject("bad-00003-of-00005.gguf", {43, 5, 2}, "split.count");
    reject("bad-00001-of-00006.gguf", {43, 1, 0, true}, "split.count");
    reject("two.gguf_file", {.type = 30, .offset = 64}, "split.count");
    reject("overlap.gguf_file", {.type = 30, .splits = 6, .offset = 32}, "overlaps");
    // Sixteen IQ3_XXS blocks end exactly on a 32-byte boundary. A Q3_K stride would falsely overlap.
    Shard adjacent{.type = b70::GGML_Q3_K, .splits = 6, .offset = 16 * 98,
                   .prefix_type = b70::GGML_IQ3_XXS, .prefix_blocks = 16};
    const auto path = shard1.parent_path() / "adjacent.gguf";
    const auto base = write_shard(path, adjacent);
    CHECK(eg::EngramModel::open(shard1, path).table.table_base_off == base);
    adjacent.offset -= 32;
    reject("overlap-iq3.gguf", adjacent, "overlaps");
    reject("short-mx.gguf_file", {43}, "outside", true);
    reject("short-bf.gguf_file", {30}, "outside", true);
    reject("cols.gguf_file", {.type = 43, .cols = 128}, "descriptor");
    reject("rows.gguf_file", {.type = 30, .rows = eg::kRows - 1}, "descriptor");
    reject("type.gguf_file", {39}, "descriptor");
    std::puts("PASS invalid override split, tensor count, overlap, extent, dimensions and type");
}
} // namespace

int main() try {
    CHECK(b70::GGML_MXFP8 == 43 && b70::GGML_BF16 == 30);
    CHECK(b70::ggml_block_elems(43) == 32 && b70::ggml_block_bytes(43) == 33);
    CHECK(b70::ggml_row_bytes(43, 256) == 264 && std::string_view(b70::ggml_type_name(43)) == "MXFP8");
    CHECK(b70::GGML_MXFP4 == 39 && b70::ggml_row_bytes(39, 256) == 136);
    CHECK(std::string_view(b70::ggml_type_name(39)) == "MXFP4");
    static_assert(eg::kTypeQ2K == b70::GGML_Q2_K && eg::kTypeQ3K == b70::GGML_Q3_K && eg::kTypeQ4K == b70::GGML_Q4_K);
    for (const auto type : {b70::GGML_Q2_K, b70::GGML_Q3_K, b70::GGML_Q4_K})
        CHECK(eg::engram_row_bytes(type) == b70::ggml_row_bytes(type, eg::kWidth));
    CHECK(eg::engram_row_bytes(13) == 176 && eg::engram_row_bytes(20) == 144);
    CHECK(eg::engram_row_bytes(30) == 512 && eg::engram_row_bytes(43) == 264);
    CHECK(eg::engram_row_bytes(39) == 0);
    const Row expected = test_decoders();
    TempDir tmp;
    const auto six = tmp.path / "model-00001-of-00006.gguf";
    const auto seven = tmp.path / "model-00001-of-00007.gguf";
    write_shard(six, {13, 6, 0, true});
    write_shard(seven, {20, 7, 0, true});
    test_sidecar(six, tmp.path / "engram-MXFP8.gguf_file", 43, MX0, expected);
    test_sidecar(seven, tmp.path / "engram-BF16.gguf_file", 30, BF0, expected);
    test_rejections(six);
    std::printf("ALL PASS: %d checks\n", checks);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL after %d checks: %s\n", checks, e.what());
    return 1;
}
