#pragma once
// shared/safetensors.hpp — Clean-Room Multi-Shard Safetensors Reader, Config/JSON Parser,
// FIPS 180-4 SHA-256 Verifier, XeBit4 HadAutoNoPerm Sign/FWHT/Dequant Math, and
// ngram_int8_row128.bin (XE4NGR1) PLE Table Header Parser.
//
// Host-only safe under -DB70_SHARED_HOST_ONLY (pure C++20 STL + shared/gguf.hpp).

#include "gguf.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace b70 {

// -----------------------------------------------------------------------------
// 1. Minimal Strict JSON Parser (RFC 8259, UTF-8 escapes & surrogate pairs)
// -----------------------------------------------------------------------------
struct JsonVal {
    enum Kind { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool is_null()   const { return kind == Null; }
    bool is_bool()   const { return kind == Bool; }
    bool is_int()    const { return kind == Int; }
    bool is_num()    const { return kind == Int || kind == Double; }
    bool is_str()    const { return kind == String; }
    bool is_arr()    const { return kind == Array; }
    bool is_obj()    const { return kind == Object; }

    int64_t as_int(int64_t def = 0) const {
        if (kind == Int) return i;
        if (kind == Double) {
            // INT64_MAX rounds up to 2^63 in binary64, so the upper bound is exclusive.
            if (!std::isfinite(d) || d < -0x1p63 || d >= 0x1p63 || std::trunc(d) != d)
                throw std::runtime_error("JSON number is not a representable int64");
            return static_cast<int64_t>(d);
        }
        return def;
    }
    double as_double(double def = 0.0) const {
        if (kind == Double) return d;
        if (kind == Int) return static_cast<double>(i);
        return def;
    }
    bool as_bool(bool def = false) const {
        return (kind == Bool) ? b : def;
    }
    const std::string& as_str() const {
        static const std::string kEmpty;
        return (kind == String) ? s : kEmpty;
    }
    const JsonVal* find(const std::string& k) const {
        if (kind != Object) return nullptr;
        auto it = obj.find(k);
        return (it == obj.end()) ? nullptr : &it->second;
    }
    const JsonVal& require(const std::string& k) const {
        const JsonVal* v = find(k);
        if (!v) throw std::runtime_error("JSON missing required key: " + k);
        return *v;
    }
};

namespace detail {

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0x10FFFFu) {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

struct JsonCursor {
    const char* p = nullptr;
    const char* end = nullptr;

    void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n')) ++p;
    }

    static uint32_t parse_hex4(const char* q) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = q[i];
            uint32_t d = 0;
            if (c >= '0' && c <= '9') d = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') d = static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') d = static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("JSON invalid \\uXXXX hex escape");
            v = (v << 4) | d;
        }
        return v;
    }

    std::string parse_string() {
        skip_ws();
        if (p >= end || *p != '"') throw std::runtime_error("JSON expected '\"'");
        ++p;
        std::string out;
        while (p < end) {
            char c = *p++;
            if (c == '"') return out;
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p >= end) throw std::runtime_error("JSON truncated string escape");
            char e = *p++;
            switch (e) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                case 'u': {
                    if (end - p < 4) throw std::runtime_error("JSON truncated \\u escape");
                    uint32_t cp = parse_hex4(p);
                    p += 4;
                    if (cp >= 0xD800u && cp <= 0xDBFFu && end - p >= 6 && p[0] == '\\' && p[1] == 'u') {
                        uint32_t lo = parse_hex4(p + 2);
                        if (lo >= 0xDC00u && lo <= 0xDFFFu) {
                            p += 6;
                            cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                        }
                    }
                    append_utf8_cp(out, cp);
                    break;
                }
                default:
                    throw std::runtime_error("JSON unknown escape char");
            }
        }
        throw std::runtime_error("JSON unterminated string");
    }

    JsonVal parse_value() {
        skip_ws();
        if (p >= end) throw std::runtime_error("JSON unexpected EOF");
        char c = *p;
        if (c == '"') {
            JsonVal v;
            v.kind = JsonVal::String;
            v.s = parse_string();
            return v;
        }
        if (c == '{') {
            ++p;
            JsonVal v;
            v.kind = JsonVal::Object;
            skip_ws();
            if (p < end && *p == '}') { ++p; return v; }
            for (;;) {
                std::string k = parse_string();
                skip_ws();
                if (p >= end || *p != ':') throw std::runtime_error("JSON expected ':'");
                ++p;
                if (!v.obj.emplace(k, parse_value()).second) throw std::runtime_error("Duplicate JSON key: " + k);
                skip_ws();
                if (p >= end) throw std::runtime_error("JSON unterminated object");
                if (*p == '}') { ++p; return v; }
                if (*p != ',') throw std::runtime_error("JSON expected ',' or '}'");
                ++p;
            }
        }
        if (c == '[') {
            ++p;
            JsonVal v;
            v.kind = JsonVal::Array;
            skip_ws();
            if (p < end && *p == ']') { ++p; return v; }
            for (;;) {
                v.arr.push_back(parse_value());
                skip_ws();
                if (p >= end) throw std::runtime_error("JSON unterminated array");
                if (*p == ']') { ++p; return v; }
                if (*p != ',') throw std::runtime_error("JSON expected ',' or ']'");
                ++p;
            }
        }
        if (c == 't' && end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4;
            JsonVal v; v.kind = JsonVal::Bool; v.b = true; return v;
        }
        if (c == 'f' && end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5;
            JsonVal v; v.kind = JsonVal::Bool; v.b = false; return v;
        }
        if (c == 'n' && end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            return JsonVal{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            const char* start = p;
            bool is_fp = false;
            if (*p == '-') ++p;
            while (p < end && *p >= '0' && *p <= '9') ++p;
            if (p < end && *p == '.') {
                is_fp = true;
                ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && (*p == 'e' || *p == 'E')) {
                is_fp = true;
                ++p;
                if (p < end && (*p == '+' || *p == '-')) ++p;
                while (p < end && *p >= '0' && *p <= '9') ++p;
            }
            JsonVal v;
            if (is_fp) {
                v.kind = JsonVal::Double;
                const auto res = std::from_chars(start, p, v.d);
                if (res.ec != std::errc{} || res.ptr != p || !std::isfinite(v.d))
                    throw std::runtime_error("Invalid JSON number");
            } else {
                v.kind = JsonVal::Int;
                const auto res = std::from_chars(start, p, v.i);
                if (res.ec != std::errc{} || res.ptr != p) throw std::runtime_error("Invalid JSON integer");
                v.d = static_cast<double>(v.i);
            }
            return v;
        }
        throw std::runtime_error(std::string("JSON unexpected token: ") + c);
    }
};

} // namespace detail

inline JsonVal parse_json(std::string_view text) {
    detail::JsonCursor cur{text.data(), text.data() + text.size()};
    JsonVal value = cur.parse_value();
    cur.skip_ws();
    if (cur.p != cur.end) throw std::runtime_error("Trailing data after JSON value");
    return value;
}

inline JsonVal parse_json_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw std::runtime_error("Failed to open JSON file: " + path);
    std::string buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return parse_json(buf);
}

// -----------------------------------------------------------------------------
// 2. Pure C++20 SHA-256 (FIPS 180-4) for Fail-Closed Hadamard Sign Verification
// -----------------------------------------------------------------------------
inline std::string sha256_hex(const void* data, size_t len) {
    static constexpr uint32_t K[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };
    uint32_t h[8] = {
        0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
        0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u
    };
    auto rotr = [](uint32_t x, uint32_t n) -> uint32_t { return (x >> n) | (x << (32u - n)); };
    auto compress = [&](const uint8_t blk[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(blk[4 * i + 0]) << 24)
                 | (static_cast<uint32_t>(blk[4 * i + 1]) << 16)
                 | (static_cast<uint32_t>(blk[4 * i + 2]) << 8)
                 |  static_cast<uint32_t>(blk[4 * i + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3];
        uint32_t e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    while (off + 64u <= len) {
        compress(p + off);
        off += 64u;
    }
    uint8_t tail[128]{};
    const size_t rem = len - off;
    if (rem > 0) std::memcpy(tail, p + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_blocks = (rem + 9u <= 64u) ? 1u : 2u;
    const uint64_t bit_len = static_cast<uint64_t>(len) * 8ull;
    const size_t len_off = pad_blocks * 64u - 8u;
    for (int i = 0; i < 8; ++i) {
        tail[len_off + static_cast<size_t>(i)] = static_cast<uint8_t>((bit_len >> (56 - 8 * i)) & 0xFFu);
    }
    for (size_t b = 0; b < pad_blocks; ++b) compress(tail + b * 64u);

    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 8; ++j) {
            out[static_cast<size_t>(i * 8 + j)] = kHex[(h[i] >> (28 - 4 * j)) & 0xFu];
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// 3. XeBit4 HadAutoNoPerm Sign Vector Generator, CPU FWHT & Dequant Reference
// -----------------------------------------------------------------------------
inline std::vector<int8_t> xebit4_generate_signs(int K, int had_seed = 101) {
    if (K <= 0 || (K % 64) != 0) {
        throw std::runtime_error("xebit4_generate_signs: K must be positive multiple of 64, got " + std::to_string(K));
    }
    const uint32_t seed = static_cast<uint32_t>(static_cast<uint64_t>(had_seed) * 100003ull + static_cast<uint64_t>(K));
    std::mt19937 gen(seed);
    std::vector<int8_t> out(static_cast<size_t>(K));
    for (int i = 0; i < K; ++i) {
        out[static_cast<size_t>(i)] = (gen() & 1u) ? int8_t(1) : int8_t(-1);
    }
    return out;
}

inline std::string xebit4_sign_sha256(int K, int had_seed = 101) {
    auto signs = xebit4_generate_signs(K, had_seed);
    return sha256_hex(signs.data(), signs.size());
}

inline void xebit4_fwht_cpu(const float* in, float* out, int K, const int8_t* signs, int block = 128) {
    const float scale = 1.0f / std::sqrt(static_cast<float>(block));
    for (int base = 0; base < K; base += block) {
        for (int i = 0; i < block; ++i) {
            out[base + i] = signs ? (in[base + i] * static_cast<float>(signs[base + i])) : in[base + i];
        }
        for (int step = 1; step < block; step <<= 1) {
            for (int i = 0; i < block; i += (step << 1)) {
                for (int j = 0; j < step; ++j) {
                    const float a = out[base + i + j];
                    const float b = out[base + i + j + step];
                    out[base + i + j]        = a + b;
                    out[base + i + j + step] = a - b;
                }
            }
        }
        for (int i = 0; i < block; ++i) out[base + i] *= scale;
    }
}

// Reference CPU dequantization of column-major XeBit4 (q_pack[K/8, N], u_pack[K/64, N], d_row[N])
// into row-major rotated FP32 weights W_rot[N, K].
inline void xebit4_dequant_rot_cpu(
    const uint32_t* q_pack, const uint16_t* u_pack, const float* d_row,
    float* out_w_rot, int N, int K
) {
    const int n_qrows = K / 8;
    const int n_urows = K / 64;
    for (int n = 0; n < N; ++n) {
        const float dr = d_row[n];
        for (int ur = 0; ur < n_urows; ++ur) {
            const uint16_t uw = u_pack[static_cast<size_t>(ur) * N + n];
            for (int g = 0; g < 4; ++g) {
                const float ug = static_cast<float>(((uw >> (4 * g)) & 0xFu) + 1u);
                const float sc = dr * ug;
                for (int sub = 0; sub < 2; ++sub) {
                    const int r = ur * 8 + g * 2 + sub;
                    if (r >= n_qrows) break;
                    const uint32_t qw = q_pack[static_cast<size_t>(r) * N + n];
                    const int k0 = r * 8;
                    for (int b = 0; b < 4; ++b) {
                        const int q_lo = static_cast<int>((qw >> (8 * b))     & 0xFu) - 8;
                        const int q_hi = static_cast<int>((qw >> (8 * b + 4)) & 0xFu) - 8;
                        out_w_rot[static_cast<size_t>(n) * K + k0 + b]     = sc * static_cast<float>(q_lo);
                        out_w_rot[static_cast<size_t>(n) * K + k0 + 4 + b] = sc * static_cast<float>(q_hi);
                    }
                }
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 4. PLE ngram_int8_row128.bin (XE4NGR1) Header Parser
// -----------------------------------------------------------------------------
struct PleNgramBinHeader {
    uint32_t version = 0;
    uint32_t format = 0;
    uint64_t num_rows = 0;
    uint32_t row_dim = 0;
    uint32_t row_stride = 0;
    uint64_t bos_token_id = 0;
    std::vector<uint64_t> multipliers;
    std::vector<uint32_t> vocab_sizes;
    std::vector<uint32_t> head_offsets;
    uint64_t data_offset = 4096;
};

inline PleNgramBinHeader parse_ple_ngram_bin_header(const uint8_t* data, size_t file_size) {
    if (file_size < 4096u) {
        throw std::runtime_error("PLE ngram bin file too small (<4096 B)");
    }
    if (std::memcmp(data, "XE4NGR1\0", 8) != 0) {
        throw std::runtime_error("PLE ngram bin bad magic (expected XE4NGR1\\0)");
    }
    auto rd_u32_le = [&](size_t off) -> uint32_t {
        uint32_t v = 0; std::memcpy(&v, data + off, 4); return v;
    };
    auto rd_u64_le = [&](size_t off) -> uint64_t {
        uint64_t v = 0; std::memcpy(&v, data + off, 8); return v;
    };
    PleNgramBinHeader h;
    h.version      = rd_u32_le(8);
    h.format       = rd_u32_le(12);
    h.num_rows     = rd_u64_le(16);
    h.row_dim      = rd_u32_le(24);
    h.row_stride   = rd_u32_le(28);
    h.bos_token_id = rd_u64_le(32);
    if (h.version != 1u || h.format != 1u || h.row_dim != 128u || h.row_stride != 130u) {
        throw std::runtime_error("Unsupported XE4NGR1 header: ver=" + std::to_string(h.version) +
                                 " fmt=" + std::to_string(h.format) +
                                 " dim=" + std::to_string(h.row_dim) +
                                 " stride=" + std::to_string(h.row_stride));
    }
    if (h.num_rows == 0 || h.num_rows > (file_size - 4096u) / h.row_stride ||
        h.bos_token_id > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
        throw std::runtime_error("XE4NGR1 invalid table extent or BOS token ID");
    }
    h.multipliers.resize(3);
    for (int i = 0; i < 3; ++i) h.multipliers[static_cast<size_t>(i)] = rd_u64_le(40u + static_cast<size_t>(i) * 8u);
    h.vocab_sizes.resize(16);
    h.head_offsets.resize(16);
    for (int i = 0; i < 16; ++i) {
        const uint64_t vocab = rd_u64_le(64u + static_cast<size_t>(i) * 8u);
        const uint64_t offset = rd_u64_le(192u + static_cast<size_t>(i) * 8u);
        if (vocab == 0 || offset >= h.num_rows || vocab > h.num_rows - offset ||
            offset + vocab - 1 > static_cast<uint64_t>(std::numeric_limits<int32_t>::max())) {
            throw std::runtime_error("XE4NGR1 invalid head extent");
        }
        h.vocab_sizes[static_cast<size_t>(i)] = static_cast<uint32_t>(vocab);
        h.head_offsets[static_cast<size_t>(i)] = static_cast<uint32_t>(offset);
    }
    h.data_offset = 4096u;
    return h;
}

// -----------------------------------------------------------------------------
// 5. Sharded BF16 PLE Table Descriptor & Multi-Shard Safetensors Directory Reader
// -----------------------------------------------------------------------------
inline bool is_safetensors_dir(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    const fs::path d(path);
    return fs::is_regular_file(d / "config.json", ec) &&
           (fs::is_regular_file(d / "model.safetensors.index.json", ec) ||
            fs::is_regular_file(d / "model.safetensors", ec));
}

struct PleShardSpan {
    int file_idx = 0;           // index into PleShardedTable::file_paths
    uint64_t file_offset = 0;   // absolute byte offset of shard[0][0] in file
    int64_t row_start = 0;      // global starting row ID
    int64_t n_rows = 0;         // number of rows in this shard
};

struct PleShardedTable {
    std::vector<std::string> file_paths;
    std::vector<PleShardSpan> shards;
    int64_t total_rows = 0;
    int64_t uniform_rows_per_shard = 0; // >0 if every shard has identical n_rows (O(1) lookup)
    int row_dim = 0;                    // e.g. 128
    size_t row_bytes = 0;               // e.g. 256 (128 x BF16)

    bool empty() const noexcept { return shards.empty() || total_rows <= 0; }

    // True only if ascending logical rows have strictly ascending physical keys.
    // Shard tensor order within a file, or revisiting an earlier file, can break this.
    bool physical_order_matches_rows() const noexcept {
        if (total_rows <= 0 || shards.empty() || row_bytes == 0) return false;
        int64_t next_row = 0;
        int prev_file = -1;
        uint64_t prev_last = 0;
        for (const PleShardSpan& sp : shards) {
            if (sp.row_start != next_row || sp.n_rows <= 0 || sp.n_rows > total_rows - next_row ||
                sp.file_idx < 0 || static_cast<size_t>(sp.file_idx) >= file_paths.size() ||
                (uniform_rows_per_shard > 0 && sp.n_rows != uniform_rows_per_shard)) {
                return false;
            }
            const uint64_t rows_after_first = static_cast<uint64_t>(sp.n_rows - 1);
            if (rows_after_first > (std::numeric_limits<uint64_t>::max() - sp.file_offset) / row_bytes ||
                sp.file_idx < prev_file || (sp.file_idx == prev_file && sp.file_offset <= prev_last)) {
                return false;
            }
            prev_file = sp.file_idx;
            prev_last = sp.file_offset + rows_after_first * row_bytes;
            next_row += sp.n_rows;
        }
        return next_row == total_rows;
    }

    // Sort misses for the pread path. Indices refer to the original slot array;
    // retaining that int sort preserves even equivalent-key ordering.
    void sort_miss_slots(const int32_t* rows, int* missed, int n_miss, int i0, int count) const {
        if (n_miss <= 1) return;
        struct Key {
            uint64_t offset;
            int file;
        };
        auto key = [&](int slot) {
            Key k;
            if (!resolve_row(rows[slot], k.file, k.offset)) {
                throw std::out_of_range("PLE sharded row index out of range");
            }
            return k;
        };
        auto less = [](const Key& a, const Key& b) {
            return a.file != b.file ? a.file < b.file : a.offset < b.offset;
        };
        // Avoid allocating a large sparse key array for a mostly cached slice.
        if (n_miss < 32 || static_cast<int64_t>(n_miss) * 4 < count) {
            std::sort(missed, missed + n_miss, [&](int a, int b) { return less(key(a), key(b)); });
            return;
        }
        Key small[128];
        std::vector<Key> large;
        Key* prepared = small;
        if (count > 128) {
            large.resize(static_cast<size_t>(count));
            prepared = large.data();
        }
        for (int j = 0; j < n_miss; ++j) {
            const int slot = missed[j];
            prepared[slot - i0] = key(slot);
        }
        std::sort(missed, missed + n_miss, [&](int a, int b) {
            return less(prepared[a - i0], prepared[b - i0]);
        });
    }

    // Maps global row_id in [0, total_rows) to (file_idx, absolute file byte offset).
    bool resolve_row(int64_t row_id, int& out_file_idx, uint64_t& out_file_off) const noexcept {
        if (row_id < 0 || row_id >= total_rows || shards.empty()) return false;
        size_t sid = 0;
        if (uniform_rows_per_shard > 0) {
            sid = static_cast<size_t>(row_id / uniform_rows_per_shard);
            if (sid >= shards.size()) return false;
        } else {
            // Binary search upper bound on row_start
            size_t lo = 0, hi = shards.size();
            while (lo + 1 < hi) {
                const size_t mid = lo + ((hi - lo) >> 1);
                if (shards[mid].row_start <= row_id) lo = mid;
                else hi = mid;
            }
            sid = lo;
        }
        const PleShardSpan& sp = shards[sid];
        const int64_t local_row = row_id - sp.row_start;
        if (local_row < 0 || local_row >= sp.n_rows) return false;
        out_file_idx = sp.file_idx;
        out_file_off = sp.file_offset + static_cast<uint64_t>(local_row) * static_cast<uint64_t>(row_bytes);
        return true;
    }
};

struct SFTensorInfo {
    std::string name;
    std::string dtype; // "BF16", "F32", "F16", "I32", "U16", "I16", "I64", "U8"
    uint32_t ggml_type = GGML_BF16;
    std::vector<int64_t> shape;
    const uint8_t* host_ptr = nullptr;
    size_t nbytes = 0;
    uint64_t file_offset = 0; // absolute byte offset inside file_ptr->path
    const MappedFile* file_ptr = nullptr;

    void expect(const char* type, std::initializer_list<int64_t> dims) const {
        if (dtype != type || !std::equal(shape.begin(), shape.end(), dims.begin(), dims.end()))
            throw std::runtime_error("Unexpected tensor shape or dtype: " + name);
    }

    void check_span(size_t offset, size_t count) const {
        if (offset > nbytes || count > nbytes - offset)
            throw std::out_of_range("Invalid tensor byte range for " + name);
    }

    void release_pages(size_t offset, size_t count) const {
        check_span(offset, count);
        if (file_ptr) file_ptr->release_pages(file_ptr->data + file_offset + offset, count);
    }
};

// Tag for SafetensorsSet(dir, RawTensorsOnly{}): map shards + parse tensor headers only.
struct RawTensorsOnly {};

// The HF reader normally uses native parameter names directly. This table describes
// the layer-40 views shared by both target formats. Fused tensors retain their
// layout, including HF's separate FCs and its combined QSA indexer projection.
inline std::string qwen4_mtp_tensor_name(std::string_view name) {
    using Pair = std::pair<std::string_view, std::string_view>;
    static constexpr Pair names[] = {
        {"mtp.fc_embedding.weight", "nextn.fc_embedding.weight"},
        {"mtp.fc_hidden.weight", "nextn.fc_hidden.weight"},
        {"mtp.pre_fc_norm_embedding.weight", "nextn.enorm.weight"},
        {"mtp.pre_fc_norm_hidden.weight", "nextn.hnorm.weight"},
        {"mtp.hyper_connection_mixer.hc_norm.weight", "nextn.hc_head_norm.weight"},
        {"mtp.hyper_connection_mixer.input_mix_weight_down.weight", "nextn.hc_head_down.weight"},
        {"mtp.hyper_connection_mixer.input_mix_weight_up.weight", "nextn.hc_head_up.weight"},
        {"mtp.layers.0.attn_hyper_connection.hc_norm.weight", "hc_attn_norm.weight"},
        {"mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight", "hc_attn_down.weight"},
        {"mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight", "hc_attn_up.weight"},
        {"mtp.layers.0.attn_hyper_connection.block_inject_weight.weight", "hc_attn_inject.weight"},
        {"mtp.layers.0.mlp_hyper_connection.hc_norm.weight", "hc_ffn_norm.weight"},
        {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight", "hc_ffn_down.weight"},
        {"mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight", "hc_ffn_up.weight"},
        {"mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight", "hc_ffn_inject.weight"},
        {"mtp.layers.0.self_attn.q_proj.weight", "attn_q.weight"},
        {"mtp.layers.0.self_attn.k_proj.weight", "attn_k.weight"},
        {"mtp.layers.0.self_attn.v_proj.weight", "attn_v.weight"},
        {"mtp.layers.0.self_attn.o_proj.weight", "attn_output.weight"},
        {"mtp.layers.0.self_attn.q_norm.weight", "attn_q_norm.weight"},
        {"mtp.layers.0.self_attn.k_norm.weight", "attn_k_norm.weight"},
        {"mtp.layers.0.self_attn.indexer.index_qk_proj.weight", "indexer.qk_proj.weight"},
        {"mtp.layers.0.self_attn.indexer.q_layernorm.weight", "indexer.q_norm.weight"},
        {"mtp.layers.0.self_attn.indexer.k_layernorm.weight", "indexer.k_norm.weight"},
        {"mtp.layers.0.mlp.gate.weight", "ffn_gate_inp.weight"},
        {"mtp.layers.0.mlp.experts.gate_up_proj", "ffn_gate_up_exps.weight"},
        {"mtp.layers.0.mlp.experts.gate_up_proj.weight", "ffn_gate_up_exps.weight"},
        {"mtp.layers.0.mlp.experts.down_proj", "ffn_down_exps.weight"},
        {"mtp.layers.0.mlp.experts.down_proj.weight", "ffn_down_exps.weight"},
        {"mtp.layers.0.mlp.experts.gate_proj", "ffn_gate_exps.weight"},
        {"mtp.layers.0.mlp.experts.up_proj", "ffn_up_exps.weight"},
        {"mtp.layers.0.mlp.shared_expert_gate.weight", "ffn_gate_inp_shexp.weight"},
        {"mtp.layers.0.mlp.shared_expert.gate_proj.weight", "ffn_gate_shexp.weight"},
        {"mtp.layers.0.mlp.shared_expert.up_proj.weight", "ffn_up_shexp.weight"},
        {"mtp.layers.0.mlp.shared_expert.down_proj.weight", "ffn_down_shexp.weight"},
        {"mtp.layers.0.mlp.shared_expert.gate_up_proj.weight", "ffn_gate_up_shexp.weight"},
    };
    constexpr std::string_view prefix = "blk.40.";
    if (name.starts_with("mtp.")) {
        for (const auto& [hf, gguf] : names)
            if (name == hf) return std::string(prefix) + std::string(gguf);
    } else if (name.starts_with(prefix)) {
        const auto suffix = name.substr(prefix.size());
        for (const auto& pair : names)
            if (pair.second == suffix) return std::string(name);
        // Canonical fused GGUF weights and split GGUF indexer.
        for (const auto* extra : {"nextn.eh_proj.weight", "hc_attn_down_inject.weight",
                                 "hc_ffn_down_inject.weight", "indexer.q_proj.weight", "indexer.k_proj.weight"})
            if (suffix == extra) return std::string(name);
    }
    return {};
}

class SafetensorsSet {
public:
    std::string dir_path;
    // XeBit4 external INT8+BF16 PLE n-gram binary (ngram_int8_row128.bin)
    std::string ple_bin_path;
    PleNgramBinHeader ple_header;
    bool has_ple_bin = false;
    // BF16 direct 128-shard PLE table inside safetensors shards
    PleShardedTable ple_sharded;
    bool has_ple_sharded = false;

    ModelConfig cfg;
    std::vector<std::unique_ptr<MappedFile>> shards;
    std::unordered_map<std::string, SFTensorInfo> tensors;
    Qwen4MtpWeights mtp_override;

    size_t load_mtp_override(const std::string& path);
    static Qwen4MtpWeights read_mtp_override(const std::string& path);

    explicit SafetensorsSet(const std::string& model_dir, const std::string& ple_override = "")
        : dir_path(model_dir) {
        namespace fs = std::filesystem;
        const fs::path root(model_dir);
        if (!fs::is_directory(root)) {
            throw std::runtime_error("SafetensorsSet: not a directory: " + model_dir);
        }

        // 1. Parse config.json and detect XeBit4 vs unquantized BF16 checkpoint
        const JsonVal root_cfg = parse_json_file((root / "config.json").string());
        const JsonVal& tc = root_cfg.find("text_config") ? *root_cfg.find("text_config") : root_cfg;
        bool is_xebit4 = false;
        int had_blk = 128;
        int had_sd = 101;
        const JsonVal* sha_map = nullptr;
        if (const JsonVal* qc = root_cfg.find("quantization_config"); qc && qc->is_obj()) {
            const std::string fmt_ver = qc->find("format_version") ? qc->find("format_version")->as_str() : "";
            if (fmt_ver != "xebit_qwen4/1") {
                throw std::runtime_error("SafetensorsSet: unsupported format_version '" + fmt_ver +
                                         "' (expected 'xebit_qwen4/1' or unquantized BF16)");
            }
            const int gsize = static_cast<int>(qc->find("group_size") ? qc->find("group_size")->as_int(0) : 0);
            if (gsize != 16) {
                throw std::runtime_error("SafetensorsSet: unsupported group_size=" + std::to_string(gsize) + " (expected 16)");
            }
            had_blk = static_cast<int>(qc->find("had_block") ? qc->find("had_block")->as_int(128) : 128);
            had_sd  = static_cast<int>(qc->find("had_seed")  ? qc->find("had_seed")->as_int(101)  : 101);
            if (had_blk != 128 && had_blk != 64) {
                throw std::runtime_error("SafetensorsSet: unsupported had_block=" + std::to_string(had_blk));
            }
            // Fail-closed verify EVERY hadamard_sign_sha256 entry!
            sha_map = qc->find("hadamard_sign_sha256");
            if (!sha_map || !sha_map->is_obj() || sha_map->obj.empty()) {
                throw std::runtime_error("SafetensorsSet: missing hadamard_sign_sha256 in quantization_config");
            }
            for (const auto& [k_str, exp_v] : sha_map->obj) {
                int k_dim = 0;
                const auto res = std::from_chars(k_str.data(), k_str.data() + k_str.size(), k_dim);
                if (res.ec != std::errc{} || res.ptr != k_str.data() + k_str.size())
                    throw std::runtime_error("Invalid hadamard_sign_sha256 dimension: " + k_str);
                const std::string got = xebit4_sign_sha256(k_dim, had_sd);
                if (got != exp_v.as_str()) {
                    throw std::runtime_error("SafetensorsSet: hadamard_sign_sha256 MISMATCH for K=" + k_str +
                                             " (expected " + exp_v.as_str() + ", got " + got + ")");
                }
            }
            is_xebit4 = true;
        }

        // 2. Discover and mmap safetensors shards (mark PLE-containing shards MADV_RANDOM to avoid 41GB page-cache thrash)
        map_shards(root);
        if (is_xebit4) {
            for (const auto& [name, q] : tensors) {
                if (!name.ends_with(".q_pack")) continue;
                const std::string prefix = name.substr(0, name.size() - 7);
                const auto& u = require(prefix + ".u_pack");
                const auto& d = require(prefix + ".d_row");
                const size_t rank = q.shape.size();
                if ((rank != 2 && rank != 3) || q.dtype != "I32" ||
                    u.dtype != "U16" || d.dtype != "F32")
                    throw std::runtime_error("Invalid XeBit4 component rank or dtype: " + prefix);
                const int64_t packed_k = q.shape[rank - 2];
                if (packed_k <= 0 || packed_k > std::numeric_limits<int>::max() / 8 || packed_k % 8 != 0 ||
                    q.shape.back() <= 0 || (rank == 3 && q.shape.front() <= 0))
                    throw std::runtime_error("Invalid XeBit4 dimensions: " + prefix);
                auto expected = q.shape;
                expected[rank - 2] /= 8;
                if (u.shape != expected) throw std::runtime_error("XeBit4 U shape mismatch: " + prefix);
                expected.erase(expected.end() - 2);
                if (d.shape != expected) throw std::runtime_error("XeBit4 D shape mismatch: " + prefix);
                if (!sha_map->find(std::to_string(packed_k * 8)))
                    throw std::runtime_error("Missing hadamard_sign_sha256 for " + prefix);
            }
        }

        // 3. Populate ModelConfig
        cfg.arch = "qwen4exp";
        cfg.name = fs::path(model_dir).filename().string();
        if (cfg.name.empty()) cfg.name = is_xebit4 ? "Qwen4-XeBit4" : "Qwen4-BF16";
        cfg.is_xebit4_hf = is_xebit4;
        cfg.is_bf16_hf   = !is_xebit4;
        cfg.hf_gdn_grouped = true;
        cfg.had_seed = had_sd;
        cfg.had_block = had_blk;

        const int n_trunk = static_cast<int>(tc.require("num_hidden_layers").as_int());
        const int cfg_mtp = static_cast<int>(tc.find("mtp_num_hidden_layers") ? tc.find("mtp_num_hidden_layers")->as_int(0) : 0);
        const bool has_mtp_weights =
            (find("mtp.fc_embedding.weight") != nullptr || has_xebit4("mtp.fc_embedding")) &&
            (find("mtp.fc_hidden.weight") != nullptr || has_xebit4("mtp.fc_hidden")) &&
            (find("mtp.layers.0.self_attn.q_proj.weight") != nullptr || has_xebit4("mtp.layers.0.self_attn.q_proj"));
        const int n_mtp = (cfg_mtp > 0 && has_mtp_weights) ? 1 : 0;
        cfg.nextn_predict_layers = n_mtp;
        cfg.n_layers = n_trunk + n_mtp;
        cfg.n_embd   = static_cast<int>(tc.require("hidden_size").as_int());
        cfg.n_heads  = static_cast<int>(tc.require("num_attention_heads").as_int());
        cfg.n_kv_heads = static_cast<int>(tc.require("num_key_value_heads").as_int());
        cfg.head_dim = static_cast<int>(tc.require("head_dim").as_int());
        cfg.vocab_size = static_cast<int>(tc.require("vocab_size").as_int());
        cfg.max_ctx_train = static_cast<int>(tc.find("max_position_embeddings") ? tc.find("max_position_embeddings")->as_int(1048576) : 1048576);
        cfg.rms_eps = static_cast<float>(tc.find("rms_norm_eps") ? tc.find("rms_norm_eps")->as_double(1e-6) : 1e-6);

        double prf = tc.find("partial_rotary_factor") ? tc.find("partial_rotary_factor")->as_double(0.25) : 0.25;
        double rtheta = 10000000.0;
        if (const JsonVal* rp = tc.find("rope_parameters")) {
            if (const JsonVal* v = rp->find("rope_theta")) rtheta = v->as_double(rtheta);
            if (const JsonVal* v = rp->find("partial_rotary_factor")) prf = v->as_double(prf);
            // Wave-16O Track B: Qwen4 3D M-RoPE sections (HF text_config.rope_parameters.mrope_section, [11, 11, 10]),
            // padded to ggml's four sections like gguf.hpp's <arch>.rope.dimension_sections ([11, 11, 10, 0]).
            if (const JsonVal* v = rp->find("mrope_section"); v && v->is_arr() && !v->arr.empty()) {
                cfg.rope_sections.clear();
                cfg.rope_sections.reserve(std::max<size_t>(v->arr.size(), 4));
                for (const JsonVal& s : v->arr) cfg.rope_sections.push_back(static_cast<int>(s.as_int(0)));
                while (cfg.rope_sections.size() < 4) cfg.rope_sections.push_back(0);
            }
        }
        cfg.rope_theta = static_cast<float>(rtheta);
        cfg.rope_dim = static_cast<int>(std::lround(static_cast<double>(cfg.head_dim) * prf));
        cfg.rope_neox = true;

        cfg.expert_count = static_cast<int>(tc.find("num_experts") ? tc.find("num_experts")->as_int(0) : 0);
        cfg.expert_used_count = static_cast<int>(tc.find("num_experts_per_tok") ? tc.find("num_experts_per_tok")->as_int(0) : 0);
        cfg.expert_ff_len = static_cast<int>(tc.find("moe_intermediate_size") ? tc.find("moe_intermediate_size")->as_int(0) : 0);
        cfg.expert_shared_ff_len = static_cast<int>(tc.find("shared_expert_intermediate_size") ? tc.find("shared_expert_intermediate_size")->as_int(0) : 0);
        cfg.n_ff = cfg.expert_ff_len;
        cfg.expert_weights_scale = 1.0f;

        cfg.hc_mult = static_cast<int>(tc.find("hc_count") ? tc.find("hc_count")->as_int(4) : 4);
        cfg.hc_low_rank = static_cast<int>(tc.find("hc_lowrank") ? tc.find("hc_lowrank")->as_int(256) : 256);

        if (const JsonVal* interval = tc.find("full_attention_interval"); interval && !interval->is_null())
            cfg.set_full_attn_interval(interval->as_int());
        cfg.ssm_conv_kernel = static_cast<int>(tc.find("linear_conv_kernel_dim") ? tc.find("linear_conv_kernel_dim")->as_int(4) : 4);
        cfg.ssm_state_size = static_cast<int>(tc.find("linear_key_head_dim") ? tc.find("linear_key_head_dim")->as_int(128) : 128);
        cfg.ssm_group_count = static_cast<int>(tc.find("linear_num_key_heads") ? tc.find("linear_num_key_heads")->as_int(16) : 16);
        cfg.ssm_time_step_rank = static_cast<int>(tc.find("linear_num_value_heads") ? tc.find("linear_num_value_heads")->as_int(32) : 32);
        cfg.ssm_inner_size = cfg.ssm_time_step_rank * static_cast<int>(tc.find("linear_value_head_dim") ? tc.find("linear_value_head_dim")->as_int(128) : 128);

        cfg.indexer_n_head = static_cast<int>(tc.find("indexer_n_heads") ? tc.find("indexer_n_heads")->as_int(4) : 4);
        cfg.indexer_head_dim = static_cast<int>(tc.find("indexer_head_dim") ? tc.find("indexer_head_dim")->as_int(128) : 128);
        cfg.indexer_kpool = static_cast<int>(tc.find("indexer_compress_ratio") ? tc.find("indexer_compress_ratio")->as_int(4) : 4);
        cfg.indexer_top_k = static_cast<int>(tc.find("indexer_budget") ? tc.find("indexer_budget")->as_int(2048) : 2048);

        // Layer types & PLE detection (authoritative from safetensors tensor presence!)
        cfg.layer_is_recurrent.assign(static_cast<size_t>(cfg.n_layers), false);
        cfg.layer_is_ple.assign(static_cast<size_t>(cfg.n_layers), false);
        cfg.compress_ratios.assign(static_cast<size_t>(cfg.n_layers), 0);
        int ple_layer_idx = -1;
        const JsonVal* lt = tc.find("layer_types");
        for (int l = 0; l < n_trunk; ++l) {
            bool is_rec = ((l + 1) % cfg.full_attn_interval != 0);
            if (lt && lt->is_arr() && l < static_cast<int>(lt->arr.size())) {
                is_rec = (lt->arr[static_cast<size_t>(l)].as_str() == "linear_attention");
            }
            cfg.layer_is_recurrent[static_cast<size_t>(l)] = is_rec;
            if (!is_rec) cfg.compress_ratios[static_cast<size_t>(l)] = cfg.indexer_kpool;
            const std::string pfx = "model.language_model.layers." + std::to_string(l) + ".";
            if (find(pfx + "ple.key_proj.weight") != nullptr) {
                cfg.layer_is_ple[static_cast<size_t>(l)] = true;
                ple_layer_idx = l;
            }
        }
        for (int l = n_trunk; l < cfg.n_layers; ++l) {
            cfg.layer_is_recurrent[static_cast<size_t>(l)] = false;
            cfg.compress_ratios[static_cast<size_t>(l)] = cfg.indexer_kpool;
        }

        // Token IDs (BOS / EOS / EOT / image)
        cfg.bos_id = static_cast<int32_t>(tc.find("bos_token_id") ? tc.find("bos_token_id")->as_int(248044) : 248044);
        cfg.eos_id = static_cast<int32_t>(tc.find("eos_token_id") ? tc.find("eos_token_id")->as_int(248044) : 248044);
        cfg.eot_id = cfg.eos_id;
        cfg.ple_eos_token_id = cfg.bos_id;
        cfg.ple_image_token_id = static_cast<int>(root_cfg.find("image_token_id") ? root_cfg.find("image_token_id")->as_int(248056) : 248056);

        const fs::path gen_cfg_p = root / "generation_config.json";
        if (fs::is_regular_file(gen_cfg_p)) {
            const JsonVal gc = parse_json_file(gen_cfg_p.string());
            if (const JsonVal* ev = gc.find("eos_token_id")) {
                if (ev->is_arr() && !ev->arr.empty()) {
                    cfg.eos_id = static_cast<int32_t>(ev->arr[0].as_int(cfg.eos_id));
                    if (ev->arr.size() >= 2) cfg.eot_id = static_cast<int32_t>(ev->arr[1].as_int(cfg.eot_id));
                } else if (ev->is_int()) {
                    cfg.eos_id = static_cast<int32_t>(ev->as_int(cfg.eos_id));
                }
            }
        }
        const fs::path tok_cfg_p = root / "tokenizer_config.json";
        if (fs::is_regular_file(tok_cfg_p)) {
            const JsonVal tcj = parse_json_file(tok_cfg_p.string());
            if (const JsonVal* atd = tcj.find("added_tokens_decoder"); atd && atd->is_obj()) {
                for (const auto& [id_str, info] : atd->obj) {
                    const int32_t tid = static_cast<int32_t>(std::stoi(id_str));
                    if (tid >= 0 && tid < cfg.vocab_size) {
                        cfg.control_token_ids.push_back(tid);
                    }
                    if (info.is_obj()) {
                        const JsonVal* c = info.find("content");
                        if (c && c->as_str() == "<|im_end|>") cfg.eos_id = tid;
                        if (c && c->as_str() == "<|endoftext|>") cfg.eot_id = tid;
                    }
                }
            }
        }

        // 4. PLE Table Discovery: external BF16 GGUF (--ple <file.gguf> or ngram_bf16.gguf),
        //    external INT8+BF16 binary (--ple <file.bin> or ngram_int8_row128.bin), OR direct 128-shard BF16 PLE.
        if (ple_layer_idx >= 0) {
            cfg.ple_ngram_size = static_cast<int>(tc.find("ngram_size") ? tc.find("ngram_size")->as_int(3) : 3);
            cfg.ple_heads_per_ngram = static_cast<int>(tc.find("heads_per_ngram") ? tc.find("heads_per_ngram")->as_int(8) : 8);
            cfg.ple_n_heads = (cfg.ple_ngram_size - 1) * cfg.ple_heads_per_ngram; // 16
            cfg.ple_conv_kernel = static_cast<int>(tc.find("ple_conv_kernel_size") ? tc.find("ple_conv_kernel_size")->as_int(4) : 4);
            const int split_parts = static_cast<int>(tc.find("split_ngram_parts") ? tc.find("split_ngram_parts")->as_int(128) : 128);

            const std::string ple_pfx = "model.language_model.layers." + std::to_string(ple_layer_idx) + ".ple.ple_embedding.";
            auto load_checkpoint_ple_meta = [&]() {
                auto read_i64_vec = [&](const std::string& tname) -> std::vector<int64_t> {
                    const SFTensorInfo& ti = require(tname);
                    if (ti.ggml_type != GGML_I64 || (ti.nbytes % 8u) != 0u) {
                        throw std::runtime_error("SafetensorsSet: expected I64 tensor for " + tname);
                    }
                    const size_t cnt = ti.nbytes / 8u;
                    std::vector<int64_t> out(cnt);
                    std::memcpy(out.data(), ti.host_ptr, ti.nbytes);
                    return out;
                };
                const auto mults = read_i64_vec(ple_pfx + "layer_multipliers");
                const auto offs  = read_i64_vec(ple_pfx + "ngram_heads_offsets");
                const auto vszs  = read_i64_vec(ple_pfx + "ngram_heads_vocab_sizes");
                cfg.ple_layer_multipliers.assign(mults.begin(), mults.end());
                cfg.ple_head_offsets.resize(offs.size());
                cfg.ple_head_vocab_sizes.resize(vszs.size());
                auto ple_u32 = [](int64_t v) {
                    if (v < 0 || v > std::numeric_limits<uint32_t>::max())
                        throw std::runtime_error("Invalid sharded PLE head metadata");
                    return static_cast<uint32_t>(v);
                };
                std::transform(offs.begin(), offs.end(), cfg.ple_head_offsets.begin(), ple_u32);
                std::transform(vszs.begin(), vszs.end(), cfg.ple_head_vocab_sizes.begin(), ple_u32);
            };

            std::string ng_path = ple_override;
            if (ng_path.empty()) {
                fs::path bf16_cand = root / "ngram_bf16.gguf";
                fs::path bin_cand  = root / "ngram_int8_row128.bin";
                if (fs::is_regular_file(bf16_cand)) ng_path = bf16_cand.string();
                else if (fs::is_regular_file(bin_cand)) ng_path = bin_cand.string();
            }

            bool ng_is_gguf = false;
            if (!ng_path.empty()) {
                const bool has_gguf_ext = ng_path.size() >= 5 &&
                                          ng_path.compare(ng_path.size() - 5, 5, ".gguf") == 0;
                std::ifstream peek(ng_path, std::ios::binary);
                char magic[4] = {};
                if (peek && peek.read(magic, 4) && std::memcmp(magic, "GGUF", 4) == 0) {
                    ng_is_gguf = true;
                } else if (has_gguf_ext) {
                    throw std::runtime_error("SafetensorsSet: --ple GGUF file missing or invalid magic: " + ng_path);
                }
            }

            if (ng_is_gguf) {
                load_checkpoint_ple_meta();
                GGUFFile ple_gguf(ng_path);
                const TensorInfo& ti = ple_gguf.require("per_layer_token_embd.weight");
                if (ti.type != GGML_BF16 || ti.n_dims != 2 || ti.ne[0] == 0 || ti.ne[1] == 0) {
                    throw std::runtime_error("SafetensorsSet: --ple GGUF must contain 2D BF16 per_layer_token_embd.weight");
                }
                if (ti.ne[0] > static_cast<uint64_t>(std::numeric_limits<int>::max()) ||
                    ti.ne[1] > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
                    throw std::runtime_error("SafetensorsSet: --ple GGUF per_layer_token_embd.weight dimensions overflow");
                }
                // parse_file bounds-checks host_ptr in the owning shard, whose header can differ from the primary.
                if (!ti.file_ptr || !ti.host_ptr)
                    throw std::runtime_error("SafetensorsSet: --ple GGUF tensor has no backing file");
                const uint64_t foff = static_cast<uint64_t>(ti.host_ptr - ti.file_ptr->data);
                const int dim = static_cast<int>(ti.ne[0]);
                const int64_t nr = static_cast<int64_t>(ti.ne[1]);
                const size_t row_bytes = static_cast<size_t>(dim) * 2u;
                const size_t file_sz = ti.file_ptr->size;
                if (foff > file_sz ||
                    static_cast<uint64_t>(nr) > (file_sz - foff) / row_bytes) {
                    throw std::runtime_error("SafetensorsSet: --ple GGUF per_layer_token_embd.weight exceeds file size");
                }
                if (split_parts > 0 && dim != split_parts) {
                    throw std::runtime_error("SafetensorsSet: --ple GGUF row_dim=" + std::to_string(dim) +
                                             " does not match checkpoint split_ngram_parts=" + std::to_string(split_parts));
                }
                for (size_t hi = 0; hi < cfg.ple_head_offsets.size() && hi < cfg.ple_head_vocab_sizes.size(); ++hi) {
                    const uint64_t end_row = static_cast<uint64_t>(cfg.ple_head_offsets[hi]) +
                                             static_cast<uint64_t>(cfg.ple_head_vocab_sizes[hi]);
                    if (end_row > static_cast<uint64_t>(nr)) {
                        throw std::runtime_error("SafetensorsSet: --ple GGUF has too few rows (" + std::to_string(nr) +
                                                 ") for PLE head " + std::to_string(hi) + " (needs " + std::to_string(end_row) + ")");
                    }
                }
                ple_sharded.file_paths = {ti.file_ptr->path};
                ple_sharded.row_dim = dim;
                ple_sharded.row_bytes = row_bytes;
                ple_sharded.shards = {PleShardSpan{0, foff, 0, nr}};
                ple_sharded.total_rows = nr;
                ple_sharded.uniform_rows_per_shard = nr;
                cfg.n_embd_per_layer = dim;
                has_ple_sharded = true;
                has_ple_bin = false;
            } else if (!ng_path.empty() || is_xebit4) {
                if (ng_path.empty()) {
                    throw std::runtime_error("SafetensorsSet: missing ngram_bf16.gguf or ngram_int8_row128.bin (place in model dir or pass --ple <path>)");
                }
                cfg.n_embd_per_layer = split_parts;
                ple_bin_path = ng_path;
                MappedFile ng_hdr_mf(ple_bin_path, /*random_access=*/true);
                ple_header = parse_ple_ngram_bin_header(ng_hdr_mf.data, ng_hdr_mf.size);
                has_ple_bin = true;
                cfg.ple_eos_token_id = static_cast<int>(ple_header.bos_token_id);
                cfg.ple_layer_multipliers = ple_header.multipliers;
                cfg.ple_head_offsets = ple_header.head_offsets;
                cfg.ple_head_vocab_sizes = ple_header.vocab_sizes;
            } else {
                load_checkpoint_ple_meta();

                std::unordered_map<std::string, int> path_to_idx;
                ple_sharded.shards.reserve(static_cast<size_t>(split_parts));
                int64_t running_row = 0;
                bool all_uniform = true;
                int64_t first_n_rows = -1;
                for (int s = 0; s < split_parts; ++s) {
                    const std::string sname = ple_pfx + "ngram_embedding.shard_" + std::to_string(s) + ".weight";
                    const SFTensorInfo& st = require(sname);
                    if (st.ggml_type != GGML_BF16 || st.shape.size() != 2) {
                        throw std::runtime_error("SafetensorsSet: expected 2D BF16 PLE shard for " + sname);
                    }
                    const int64_t nr = st.shape[0];
                    if (nr <= 0 || st.shape[1] <= 0 || nr > std::numeric_limits<int64_t>::max() - running_row)
                        throw std::runtime_error("Invalid PLE shard extent: " + sname);
                    const int dim = static_cast<int>(st.shape[1]);
                    if (s == 0) {
                        ple_sharded.row_dim = dim;
                        ple_sharded.row_bytes = static_cast<size_t>(dim) * 2u;
                        first_n_rows = nr;
                    } else {
                        if (dim != ple_sharded.row_dim) {
                            throw std::runtime_error("SafetensorsSet: PLE shard dim mismatch in " + sname);
                        }
                        if (nr != first_n_rows) all_uniform = false;
                    }
                    const std::string& fpath = st.file_ptr->path;
                    auto it = path_to_idx.find(fpath);
                    int fidx = 0;
                    if (it == path_to_idx.end()) {
                        fidx = static_cast<int>(ple_sharded.file_paths.size());
                        ple_sharded.file_paths.push_back(fpath);
                        path_to_idx.emplace(fpath, fidx);
                    } else {
                        fidx = it->second;
                    }
                    ple_sharded.shards.push_back(PleShardSpan{fidx, st.file_offset, running_row, nr});
                    running_row += nr;
                }
                ple_sharded.total_rows = running_row;
                ple_sharded.uniform_rows_per_shard = all_uniform ? first_n_rows : 0;
                cfg.n_embd_per_layer = ple_sharded.row_dim;
                has_ple_sharded = !ple_sharded.empty();
            }
        }
    }

    // Raw tensor table only (Wave-8B): mmap the shards and parse every tensor header, but do not interpret
    // config.json as a Qwen4 target (no ModelConfig, no XeBit4/PLE discovery). Used for side models such as
    // the DFlash-2 drafter; the caller validates the config and tensor set itself (validate_dflash2_set).
    SafetensorsSet(const std::string& model_dir, RawTensorsOnly)
        : dir_path(model_dir) {
        namespace fs = std::filesystem;
        const fs::path root(model_dir);
        if (!fs::is_directory(root)) {
            throw std::runtime_error("SafetensorsSet: not a directory: " + model_dir);
        }
        map_shards(root);
        cfg.name = root.filename().string();
    }

    const SFTensorInfo* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

    const SFTensorInfo& require(const std::string& name) const {
        const SFTensorInfo* t = find(name);
        if (!t) throw std::runtime_error("Missing required safetensors tensor: " + name);
        return *t;
    }

    bool has_xebit4(const std::string& prefix) const {
        return find(prefix + ".q_pack") != nullptr &&
               find(prefix + ".u_pack") != nullptr &&
               find(prefix + ".d_row")  != nullptr;
    }

private:
    void map_shards(const std::filesystem::path& root) {
        namespace fs = std::filesystem;
        std::vector<std::string> shard_names;
        std::unordered_map<std::string, std::string> weight_map;
        const fs::path idx_path = root / "model.safetensors.index.json";
        if (fs::is_regular_file(idx_path)) {
            const JsonVal idx = parse_json_file(idx_path.string());
            const JsonVal& wm = idx.require("weight_map");
            if (!wm.is_obj() || wm.obj.empty()) throw std::runtime_error("Safetensors invalid weight_map");
            std::map<std::string, bool> seen;
            for (const auto& [tname, sfv] : wm.obj) {
                const std::string& sfn = sfv.as_str();
                if (sfn.empty())
                    throw std::runtime_error("Safetensors invalid shard path for " + tname);
                seen[sfn] = true;
                weight_map.emplace(tname, sfn);
            }
            for (const auto& [sfn, _] : seen) shard_names.push_back(sfn);
        } else {
            shard_names.push_back("model.safetensors");
        }

        shards.reserve(shard_names.size());
        for (const auto& sfn : shard_names) {
            // Keep sequential read-ahead during weight load; runtime PLE reader opens its own MADV_RANDOM mmap!
            auto mf = std::make_unique<MappedFile>((root / sfn).string(), /*random_access=*/false);
            parse_safetensors_shard(*mf, sfn, weight_map, tensors);
            shards.push_back(std::move(mf));
        }

        if (!weight_map.empty() && tensors.size() != weight_map.size())
            throw std::runtime_error("Safetensors index references missing tensors");
    }

    static uint32_t sf_dtype_to_ggml(const std::string& dt) {
        if (dt == "BF16") return GGML_BF16;
        if (dt == "F32")  return GGML_F32;
        if (dt == "F16")  return GGML_F16;
        if (dt == "I32")  return GGML_I32;
        if (dt == "I64")  return GGML_I64;
        if (dt == "U16" || dt == "I16") return GGML_I16;
        if (dt == "I8" || dt == "U8") return GGML_I8;
        throw std::runtime_error("Unsupported safetensors dtype: " + dt);
    }

    static void parse_safetensors_shard(const MappedFile& mf, const std::string& shard,
                                const std::unordered_map<std::string, std::string>& weight_map,
                                std::unordered_map<std::string, SFTensorInfo>& tensors,
                                bool mtp_only = false) {
        if (mf.size < 8u) throw std::runtime_error("Safetensors file too small: " + mf.path);
        uint64_t hlen = 0;
        std::memcpy(&hlen, mf.data, 8);
        if (hlen > mf.size - 8u || hlen > (256ull << 20)) {
            throw std::runtime_error("Safetensors invalid header length in: " + mf.path);
        }
        const size_t data_base = 8u + static_cast<size_t>(hlen);
        const JsonVal hdr = parse_json(std::string_view(reinterpret_cast<const char*>(mf.data + 8u), static_cast<size_t>(hlen)));
        if (!hdr.is_obj()) throw std::runtime_error("Safetensors header is not a JSON object");
        for (const auto& [name, val] : hdr.obj) {
            if (name == "__metadata__") continue;
            if (mtp_only && qwen4_mtp_tensor_name(name).empty()) continue;
            if (!weight_map.empty()) {
                auto it = weight_map.find(name);
                if (it == weight_map.end() || it->second != shard)
                    throw std::runtime_error("Safetensors incorrect index assignment: " + name + " in " + shard);
            }
            SFTensorInfo ti;
            ti.name = name;
            ti.dtype = val.require("dtype").as_str();
            ti.ggml_type = sf_dtype_to_ggml(ti.dtype);
            const JsonVal& sh = val.require("shape");
            if (!sh.is_arr()) throw std::runtime_error("Invalid safetensors shape: " + name);
            size_t bytes = (ti.ggml_type == GGML_I64) ? 8u : (ti.ggml_type == GGML_I8) ? 1u :
                           (ti.ggml_type == GGML_I16) ? 2u : ggml_block_bytes(ti.ggml_type);
            for (const auto& d : sh.arr) {
                if (!d.is_int() || d.i < 0 || d.i > std::numeric_limits<int>::max())
                    throw std::runtime_error("Unsupported safetensors dimension: " + name);
                const size_t dim = static_cast<size_t>(d.i);
                if (dim && bytes > std::numeric_limits<size_t>::max() / dim)
                    throw std::runtime_error("Safetensors byte count overflow: " + name);
                bytes *= dim;
                ti.shape.push_back(d.i);
            }
            const JsonVal& offs = val.require("data_offsets");
            if (!offs.is_arr() || offs.arr.size() != 2 || !offs.arr[0].is_int() || offs.arr[0].i < 0 ||
                !offs.arr[1].is_int() || offs.arr[1].i < 0) {
                throw std::runtime_error("Safetensors invalid data_offsets for: " + name);
            }
            const uint64_t s0 = static_cast<uint64_t>(offs.arr[0].as_int());
            const uint64_t s1 = static_cast<uint64_t>(offs.arr[1].as_int());
            if (s1 < s0 || s1 > mf.size - data_base || bytes != s1 - s0) {
                throw std::runtime_error("Safetensors data_offsets out of bounds for: " + name);
            }
            ti.file_offset = static_cast<uint64_t>(data_base) + s0;
            ti.host_ptr = mf.data + data_base + static_cast<size_t>(s0);
            ti.nbytes   = static_cast<size_t>(s1 - s0);
            ti.file_ptr = &mf;
            if (!tensors.emplace(name, std::move(ti)).second) throw std::runtime_error("Duplicate tensor: " + name);
        }
    }
};

inline Qwen4MtpWeights SafetensorsSet::read_mtp_override(const std::string& path) {
    namespace fs = std::filesystem;
    const fs::path root(path);
    std::vector<fs::path> sf_files, gguf_files;
    std::unordered_map<std::string, std::string> indexed_mtp;
    if (fs::is_directory(root) && fs::is_regular_file(root / "model.safetensors.index.json")) {
        // Official 1207 indexes still list thirty trunk shards in a drafter-only
        // checkout. Validate assignments and completeness for the MTP subset.
        const auto index = parse_json_file((root / "model.safetensors.index.json").string());
        const auto& entries = index.require("weight_map");
        if (!entries.is_obj()) throw std::runtime_error("--mtp-weights: invalid HF weight_map in " + path);
        for (const auto& [name, value] : entries.obj) {
            if (qwen4_mtp_tensor_name(name).empty()) continue;
            const fs::path shard = value.as_str();
            if (shard != shard.filename() || shard.extension() != ".safetensors")
                throw std::runtime_error("--mtp-weights: invalid HF shard path for " + name);
            indexed_mtp.emplace(name, shard.string());
            sf_files.push_back(root / shard);
        }
        std::sort(sf_files.begin(), sf_files.end());
        sf_files.erase(std::unique(sf_files.begin(), sf_files.end()), sf_files.end());
    } else if (fs::is_directory(root)) {
        // Unindexed directories also work. Retain only maps containing MTP tensors.
        for (const auto& entry : fs::directory_iterator(root)) {
            if (!entry.is_regular_file()) continue;
            if (entry.path().extension() == ".safetensors") sf_files.push_back(entry.path());
            if (entry.path().extension() == ".gguf") gguf_files.push_back(entry.path());
        }
        std::sort(sf_files.begin(), sf_files.end());
    } else if (!fs::is_regular_file(root)) {
        throw std::runtime_error("--mtp-weights path does not exist or is not a regular file: " + path);
    } else if (root.extension() == ".gguf") {
        gguf_files.push_back(root);
    } else if (root.extension() == ".safetensors") {
        sf_files.push_back(root);
    } else {
        throw std::runtime_error("--mtp-weights expects a .gguf or .safetensors file or directory: " + path);
    }

    Qwen4MtpWeights weights;
    if (sf_files.empty() && !gguf_files.empty()) {
        if (gguf_files.size() != 1)
            throw std::runtime_error("--mtp-weights: select one GGUF file from " + path);
        weights.gguf_source = std::make_unique<GGUFFile>(gguf_files.front().string(), GGUFFile::SingleFileOnly{});
        auto& source = weights.gguf_source->tensors;
        std::erase_if(source, [](const auto& entry) {
            return !entry.first.starts_with("blk.40.") || qwen4_mtp_tensor_name(entry.first).empty();
        });
        weights.tensors = std::move(source);
    }
    for (const auto& file : sf_files) {
        auto map = std::make_unique<MappedFile>(file.string());
        std::unordered_map<std::string, SFTensorInfo> source;
        parse_safetensors_shard(*map, file.filename().string(), indexed_mtp, source, true);
        if (source.empty()) continue;
        for (const auto& [name, sf] : source) {
            const bool hf_layout = name.starts_with("mtp.");
            if (!weights.tensors.empty() && weights.hf_layout != hf_layout)
                throw std::runtime_error("--mtp-weights: mixed HF and GGUF norm conventions in " + path);
            weights.hf_layout = hf_layout;
            if (sf.shape.empty() || sf.shape.size() > 4 || sf.nbytes == 0 ||
                (sf.ggml_type != GGML_F32 && sf.ggml_type != GGML_BF16 && sf.ggml_type != GGML_F16))
                throw std::runtime_error("--mtp-weights: unsupported MTP tensor dtype or dimensions: " + name);
            TensorInfo view;
            view.name = qwen4_mtp_tensor_name(name);
            view.n_dims = static_cast<uint32_t>(sf.shape.size());
            std::reverse_copy(sf.shape.begin(), sf.shape.end(), view.ne);
            view.type = sf.ggml_type;
            view.offset = sf.file_offset;
            view.nbytes = sf.nbytes;
            view.host_ptr = sf.host_ptr;
            view.file_ptr = map.get();
            if (!weights.tensors.emplace(view.name, view).second)
                throw std::runtime_error("--mtp-weights: duplicate MTP tensor " + view.name);
        }
        weights.shards.push_back(std::move(map));
    }
    if (!indexed_mtp.empty() && indexed_mtp.size() != weights.tensors.size())
        throw std::runtime_error("--mtp-weights: HF index references missing MTP tensors in " + path);
    if (weights.tensors.empty())
        throw std::runtime_error("--mtp-weights: no valid Qwen4 blk.40 / mtp tensors found in " + path);
    return weights;
}

inline size_t validate_mtp_override(const std::string& path) {
    return SafetensorsSet::read_mtp_override(path).tensors.size();
}

inline ModelConfig qwen4_config_with_mtp(const ModelConfig& base) {
    if (base.arch != "qwen4exp" || (base.n_layers != 40 && base.n_layers != 41) ||
        base.nextn_predict_layers < 0 || base.nextn_predict_layers > 1 || base.n_trunk_layers() < 40)
        throw std::runtime_error("--mtp-weights requires a qwen4exp model with 40 trunk layers");
    ModelConfig cfg = base;
    cfg.n_layers = 41;
    cfg.nextn_predict_layers = 1;
    cfg.layer_is_recurrent.resize(41, false);
    cfg.layer_is_recurrent[40] = false;
    cfg.layer_is_ple.resize(41, false);
    cfg.layer_is_ple[40] = false;
    cfg.compress_ratios.resize(41, cfg.indexer_kpool);
    if (!cfg.layer_is_swa.empty()) cfg.layer_is_swa.resize(41, false);
    if (!cfg.layer_kv_heads.empty()) cfg.layer_kv_heads.resize(41, cfg.n_kv_heads);
    return cfg;
}

inline size_t GGUFFile::load_mtp_override(const std::string& path) {
    auto next_cfg = qwen4_config_with_mtp(cfg);
    auto next = SafetensorsSet::read_mtp_override(path);
    auto replacement = next.tensors;
    tensors.reserve(tensors.size() + replacement.size());
    std::erase_if(tensors, [](const auto& entry) { return entry.first.starts_with("blk.40."); });
    tensors.merge(replacement);
    mtp_override = std::move(next);
    cfg = std::move(next_cfg);
    return mtp_override.tensors.size();
}

inline size_t SafetensorsSet::load_mtp_override(const std::string& path) {
    auto next_cfg = qwen4_config_with_mtp(cfg);
    auto next = read_mtp_override(path);
    std::erase_if(tensors, [](const auto& entry) {
        return entry.first.starts_with("mtp.") || entry.first.starts_with("blk.40.");
    });
    mtp_override = std::move(next);
    cfg = std::move(next_cfg);
    return mtp_override.tensors.size();
}

// -----------------------------------------------------------------------------
// 6. Wave-8B: Qwen4 DFlash-2 drafter detection + fail-closed config/tensor validation
//    (Qwen4-35B-A3B-Dflash2: 81 BF16 tensors, 395,158,784 parameters, architectures[0] = DFlash2DraftModel).
//    Every field the native drafter hard-codes is checked; anything unexpected throws.
// -----------------------------------------------------------------------------
inline bool is_dflash2_dir(const std::string& path) {
    namespace fs = std::filesystem;
    std::error_code ec;
    if (!fs::is_directory(path, ec)) return false;
    const fs::path cfg_p = fs::path(path) / "config.json";
    if (!fs::is_regular_file(cfg_p, ec)) return false;
    try {
        const JsonVal c = parse_json_file(cfg_p.string());
        const JsonVal* a = c.find("architectures");
        if (!a || !a->is_arr() || a->arr.empty()) return false;
        return a->arr[0].as_str() == "DFlash2DraftModel";
    } catch (const std::exception&) {
        return false;
    }
}

struct DFlash2Config {
    int hidden = 0;
    int intermediate = 0;
    int n_layers = 0;
    int n_heads = 0;
    int n_kv_heads = 0;
    int head_dim = 0;
    int vocab = 0;
    int block_size = 0;
    int mask_token_id = -1;
    int sliding_window = 0;
    int conv_k = 0;
    int conv_g = 0;
    int sel_rank = 0;
    int sel_topk = 0;
    float rms_eps = 0.0f;
    double rope_theta = 0.0;
    std::vector<int> target_layer_ids;
    size_t n_tensors = 0;
    uint64_t n_params = 0;
};

// Expected values for the Qwen4 native drafter (b70::qdf2). Kept here so the CPU test and the runtime
// share one definition.
struct DFlash2Expect {
    int hidden = 2048;
    int intermediate = 6144;
    int n_layers = 5;
    int n_heads = 16;
    int n_kv_heads = 2;
    int head_dim = 128;
    int vocab = 248320;
    int block_size = 8;
    int mask_token_id = 248077;
    int sliding_window = 2048;
    int conv_k = 2;
    int conv_g = 16;
    int sel_rank = 256;
    int sel_topk = 16;
    double rms_eps = 1e-6;
    double rope_theta = 1e7;
    size_t n_tensors = 81;
    uint64_t n_params = 395158784ull;
};

inline DFlash2Config validate_dflash2_set(const SafetensorsSet& st, const DFlash2Expect& want = DFlash2Expect{}) {
    namespace fs = std::filesystem;
    auto fail = [](const std::string& why) -> std::runtime_error {
        return std::runtime_error("DFlash-2 drafter validation failed: " + why);
    };
    const JsonVal c = parse_json_file((fs::path(st.dir_path) / "config.json").string());
    if (!c.is_obj()) throw fail("config.json is not an object");

    auto req = [&](const JsonVal& o, const char* key) -> const JsonVal& {
        const JsonVal* v = o.find(key);
        if (!v) throw fail(std::string("missing config key '") + key + "'");
        return *v;
    };
    auto req_int = [&](const JsonVal& o, const char* key, int64_t expect) -> int {
        const JsonVal& v = req(o, key);
        if (!v.is_int() || v.as_int() != expect)
            throw fail(std::string("config '") + key + "' must be " + std::to_string(expect));
        return static_cast<int>(v.as_int());
    };
    auto req_num = [&](const JsonVal& o, const char* key, double expect) -> double {
        const JsonVal& v = req(o, key);
        const double d = v.as_double(std::numeric_limits<double>::quiet_NaN());
        if (!v.is_num() || !(std::fabs(d - expect) <= 1e-12 * std::max(1.0, std::fabs(expect))))
            throw fail(std::string("config '") + key + "' has an unexpected value");
        return d;
    };
    auto req_bool = [&](const JsonVal& o, const char* key, bool expect) {
        const JsonVal& v = req(o, key);
        if (!v.is_bool() || v.as_bool() != expect)
            throw fail(std::string("config '") + key + "' must be " + (expect ? "true" : "false"));
    };
    auto req_str = [&](const JsonVal& o, const char* key, const char* expect) {
        const JsonVal& v = req(o, key);
        if (!v.is_str() || v.as_str() != expect)
            throw fail(std::string("config '") + key + "' must be '" + expect + "'");
    };
    auto opt_bool = [&](const JsonVal& o, const char* key, bool expect) {
        if (const JsonVal* v = o.find(key)) {
            if (!v->is_bool() || v->as_bool() != expect)
                throw fail(std::string("config '") + key + "' must be " + (expect ? "true" : "false"));
        }
    };
    auto opt_num = [&](const JsonVal& o, const char* key, double expect) {
        if (const JsonVal* v = o.find(key)) {
            const double d = v->as_double(std::numeric_limits<double>::quiet_NaN());
            if (!v->is_num() || !(std::fabs(d - expect) <= 1e-12 * std::max(1.0, std::fabs(expect))))
                throw fail(std::string("config '") + key + "' has an unexpected value");
        }
    };
    auto req_null = [&](const JsonVal& o, const char* key) {
        if (const JsonVal* v = o.find(key); v && !v->is_null())
            throw fail(std::string("config '") + key + "' must be null or absent");
    };

    DFlash2Config out;
    {
        const JsonVal& a = req(c, "architectures");
        if (!a.is_arr() || a.arr.size() != 1 || a.arr[0].as_str() != "DFlash2DraftModel")
            throw fail("architectures must be [\"DFlash2DraftModel\"]");
    }
    out.hidden       = req_int(c, "hidden_size", want.hidden);
    out.intermediate = req_int(c, "intermediate_size", want.intermediate);
    out.n_layers     = req_int(c, "num_hidden_layers", want.n_layers);
    out.n_heads      = req_int(c, "num_attention_heads", want.n_heads);
    out.n_kv_heads   = req_int(c, "num_key_value_heads", want.n_kv_heads);
    out.head_dim     = req_int(c, "head_dim", want.head_dim);
    out.vocab        = req_int(c, "vocab_size", want.vocab);
    if (const JsonVal* dv = c.find("draft_vocab_size"); dv && (!dv->is_int() || dv->as_int() != want.vocab))
        throw fail("draft_vocab_size must equal vocab_size");
    out.rms_eps = static_cast<float>(req_num(c, "rms_norm_eps", want.rms_eps));
    req_str(c, "hidden_act", "silu");
    req_bool(c, "is_causal", true);
    req_bool(c, "use_gemma_norm", false);
    req_bool(c, "attention_bias", false);
    opt_bool(c, "attention_sink_bias", false);
    opt_bool(c, "is_neox_style", true);
    opt_bool(c, "rope_is_neox_style", true);
    if (!c.find("is_neox_style") && !c.find("rope_is_neox_style")) throw fail("missing is_neox_style");
    out.sliding_window = req_int(c, "sliding_window", want.sliding_window);
    {
        const JsonVal& lt = req(c, "layer_types");
        if (!lt.is_arr() || static_cast<int>(lt.arr.size()) != want.n_layers) throw fail("layer_types length");
        for (const auto& v : lt.arr)
            if (v.as_str() != "sliding_attention") throw fail("every layer must be sliding_attention");
    }
    // RoPE: theta 1e7, full rotary, default type, no FoPE; checked wherever the config states it.
    bool theta_seen = false;
    if (c.find("rope_theta")) { out.rope_theta = req_num(c, "rope_theta", want.rope_theta); theta_seen = true; }
    opt_num(c, "partial_rotary_factor", 1.0);
    for (const char* sub : {"rope_scaling", "rope_parameters"}) {
        const JsonVal* rs = c.find(sub);
        if (!rs || rs->is_null()) continue;
        if (!rs->is_obj()) throw fail(std::string(sub) + " must be an object");
        if (rs->find("rope_theta")) { out.rope_theta = req_num(*rs, "rope_theta", want.rope_theta); theta_seen = true; }
        opt_num(*rs, "partial_rotary_factor", 1.0);
        opt_bool(*rs, "use_fope", false);
        if (const JsonVal* rt = rs->find("rope_type"); rt && rt->as_str() != "default")
            throw fail(std::string(sub) + ".rope_type must be 'default'");
    }
    if (!theta_seen) throw fail("missing rope_theta");

    const JsonVal& dc = req(c, "dflash_config");
    if (!dc.is_obj()) throw fail("dflash_config must be an object");
    out.block_size = req_int(dc, "block_size", want.block_size);
    if (const JsonVal* bs = c.find("block_size"); bs && (!bs->is_int() || bs->as_int() != want.block_size))
        throw fail("top-level block_size mismatch");
    out.mask_token_id = req_int(dc, "mask_token_id", want.mask_token_id);
    req_str(dc, "attention_mode", "gqa");
    out.conv_k   = req_int(dc, "conv_kernel_size", want.conv_k);
    out.conv_g   = req_int(dc, "conv_group_size", want.conv_g);
    out.sel_rank = req_int(dc, "selector_rank", want.sel_rank);
    out.sel_topk = req_int(dc, "selector_top_k", want.sel_topk);
    req_num(dc, "output_multiplier", 1.0);
    req_null(dc, "final_logit_softcapping");
    req_null(dc, "projector_type");
    req_null(dc, "attention_value_scale");
    opt_bool(dc, "attention_sink_bias", false);
    {
        const JsonVal& tl = req(dc, "target_layer_ids");
        if (!tl.is_arr() || tl.arr.size() != 5u) throw fail("target_layer_ids must list 5 layers");
        int prev = -1;
        for (const auto& v : tl.arr) {
            if (!v.is_int() || v.as_int() <= prev || v.as_int() > 1024) throw fail("target_layer_ids must be ascending");
            prev = static_cast<int>(v.as_int());
            out.target_layer_ids.push_back(prev);
        }
    }

    // Tensor set: exact names, BF16, exact shapes, exact parameter total.
    std::vector<std::pair<std::string, std::vector<int64_t>>> spec;
    const int64_t E = want.hidden, F = want.intermediate, HD = want.head_dim;
    const int64_t QD = static_cast<int64_t>(want.n_heads) * HD, KVD = static_cast<int64_t>(want.n_kv_heads) * HD;
    const int64_t NG = E / want.conv_g;
    const int64_t CPROJ = 2 * static_cast<int64_t>(want.conv_k) * NG;
    spec.push_back({"fc.weight", {E, 5 * E}});
    spec.push_back({"hidden_norm.weight", {E}});
    spec.push_back({"norm.weight", {E}});
    for (int l = 0; l < want.n_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        spec.push_back({p + "input_layernorm.weight", {E}});
        spec.push_back({p + "post_attention_layernorm.weight", {E}});
        spec.push_back({p + "attention_conv.base_kernel", {2, want.conv_k, E}});
        spec.push_back({p + "attention_conv.kernel_projection.weight", {CPROJ, E}});
        spec.push_back({p + "mlp_conv.base_kernel", {2, want.conv_k, E}});
        spec.push_back({p + "mlp_conv.kernel_projection.weight", {CPROJ, E}});
        spec.push_back({p + "self_attn.q_proj.weight", {QD, E}});
        spec.push_back({p + "self_attn.k_proj.weight", {KVD, E}});
        spec.push_back({p + "self_attn.v_proj.weight", {KVD, E}});
        spec.push_back({p + "self_attn.o_proj.weight", {E, QD}});
        spec.push_back({p + "self_attn.q_norm.weight", {HD}});
        spec.push_back({p + "self_attn.k_norm.weight", {HD}});
        spec.push_back({p + "mlp.gate_proj.weight", {F, E}});
        spec.push_back({p + "mlp.up_proj.weight", {F, E}});
        spec.push_back({p + "mlp.down_proj.weight", {E, F}});
    }
    spec.push_back({"candidate_selector.hidden_projection.weight", {want.sel_rank, E}});
    spec.push_back({"candidate_selector.predecessor_codebook", {want.vocab, want.sel_rank}});
    spec.push_back({"candidate_selector.successor_codebook", {want.vocab, want.sel_rank}});

    if (st.tensors.size() != spec.size() || spec.size() != want.n_tensors)
        throw fail("expected " + std::to_string(want.n_tensors) + " tensors, found " + std::to_string(st.tensors.size()));
    uint64_t params = 0;
    for (const auto& [name, shape] : spec) {
        const SFTensorInfo* ti = st.find(name);
        if (!ti) throw fail("missing tensor " + name);
        if (ti->dtype != "BF16" || ti->ggml_type != GGML_BF16) throw fail("tensor " + name + " is not BF16");
        if (ti->shape != shape) throw fail("tensor " + name + " has an unexpected shape");
        uint64_t n = 1;
        for (int64_t d : shape) n *= static_cast<uint64_t>(d);
        if (ti->nbytes != n * 2u) throw fail("tensor " + name + " byte size mismatch");
        params += n;
    }
    if (params != want.n_params)
        throw fail("parameter total " + std::to_string(params) + " != " + std::to_string(want.n_params));
    out.n_tensors = spec.size();
    out.n_params = params;
    return out;
}

} // namespace b70
