#pragma once
// arcane/voice/weights.hpp
// Self-contained zero-mmap safetensors reader (positional reads + minimal JSON parser).
// Returns typed views (F32, F16, BF16, I8, U8) with strict shape and file-bounds
// validation against truncated/corrupt files. Zero third-party dependencies.

#include <cerrno>
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <cstring>
#ifdef _WIN32
#include "win_file.hpp"
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

#include "simd_avx2.hpp"

namespace arcane::voice::weights {

enum class DType { F32, F16, BF16, I8, U8 };

inline size_t dtype_size(DType t) {
    switch (t) {
        case DType::F32: return 4;
        case DType::F16: return 2;
        case DType::BF16: return 2;
        case DType::I8: return 1;
        case DType::U8: return 1;
    }
    return 0;
}

inline const char* dtype_name(DType t) {
    switch (t) {
        case DType::F32: return "F32";
        case DType::F16: return "F16";
        case DType::BF16: return "BF16";
        case DType::I8: return "I8";
        case DType::U8: return "U8";
    }
    return "?";
}

namespace json_detail {

struct JsonValue {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    std::string text; // number literal or decoded string
    std::vector<JsonValue> arr;
    std::map<std::string, JsonValue> obj;

    const JsonValue& at(const std::string& key) const {
        if (kind != Kind::Object) throw std::runtime_error("safetensors JSON: expected object");
        auto it = obj.find(key);
        if (it == obj.end()) throw std::runtime_error("safetensors JSON: missing key '" + key + "'");
        return it->second;
    }

    uint64_t as_u64() const {
        if (kind != Kind::Number) throw std::runtime_error("safetensors JSON: expected integer number");
        if (text.empty()) throw std::runtime_error("safetensors JSON: empty number literal");
        for (char c : text) {
            if (c < '0' || c > '9') {
                throw std::runtime_error("safetensors JSON: invalid non-negative integer '" + text + "'");
            }
        }
        if (text.size() > 1 && text[0] == '0') {
            throw std::runtime_error("safetensors JSON: leading zero in integer '" + text + "'");
        }
        uint64_t v = 0;
        const char* p = text.data();
        const char* e = p + text.size();
        auto res = std::from_chars(p, e, v);
        if (res.ec != std::errc() || res.ptr != e) {
            throw std::runtime_error("safetensors JSON: invalid non-negative integer '" + text + "'");
        }
        return v;
    }

    const std::string& as_string() const {
        if (kind != Kind::String) throw std::runtime_error("safetensors JSON: expected string");
        return text;
    }
};

class Parser {
public:
    Parser(const char* begin, const char* end) : p_(begin), end_(end) {}

    JsonValue parse_root() {
        JsonValue v = parse_value(0);
        skip_ws();
        if (p_ != end_) throw std::runtime_error("safetensors JSON: trailing characters after root");
        return v;
    }

private:
    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }

    bool consume(char c) {
        skip_ws();
        if (p_ < end_ && *p_ == c) { ++p_; return true; }
        return false;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80u) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800u) {
            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        } else {
            out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
        }
    }

    uint32_t read_hex4() {
        if (end_ - p_ < 4) throw std::runtime_error("safetensors JSON: bad \\u escape");
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            const char c = *p_++;
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<uint32_t>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<uint32_t>(c - 'A' + 10);
            else throw std::runtime_error("safetensors JSON: non-hex in \\u escape");
        }
        return v;
    }

    std::string parse_string() {
        if (!consume('"')) throw std::runtime_error("safetensors JSON: expected string");
        std::string out;
        while (p_ < end_) {
            char c = *p_++;
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20u) {
                throw std::runtime_error("safetensors JSON: control char in string");
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= end_) break;
            const char esc = *p_++;
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = read_hex4();
                    if (cp >= 0xD800u && cp <= 0xDBFFu) {
                        if (end_ - p_ < 6 || p_[0] != '\\' || p_[1] != 'u') {
                            throw std::runtime_error("safetensors JSON: lone UTF-16 high surrogate");
                        }
                        p_ += 2;
                        const uint32_t lo = read_hex4();
                        if (lo < 0xDC00u || lo > 0xDFFFu) {
                            throw std::runtime_error("safetensors JSON: invalid surrogate pair");
                        }
                        cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                    } else if (cp >= 0xDC00u && cp <= 0xDFFFu) {
                        throw std::runtime_error("safetensors JSON: lone UTF-16 low surrogate");
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: throw std::runtime_error("safetensors JSON: unknown escape");
            }
        }
        throw std::runtime_error("safetensors JSON: unterminated string");
    }

    JsonValue parse_value(int depth) {
        if (depth > 64) throw std::runtime_error("safetensors JSON: nesting too deep");
        skip_ws();
        if (p_ >= end_) throw std::runtime_error("safetensors JSON: unexpected end of input");
        JsonValue v;
        if (*p_ == '{') {
            ++p_;
            v.kind = JsonValue::Kind::Object;
            if (consume('}')) return v;
            while (true) {
                std::string key = parse_string();
                if (!consume(':')) throw std::runtime_error("safetensors JSON: expected ':'");
                JsonValue val = parse_value(depth + 1);
                if (!v.obj.emplace(std::move(key), std::move(val)).second) {
                    throw std::runtime_error("safetensors JSON: duplicate object key");
                }
                if (consume('}')) break;
                if (!consume(',')) throw std::runtime_error("safetensors JSON: expected ',' or '}'");
            }
            return v;
        }
        if (*p_ == '[') {
            ++p_;
            v.kind = JsonValue::Kind::Array;
            if (consume(']')) return v;
            while (true) {
                v.arr.push_back(parse_value(depth + 1));
                if (consume(']')) break;
                if (!consume(',')) throw std::runtime_error("safetensors JSON: expected ',' or ']'");
            }
            return v;
        }
        if (*p_ == '"') {
            v.kind = JsonValue::Kind::String;
            v.text = parse_string();
            return v;
        }
        if (end_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4;
            v.kind = JsonValue::Kind::Null;
            return v;
        }
        if (end_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4;
            v.kind = JsonValue::Kind::Bool;
            v.b = true;
            return v;
        }
        if (end_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5;
            v.kind = JsonValue::Kind::Bool;
            v.b = false;
            return v;
        }
        // JSON number: -?(0|[1-9][0-9]*)(\.[0-9]+)?([eE][+-]?[0-9]+)?
        const char* start = p_;
        if (p_ < end_ && *p_ == '-') ++p_;
        if (p_ >= end_) throw std::runtime_error("safetensors JSON: incomplete number");
        if (*p_ == '0') {
            ++p_;
            if (p_ < end_ && *p_ >= '0' && *p_ <= '9') {
                throw std::runtime_error("safetensors JSON: leading zero in number");
            }
        } else if (*p_ >= '1' && *p_ <= '9') {
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        } else {
            throw std::runtime_error("safetensors JSON: invalid number");
        }
        if (p_ < end_ && *p_ == '.') {
            ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                throw std::runtime_error("safetensors JSON: invalid fraction in number");
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            if (p_ >= end_ || *p_ < '0' || *p_ > '9') {
                throw std::runtime_error("safetensors JSON: invalid exponent in number");
            }
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
        }
        v.kind = JsonValue::Kind::Number;
        v.text.assign(start, static_cast<size_t>(p_ - start));
        return v;
    }

    const char* p_;
    const char* end_;
};

} // namespace json_detail

struct TensorMeta {
    DType dtype = DType::F32;
    std::vector<int64_t> shape;
    uint64_t begin = 0;       // byte offset relative to start of data section
    uint64_t byte_size = 0;
    size_t numel = 0;
};

namespace detail {

#ifdef _WIN32
using win::pread_exact;
using FdHolder = win::Handle;
#else
inline void pread_exact(int fd, void* dst, size_t n, uint64_t offset) {
    uint8_t* p = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < n) {
        const ssize_t r = ::pread(fd, p + done, n - done,
                                  static_cast<off_t>(offset + done));
        if (r < 0) {
            if (errno == EINTR) continue;
            throw std::runtime_error("safetensors pread failed");
        }
        if (r == 0) throw std::runtime_error("safetensors pread hit unexpected EOF (truncated file)");
        done += static_cast<size_t>(r);
    }
}

struct FdHolder {
    int fd = -1;
    ~FdHolder() { if (fd >= 0) ::close(fd); }
};
#endif

} // namespace detail

class SafeTensorsFile;

class TensorView {
public:
    TensorView() = default;

    DType dtype() const noexcept { return dtype_; }
    const char* dtype_name() const noexcept { return weights::dtype_name(dtype_); }
    const std::vector<int64_t>& shape() const noexcept { return shape_; }
    size_t numel() const noexcept { return numel_; }
    uint64_t byte_size() const noexcept { return byte_size_; }

    bool matches_shape(const std::vector<int64_t>& expected) const noexcept {
        return shape_ == expected;
    }

    std::vector<uint8_t> read_raw() const {
        std::vector<uint8_t> raw(static_cast<size_t>(byte_size_));
        if (!raw.empty()) detail::pread_exact(fd_->fd, raw.data(), raw.size(), offset_);
        return raw;
    }

    std::vector<uint16_t> read_f16() const {
        if (dtype_ != DType::F16) throw std::invalid_argument("read_f16 called on non-F16 tensor");
        if (numel_ == 0) return {};
        auto raw = read_raw();
        std::vector<uint16_t> out(numel_);
        std::memcpy(out.data(), raw.data(), out.size() * 2);
        return out;
    }

    std::vector<uint16_t> read_bf16() const {
        if (dtype_ != DType::BF16) throw std::invalid_argument("read_bf16 called on non-BF16 tensor");
        if (numel_ == 0) return {};
        auto raw = read_raw();
        std::vector<uint16_t> out(numel_);
        std::memcpy(out.data(), raw.data(), out.size() * 2);
        return out;
    }

    std::vector<int8_t> read_i8() const {
        if (dtype_ != DType::I8) throw std::invalid_argument("read_i8 called on non-I8 tensor");
        if (numel_ == 0) return {};
        auto raw = read_raw();
        std::vector<int8_t> out(numel_);
        std::memcpy(out.data(), raw.data(), out.size());
        return out;
    }

    std::vector<uint8_t> read_u8() const {
        if (dtype_ != DType::U8) throw std::invalid_argument("read_u8 called on non-U8 tensor");
        return read_raw();
    }

    // Converts F32/F16/BF16 (and I8/U8 numerically) to float32 using F16C on demand.
    std::vector<float> read_f32() const {
        if (numel_ == 0) return {};
        std::vector<float> out(numel_, 0.0f);
        auto raw = read_raw();
        switch (dtype_) {
            case DType::F32:
                std::memcpy(out.data(), raw.data(), numel_ * 4);
                break;
            case DType::F16: {
                std::vector<uint16_t> h(numel_);
                std::memcpy(h.data(), raw.data(), numel_ * 2);
                simd::f16_to_f32(h.data(), out.data(), numel_);
                break;
            }
            case DType::BF16: {
                uint16_t h = 0;
                for (size_t i = 0; i < numel_; ++i) {
                    std::memcpy(&h, raw.data() + i * 2, 2);
                    uint32_t u = static_cast<uint32_t>(h) << 16;
                    std::memcpy(&out[i], &u, 4);
                }
                break;
            }
            case DType::I8: {
                for (size_t i = 0; i < numel_; ++i) {
                    int8_t v = static_cast<int8_t>(raw[i]);
                    out[i] = static_cast<float>(v);
                }
                break;
            }
            case DType::U8: {
                for (size_t i = 0; i < numel_; ++i) out[i] = static_cast<float>(raw[i]);
                break;
            }
        }
        return out;
    }

private:
    friend class SafeTensorsFile;
    std::shared_ptr<detail::FdHolder> fd_;
    uint64_t offset_ = 0;
    uint64_t byte_size_ = 0;
    size_t numel_ = 0;
    DType dtype_ = DType::F32;
    std::vector<int64_t> shape_;
};

class SafeTensorsFile {
public:
    explicit SafeTensorsFile(const std::string& path) {
        fd_holder_ = std::make_shared<detail::FdHolder>();
#ifdef _WIN32
        const uint64_t file_size = win::open_regular(*fd_holder_, path);
#else
        fd_holder_->fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
        if (fd_holder_->fd < 0) {
            throw std::runtime_error("safetensors: cannot open file: " + path);
        }
        struct stat st {};
        if (::fstat(fd_holder_->fd, &st) != 0 || st.st_size < 0 || !S_ISREG(st.st_mode)) {
            throw std::runtime_error("safetensors: fstat failed or not a regular file: " + path);
        }
        const uint64_t file_size = static_cast<uint64_t>(st.st_size);
#endif
        if (file_size < 8) throw std::runtime_error("safetensors: file smaller than 8-byte header length");
        uint8_t len_buf[8];
        detail::pread_exact(fd_holder_->fd, len_buf, 8, 0);
        uint64_t hlen = 0;
        for (int i = 0; i < 8; ++i) hlen |= static_cast<uint64_t>(len_buf[i]) << (8 * i);
        constexpr uint64_t kMaxHeader = 32ull * 1024ull * 1024ull;
        if (hlen < 2 || hlen > kMaxHeader || hlen > file_size - 8) {
            throw std::runtime_error("safetensors: invalid or truncated header length");
        }
        std::string hbuf(static_cast<size_t>(hlen), '\0');
        detail::pread_exact(fd_holder_->fd, hbuf.data(), hbuf.size(), 8);
        data_start_ = 8 + hlen;
        data_size_ = file_size - data_start_;

        json_detail::Parser parser(hbuf.data(), hbuf.data() + hbuf.size());
        const json_detail::JsonValue root = parser.parse_root();
        if (root.kind != json_detail::JsonValue::Kind::Object) {
            throw std::runtime_error("safetensors: JSON root must be an object");
        }

        std::vector<std::pair<uint64_t, uint64_t>> non_empty_intervals;
        for (const auto& kv : root.obj) {
            if (kv.first == "__metadata__") continue;
            const auto& v = kv.second;
            if (v.kind != json_detail::JsonValue::Kind::Object) {
                throw std::runtime_error("safetensors: tensor entry must be an object: " + kv.first);
            }
            TensorMeta m;
            const std::string& dt = v.at("dtype").as_string();
            if (dt == "F32") m.dtype = DType::F32;
            else if (dt == "F16") m.dtype = DType::F16;
            else if (dt == "BF16") m.dtype = DType::BF16;
            else if (dt == "I8") m.dtype = DType::I8;
            else if (dt == "U8") m.dtype = DType::U8;
            else throw std::runtime_error("safetensors: unsupported dtype '" + dt + "' in " + kv.first);

            const auto& sh = v.at("shape");
            if (sh.kind != json_detail::JsonValue::Kind::Array) {
                throw std::runtime_error("safetensors: shape must be array in " + kv.first);
            }
            const uint64_t esz = dtype_size(m.dtype);
            bool has_zero = false;
            m.shape.reserve(sh.arr.size());
            for (const auto& d : sh.arr) {
                if (d.kind != json_detail::JsonValue::Kind::Number ||
                    (!d.text.empty() && d.text[0] == '-')) {
                    throw std::runtime_error("safetensors: negative or non-integer shape dimension in " + kv.first);
                }
                const uint64_t dim = d.as_u64();
                if (dim > static_cast<uint64_t>(INT64_MAX)) {
                    throw std::runtime_error("safetensors: invalid shape dimension in " + kv.first);
                }
                if (dim == 0) has_zero = true;
                m.shape.push_back(static_cast<int64_t>(dim));
            }
            uint64_t numel = has_zero ? 0 : 1;
            if (!has_zero) {
                const uint64_t max_elems = data_size_ / esz;
                for (const int64_t sdim : m.shape) {
                    const uint64_t dim = static_cast<uint64_t>(sdim);
                    if (numel > max_elems / dim) {
                        throw std::runtime_error("safetensors: shape element count overflow in " + kv.first);
                    }
                    numel *= dim;
                }
            }
            if (numel > data_size_ / esz) {
                throw std::runtime_error("safetensors: tensor byte size exceeds file data section: " + kv.first);
            }
            m.numel = static_cast<size_t>(numel);
            const uint64_t expected_bytes = numel * esz;
            const auto& off = v.at("data_offsets");
            if (off.kind != json_detail::JsonValue::Kind::Array || off.arr.size() != 2) {
                throw std::runtime_error("safetensors: data_offsets must be [begin,end] in " + kv.first);
            }
            const uint64_t b = off.arr[0].as_u64();
            const uint64_t e = off.arr[1].as_u64();
            if (b > e || e > data_size_ || (e - b) != expected_bytes) {
                throw std::runtime_error("safetensors: data_offsets out of bounds or size mismatch in " + kv.first);
            }
            m.begin = b;
            m.byte_size = expected_bytes;
            if (e > b) non_empty_intervals.emplace_back(b, e);
            tensors_.emplace(kv.first, std::move(m));
        }
        std::sort(non_empty_intervals.begin(), non_empty_intervals.end());
        uint64_t prev_end = 0;
        for (size_t i = 0; i < non_empty_intervals.size(); ++i) {
            if (i > 0 && non_empty_intervals[i].first < prev_end) {
                throw std::runtime_error("safetensors: overlapping tensor data_offsets byte ranges");
            }
            prev_end = non_empty_intervals[i].second;
        }
    }

    SafeTensorsFile(const SafeTensorsFile&) = delete;
    SafeTensorsFile& operator=(const SafeTensorsFile&) = delete;
    SafeTensorsFile(SafeTensorsFile&&) = default;
    SafeTensorsFile& operator=(SafeTensorsFile&&) = default;
    ~SafeTensorsFile() = default;

    bool has(const std::string& name) const noexcept { return tensors_.find(name) != tensors_.end(); }
    size_t size() const noexcept { return tensors_.size(); }

    std::vector<std::string> names() const {
        std::vector<std::string> out;
        out.reserve(tensors_.size());
        for (const auto& kv : tensors_) out.push_back(kv.first);
        return out;
    }

    TensorView tensor(const std::string& name) const {
        auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::out_of_range("safetensors: tensor not found: " + name);
        TensorView v;
        v.fd_ = fd_holder_;
        v.offset_ = data_start_ + it->second.begin;
        v.byte_size_ = it->second.byte_size;
        v.numel_ = it->second.numel;
        v.dtype_ = it->second.dtype;
        v.shape_ = it->second.shape;
        return v;
    }

    TensorView tensor(const std::string& name, const std::vector<int64_t>& expected_shape) const {
        TensorView v = tensor(name);
        if (!v.matches_shape(expected_shape)) {
            throw std::invalid_argument("safetensors: shape mismatch for tensor: " + name);
        }
        return v;
    }

private:
    std::shared_ptr<detail::FdHolder> fd_holder_;
    uint64_t data_start_ = 0;
    uint64_t data_size_ = 0;
    std::unordered_map<std::string, TensorMeta> tensors_;
};

} // namespace arcane::voice::weights
