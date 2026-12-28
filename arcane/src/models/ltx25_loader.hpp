#pragma once
// models/ltx25_loader.hpp — strict single-file safetensors reader and bounded streaming upload for LTX 2.5.
//
// Self-contained on purpose: loaders/safetensors.hpp reaches environment reads through gguf.hpp -> platform.hpp, which
// the arcane_kernel_gate.py env-check without an allowlist rejects. The parser here also rejects what the general one
// accepts: deep nesting, lone surrogates, malformed UTF-8 and raw control characters.

#if defined(_WIN32)
#error "ltx25_loader.hpp supports POSIX hosts only"
#endif

#include "ltx25_types.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <charconv>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <utility>

#ifndef B70_SHARED_HOST_ONLY
#include <cstdio>
#include <sycl/sycl.hpp>
#endif

namespace b70::ltx25 {

// ---------------------------------------------------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------------------------------------------------
struct JsonVal {
    enum class Kind { Null, Bool, Int, Double, String, Array, Object };
    Kind kind = Kind::Null;
    bool b = false;
    int64_t i = 0;
    double d = 0.0;
    std::string s;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal* find(const std::string& key) const {
        const auto it = obj.find(key);
        return it == obj.end() ? nullptr : &it->second;
    }
};

namespace detail {

class JsonParser {
public:
    explicit JsonParser(std::string_view text) : p_(text.data()), end_(text.data() + text.size()) {}

    JsonVal parse() {
        JsonVal v = value(0);
        skip_ws();
        if (p_ != end_) fail("trailing data");
        return v;
    }

private:
    static constexpr int kMaxDepth = 32;

    const char* p_;
    const char* end_;

    [[noreturn]] static void fail(const std::string& what) { throw std::runtime_error("JSON: " + what); }

    void skip_ws() {
        while (p_ < end_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\n' || *p_ == '\r')) ++p_;
    }
    bool take(char c) {
        skip_ws();
        if (p_ >= end_ || *p_ != c) return false;
        ++p_;
        return true;
    }
    bool literal(std::string_view word) {
        if (static_cast<size_t>(end_ - p_) < word.size() || std::string_view(p_, word.size()) != word) return false;
        p_ += word.size();
        return true;
    }

    uint32_t hex4() {
        if (end_ - p_ < 4) fail("truncated unicode escape");
        uint32_t v = 0;
        const auto res = std::from_chars(p_, p_ + 4, v, 16);
        if (res.ec != std::errc{} || res.ptr != p_ + 4) fail("invalid unicode escape");
        p_ += 4;
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        const auto put = [&](uint32_t byte) { out.push_back(static_cast<char>(byte)); };
        if (cp < 0x80) {
            put(cp);
        } else if (cp < 0x800) {
            put(0xC0 | (cp >> 6));
            put(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            put(0xE0 | (cp >> 12));
            put(0x80 | ((cp >> 6) & 0x3F));
            put(0x80 | (cp & 0x3F));
        } else {
            put(0xF0 | (cp >> 18));
            put(0x80 | ((cp >> 12) & 0x3F));
            put(0x80 | ((cp >> 6) & 0x3F));
            put(0x80 | (cp & 0x3F));
        }
    }

    // The rest of a raw multi-byte sequence whose lead byte was just read (RFC 3629: no overlong forms, no surrogates,
    // nothing past U+10FFFF).
    void raw_utf8(std::string& out, unsigned char lead) {
        const int extra = lead >= 0xC2 && lead <= 0xDF ? 1 : lead >= 0xE0 && lead <= 0xEF ? 2 : lead >= 0xF0 && lead <= 0xF4 ? 3 : 0;
        if (extra == 0 || end_ - p_ < extra) fail("invalid UTF-8");
        const auto byte = [&](int i) { return static_cast<unsigned char>(p_[i]); };
        const unsigned char lo = lead == 0xE0 ? 0xA0 : lead == 0xF0 ? 0x90 : 0x80;
        const unsigned char hi = lead == 0xED ? 0x9F : lead == 0xF4 ? 0x8F : 0xBF;
        if (byte(0) < lo || byte(0) > hi) fail("invalid UTF-8");
        for (int i = 1; i < extra; ++i)
            if ((byte(i) & 0xC0) != 0x80) fail("invalid UTF-8");
        out.push_back(static_cast<char>(lead));
        out.append(p_, static_cast<size_t>(extra));
        p_ += extra;
    }

    std::string string() {
        if (!take('"')) fail("expected a string");
        std::string out;
        while (p_ < end_) {
            const char c = *p_++;
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) fail("control character in string");
            if (static_cast<unsigned char>(c) >= 0x80) {
                raw_utf8(out, static_cast<unsigned char>(c));
                continue;
            }
            if (c != '\\') {
                out.push_back(c);
                continue;
            }
            if (p_ >= end_) break;
            switch (*p_++) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'b': out.push_back('\b'); break;
                case 'f': out.push_back('\f'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    uint32_t cp = hex4();
                    if (cp >= 0xDC00 && cp <= 0xDFFF) fail("lone surrogate");
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (!literal("\\u")) fail("lone surrogate");
                        const uint32_t lo = hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) fail("lone surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    }
                    append_utf8(out, cp);
                    break;
                }
                default: fail("unknown escape");
            }
        }
        fail("unterminated string");
    }

    JsonVal number() {
        const char* start = p_;
        const auto digits = [&] {
            const char* first = p_;
            while (p_ < end_ && *p_ >= '0' && *p_ <= '9') ++p_;
            if (p_ == first) fail("invalid number");
            return p_ - first;
        };
        if (*p_ == '-') ++p_;
        const char* lead = p_;
        if (digits() > 1 && *lead == '0') fail("number with a leading zero");
        bool real = false;
        if (p_ < end_ && *p_ == '.') {
            real = true;
            ++p_;
            digits();
        }
        if (p_ < end_ && (*p_ == 'e' || *p_ == 'E')) {
            real = true;
            ++p_;
            if (p_ < end_ && (*p_ == '+' || *p_ == '-')) ++p_;
            digits();
        }
        JsonVal v;
        v.kind = real ? JsonVal::Kind::Double : JsonVal::Kind::Int;
        const auto res = real ? std::from_chars(start, p_, v.d) : std::from_chars(start, p_, v.i);
        if (res.ec != std::errc{} || res.ptr != p_) fail("number out of range");
        return v;
    }

    JsonVal value(int depth) {
        if (depth > kMaxDepth) fail("nesting is too deep");
        skip_ws();
        if (p_ >= end_) fail("unexpected end");
        JsonVal v;
        if (*p_ == '"') {
            v.kind = JsonVal::Kind::String;
            v.s = string();
        } else if (take('{')) {
            v.kind = JsonVal::Kind::Object;
            if (take('}')) return v;
            do {
                std::string key = string();
                if (!take(':')) fail("expected ':'");
                JsonVal member = value(depth + 1);
                const auto [it, inserted] = v.obj.emplace(std::move(key), std::move(member));
                if (!inserted) fail("duplicate key " + it->first);
            } while (take(','));
            if (!take('}')) fail("expected ',' or '}'");
        } else if (take('[')) {
            v.kind = JsonVal::Kind::Array;
            if (take(']')) return v;
            do v.arr.push_back(value(depth + 1));
            while (take(','));
            if (!take(']')) fail("expected ',' or ']'");
        } else if (literal("true")) {
            v.kind = JsonVal::Kind::Bool;
            v.b = true;
        } else if (literal("false")) {
            v.kind = JsonVal::Kind::Bool;
        } else if (literal("null")) {
        } else if (*p_ == '-' || (*p_ >= '0' && *p_ <= '9')) {
            v = number();
        } else {
            fail("unexpected character");
        }
        return v;
    }
};

inline bool mul_overflows(uint64_t a, uint64_t b, uint64_t& out) { return __builtin_mul_overflow(a, b, &out); }

} // namespace detail

inline JsonVal parse_json(std::string_view text) { return detail::JsonParser(text).parse(); }

// ---------------------------------------------------------------------------------------------------------------------
// Read-only mapping
// ---------------------------------------------------------------------------------------------------------------------
class MappedFile {
public:
    explicit MappedFile(const std::string& path) : path_(path) {
        const Fd fd{::open(path.c_str(), O_RDONLY | O_CLOEXEC)};
        if (fd.v < 0) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
        struct stat st{};
        if (::fstat(fd.v, &st) != 0 || !S_ISREG(st.st_mode)) throw std::runtime_error("not a regular file: " + path);
        if (st.st_size <= 0) throw std::runtime_error("empty file: " + path);
        size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd.v, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap failed for " + path + ": " + std::strerror(errno));
        data_ = static_cast<const std::byte*>(p);
        const long page = ::sysconf(_SC_PAGESIZE);
        page_ = page > 0 ? static_cast<size_t>(page) : size_t{4096};
    }
    ~MappedFile() { ::munmap(const_cast<std::byte*>(data_), size_); }
    MappedFile(const MappedFile&) = delete;
    MappedFile& operator=(const MappedFile&) = delete;

    const std::byte* data() const { return data_; }
    size_t size() const { return size_; }
    const std::string& path() const { return path_; }

    // Drops the resident pages of [offset, offset + bytes) from this process. A page shared with the bytes after the
    // range stays; one shared with the bytes before it goes. The data stays readable: a later access faults it back in.
    // False when the range is outside the file or the kernel refuses (locked pages, for example).
    bool release_pages(uint64_t offset, uint64_t bytes) const noexcept {
        if (offset > size_ || bytes > size_ - offset) return false;
        const uint64_t first = offset / page_ * page_;
        const uint64_t end = offset + bytes == size_ ? size_ : (offset + bytes) / page_ * page_;
        return end <= first || ::madvise(const_cast<std::byte*>(data_) + first, end - first, MADV_DONTNEED) == 0;
    }

private:
    struct Fd {
        int v;
        ~Fd() {
            if (v >= 0) ::close(v);
        }
    };
    std::string path_;
    const std::byte* data_ = nullptr;
    size_t size_ = 0;
    size_t page_ = 4096;
};

// ---------------------------------------------------------------------------------------------------------------------
// Safetensors
// ---------------------------------------------------------------------------------------------------------------------
// The standard byte-sized dtypes. A container may hold any of them; bind_ltx25_text_encoder() accepts only BF16 and F32
// for the tensors the encoder reads.
enum class StDtype { BOOL, U8, I8, F8_E4M3, F8_E5M2, U16, I16, F16, BF16, U32, I32, F32, U64, I64, F64 };

struct StDtypeInfo {
    StDtype dtype;
    const char* name;
    size_t bytes;
};
inline constexpr StDtypeInfo kStDtypes[] = {
    {StDtype::BOOL, "BOOL", 1}, {StDtype::U8, "U8", 1},     {StDtype::I8, "I8", 1},   {StDtype::F8_E4M3, "F8_E4M3", 1},
    {StDtype::F8_E5M2, "F8_E5M2", 1}, {StDtype::U16, "U16", 2}, {StDtype::I16, "I16", 2}, {StDtype::F16, "F16", 2},
    {StDtype::BF16, "BF16", 2}, {StDtype::U32, "U32", 4},   {StDtype::I32, "I32", 4}, {StDtype::F32, "F32", 4},
    {StDtype::U64, "U64", 8},   {StDtype::I64, "I64", 8},   {StDtype::F64, "F64", 8},
};

constexpr size_t dtype_bytes(StDtype t) {
    for (const StDtypeInfo& d : kStDtypes)
        if (d.dtype == t) return d.bytes;
    return 0;
}
constexpr const char* dtype_name(StDtype t) {
    for (const StDtypeInfo& d : kStDtypes)
        if (d.dtype == t) return d.name;
    return "?";
}

struct StTensor {
    std::string name;
    StDtype dtype = StDtype::BF16;
    std::vector<int64_t> shape;
    uint64_t elems = 0;
    uint64_t offset = 0;    // from the start of the file; not necessarily aligned for the dtype
    uint64_t bytes = 0;

    bool operator==(const StTensor&) const = default;
};

class SingleSafetensorsFile {
public:
    static constexpr uint64_t kMaxHeaderBytes = 268435456;     // 256 MiB, as tests/ltx25_header_census.py

    explicit SingleSafetensorsFile(const std::string& path) : file_(path) {
        const auto bad = [&](const std::string& what) { return std::runtime_error(path + ": " + what); };
        if (file_.size() < 8) throw bad("too small for a safetensors header");
        uint64_t header = 0;
        for (int i = 0; i < 8; ++i) header |= static_cast<uint64_t>(file_.data()[i]) << (8 * i);
        if (header < 2 || header > kMaxHeaderBytes) throw bad("header length " + std::to_string(header) + " is invalid");
        if (header > file_.size() - 8) throw bad("truncated header");
        const std::string_view text(reinterpret_cast<const char*>(file_.data()) + 8, header);
        if (text.front() != '{') throw bad("header is not a JSON object");
        const uint64_t data_start = 8 + header, data_bytes = file_.size() - data_start;

        const JsonVal root = parse_json(text);
        for (const auto& [name, spec] : root.obj) {
            if (name == "__metadata__") {
                if (spec.kind != JsonVal::Kind::Object) throw bad("__metadata__ is not an object");
                for (const auto& [k, v] : spec.obj) {
                    if (v.kind != JsonVal::Kind::String) throw bad("metadata value " + k + " is not a string");
                    metadata_.emplace(k, v.s);
                }
                continue;
            }
            try {
                tensors_.push_back(parse_entry(name, spec, data_start, data_bytes));
            } catch (const std::runtime_error& e) {
                throw bad("tensor " + name + ": " + e.what());
            }
        }

        // The data section must be covered exactly once: no overlaps, holes or trailing bytes.
        std::sort(tensors_.begin(), tensors_.end(), [](const StTensor& a, const StTensor& b) {
            return a.offset != b.offset ? a.offset < b.offset : a.bytes < b.bytes;
        });
        uint64_t next = data_start;
        for (size_t i = 0; i < tensors_.size(); ++i) {
            if (tensors_[i].offset != next) throw bad("tensor " + tensors_[i].name + " overlaps or leaves a hole");
            next += tensors_[i].bytes;
            index_.emplace(tensors_[i].name, i);
        }
        if (next != file_.size()) throw bad("data section has trailing bytes");
    }

    const std::string& path() const { return file_.path(); }
    const std::vector<StTensor>& tensors() const { return tensors_; }    // in file order
    const std::map<std::string, std::string>& metadata() const { return metadata_; }

    const StTensor* find(const std::string& name) const {
        const auto it = index_.find(name);
        return it == index_.end() ? nullptr : &tensors_[it->second];
    }
    const StTensor& require(const std::string& name) const {
        const StTensor* t = find(name);
        if (!t) throw std::runtime_error(path() + ": missing tensor " + name);
        return *t;
    }

    // True for a descriptor of this file, or an unmodified copy of one. Every accessor below refuses any other: its
    // offsets were never checked against this mapping.
    bool owns(const StTensor& t) const noexcept {
        const StTensor* mine = find(t.name);
        return mine && *mine == t;
    }

    // Bytes [first_byte, first_byte + n) of the tensor.
    const std::byte* bytes(const StTensor& t, uint64_t first_byte, uint64_t n) const {
        if (!owns(t)) throw std::invalid_argument(path() + ": tensor " + t.name + " does not belong to this file");
        if (first_byte > t.bytes || n > t.bytes - first_byte)
            throw std::out_of_range(path() + ": byte range is outside tensor " + t.name);
        return file_.data() + t.offset + first_byte;
    }
    const std::byte* bytes(const StTensor& t) const { return bytes(t, 0, t.bytes); }

    // Drops the file pages behind a byte range. False when the range is not in the tensor or the kernel refused.
    bool release(const StTensor& t, uint64_t first_byte, uint64_t n) const noexcept {
        if (!owns(t) || first_byte > t.bytes || n > t.bytes - first_byte) return false;
        return file_.release_pages(t.offset + first_byte, n);
    }

    // Elements [first, first + out.size()) as FP32. BF16 and F16 widen exactly.
    void read_f32(const StTensor& t, uint64_t first, std::span<float> out) const {
        if (first > t.elems || out.size() > t.elems - first)
            throw std::out_of_range("read_f32: range is outside tensor " + t.name);
        if (t.dtype != StDtype::BF16 && t.dtype != StDtype::F16 && t.dtype != StDtype::F32)
            throw std::runtime_error("read_f32: tensor " + t.name + " has dtype " + dtype_name(t.dtype));
        const uint64_t width = dtype_bytes(t.dtype);
        const std::byte* src = bytes(t, first * width, out.size() * width);
        if (t.dtype == StDtype::F32) {
            if (!out.empty()) std::memcpy(out.data(), src, out.size_bytes());
            return;
        }
        for (size_t i = 0; i < out.size(); ++i) {
            uint16_t v;
            std::memcpy(&v, src + 2 * i, 2);
            out[i] = t.dtype == StDtype::BF16 ? bf16_to_f32(v) : f16_to_f32(v);
        }
    }

private:
    static float f16_to_f32(uint16_t v) {
        const int exp = (v >> 10) & 31, man = v & 1023;
        float mag;
        if (exp == 31) mag = man ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
        else if (exp == 0) mag = std::ldexp(static_cast<float>(man), -24);
        else mag = std::ldexp(static_cast<float>(1024 + man), exp - 25);
        return v & 0x8000 ? -mag : mag;
    }

    static uint64_t unsigned_int(const JsonVal& v, const char* what) {
        if (v.kind != JsonVal::Kind::Int || v.i < 0)
            throw std::runtime_error(std::string(what) + " is not a non-negative integer");
        return static_cast<uint64_t>(v.i);
    }

    static StTensor parse_entry(const std::string& name, const JsonVal& spec, uint64_t data_start, uint64_t data_bytes) {
        const JsonVal* dtype = spec.find("dtype");
        const JsonVal* shape = spec.find("shape");
        const JsonVal* offsets = spec.find("data_offsets");
        if (name.empty() || !dtype || !shape || !offsets || spec.obj.size() != 3)
            throw std::runtime_error("needs exactly dtype, shape and data_offsets");
        StTensor t;
        t.name = name;
        bool known = false;
        for (const StDtypeInfo& d : kStDtypes)
            if (dtype->kind == JsonVal::Kind::String && dtype->s == d.name) {
                t.dtype = d.dtype;
                known = true;
            }
        if (!known) throw std::runtime_error("unsupported dtype " + dtype->s);

        if (shape->kind != JsonVal::Kind::Array) throw std::runtime_error("shape is not an array");
        t.elems = 1;
        for (const JsonVal& dim : shape->arr) {
            if (detail::mul_overflows(t.elems, unsigned_int(dim, "dimension"), t.elems))
                throw std::runtime_error("element count overflows");
            t.shape.push_back(dim.i);
        }
        if (detail::mul_overflows(t.elems, dtype_bytes(t.dtype), t.bytes)) throw std::runtime_error("byte count overflows");

        if (offsets->kind != JsonVal::Kind::Array || offsets->arr.size() != 2)
            throw std::runtime_error("data_offsets is not a pair");
        const uint64_t begin = unsigned_int(offsets->arr[0], "data offset");
        const uint64_t end = unsigned_int(offsets->arr[1], "data offset");
        if (begin > end || end > data_bytes) throw std::runtime_error("data_offsets are outside the data section");
        if (end - begin != t.bytes) throw std::runtime_error("data_offsets do not match dtype and shape");
        t.offset = data_start + begin;
        return t;
    }

    MappedFile file_;
    std::vector<StTensor> tensors_;
    std::unordered_map<std::string, size_t> index_;
    std::map<std::string, std::string> metadata_;
};

// ---------------------------------------------------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------------------------------------------------
inline constexpr size_t kLtx25UploadChunk = size_t{16} << 20;

// fn(offset, bytes) over [0, total) in chunks of at most `chunk` bytes. chunk must be a multiple of 64 up to 16 MiB.
template <class Fn>
void for_each_chunk(uint64_t total, size_t chunk, Fn&& fn) {
    if (chunk == 0 || chunk % 64 != 0 || chunk > kLtx25UploadChunk)
        throw std::invalid_argument("upload chunk must be a multiple of 64 bytes, at most 16 MiB");
    for (uint64_t off = 0; off < total;) {
        const uint64_t n = std::min<uint64_t>(chunk, total - off);      // off + n <= total, so off cannot wrap
        fn(off, static_cast<size_t>(n));
        off += n;
    }
}

// Little-endian FP32 bytes to BF16. Returns how many values changed (0 = the conversion was exact).
inline size_t convert_f32_to_bf16(const std::byte* src, std::span<uint16_t> dst) {
    size_t inexact = 0;
    for (size_t i = 0; i < dst.size(); ++i) {
        uint32_t bits;
        std::memcpy(&bits, src + 4 * i, 4);
        dst[i] = f32_to_bf16(std::bit_cast<float>(bits));
        inexact += (static_cast<uint32_t>(dst[i]) << 16) != bits;
    }
    return inexact;
}

#ifndef B70_SHARED_HOST_ONLY

// Monotonic count of QueueDrain / DevAlloc teardown failures across LTX 2.5 backends (zero env reads).
inline std::atomic<uint64_t> g_ltx25_drain_or_free_failures{0};

// Shared latch for asynchronous SYCL exceptions and teardown drain/free failures.
// Capture the shared_ptr by value inside sycl::async_handler so it strictly outlives every context/queue.
struct AsyncErrorLatch {
    std::atomic<bool> failed{false};
    std::mutex mu;
    std::string first_error;
    const uint64_t teardown_first = g_ltx25_drain_or_free_failures.load(std::memory_order_acquire);

    void record(std::string_view msg) noexcept {
        if (!failed.exchange(true, std::memory_order_acq_rel)) {
            std::lock_guard<std::mutex> lock(mu);
            first_error.assign(msg.begin(), msg.end());
        }
    }

    bool has_error() const noexcept { return failed.load(std::memory_order_acquire); }

    std::string error_message() const {
        std::lock_guard<std::mutex> lock(const_cast<std::mutex&>(mu));
        return first_error;
    }

    void throw_if_failed(const char* where) const {
        if (has_error()) {
            const std::string msg = error_message();
            throw std::runtime_error(std::string("LTX 2.5 async SYCL error at ") + where +
                                     (msg.empty() ? std::string{} : (": " + msg)));
        }
        if (g_ltx25_drain_or_free_failures.load(std::memory_order_acquire) != teardown_first)
            throw std::runtime_error(std::string("LTX 2.5 drain or device free failure at ") + where);
    }
};

inline sycl::async_handler make_ltx25_async_handler(std::shared_ptr<AsyncErrorLatch> latch) {
    return [latch = std::move(latch)](sycl::exception_list exceptions) noexcept {
        for (const std::exception_ptr& ep : exceptions) {
            try {
                if (ep) std::rethrow_exception(ep);
            } catch (const std::exception& e) {
                if (latch) latch->record(e.what());
                std::fprintf(stderr, "ltx25: async SYCL exception: %s\n", e.what());
            } catch (...) {
                if (latch) latch->record("unknown async SYCL exception");
                std::fprintf(stderr, "ltx25: async SYCL exception: unknown\n");
            }
        }
    };
}

// Waits for the queue on scope exit. Declare it after the allocations and host buffers the queue uses, so it is destroyed
// before them, on exception paths too.
class QueueDrain {
public:
    explicit QueueDrain(const sycl::queue& q) : q_(q) {}
    ~QueueDrain() { drain(q_); }
    QueueDrain(const QueueDrain&) = delete;
    QueueDrain& operator=(const QueueDrain&) = delete;

    static bool drain(sycl::queue& q) noexcept {
        try {
            q.wait();
            return true;
        } catch (const std::exception& e) {
            g_ltx25_drain_or_free_failures.fetch_add(1, std::memory_order_acq_rel);
            std::fprintf(stderr, "ltx25: queue drain failed: %s\n", e.what());
        } catch (...) {
            g_ltx25_drain_or_free_failures.fetch_add(1, std::memory_order_acq_rel);
            std::fprintf(stderr, "ltx25: queue drain failed\n");
        }
        return false;
    }

private:
    sycl::queue q_;
};

// Heap-owned host staging buffer whose destructor drains every queue that touched it.
// If any drain fails, the buffer is intentionally leaked so an active DMA transfer can never use freed host memory.
template <class T>
class ScopedHostStage {
public:
    explicit ScopedHostStage(size_t n, std::initializer_list<sycl::queue*> qs)
        : buf_(std::make_unique<std::vector<T>>(n)) {
        for (sycl::queue* q : qs)
            if (q) queues_.push_back(*q);
    }
    ~ScopedHostStage() noexcept {
        bool ok = true;
        for (sycl::queue& q : queues_)
            if (!QueueDrain::drain(q)) ok = false;
        if (!ok) {
            // Leak intentionally: DMA completion is uncertain.
            (void)buf_.release();
        }
    }
    ScopedHostStage(const ScopedHostStage&) = delete;
    ScopedHostStage& operator=(const ScopedHostStage&) = delete;

    std::vector<T>& vec() noexcept { return *buf_; }
    const std::vector<T>& vec() const noexcept { return *buf_; }
    T* data() noexcept { return buf_->data(); }
    const T* data() const noexcept { return buf_->data(); }
    size_t size() const noexcept { return buf_->size(); }

private:
    std::unique_ptr<std::vector<T>> buf_;
    std::vector<sycl::queue> queues_;
};

// Pause after the last sycl::free of a teardown, as ~DeviceContext in runtime/device.hpp: a process that exits right after
// its frees can reset the copy engine. An owner declares it before its allocations, so it is destroyed after them, and arms
// it once it allocates. It is not part of DevAlloc: that would add 20 ms per buffer to every encode.
struct PostFreeDrain {
    bool armed = false;
    PostFreeDrain() = default;
    PostFreeDrain(const PostFreeDrain&) = delete;
    PostFreeDrain& operator=(const PostFreeDrain&) = delete;
    ~PostFreeDrain() {
        if (armed) ::usleep(20'000);
    }
};

// Device USM. The destructor drains the queue itself, and leaks the memory when the drain fails: the GPU may still use it.
template <class T>
class DevAlloc {
public:
    DevAlloc() = default;
    DevAlloc(const sycl::queue& q, size_t n) : q_(q), size_(n) {
        if (n == 0) throw std::invalid_argument("DevAlloc: zero elements");
        if (n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevAlloc: byte count overflows");
        p_ = sycl::aligned_alloc_device<T>(64, n, *q_);
        if (!p_) throw std::runtime_error("device allocation of " + std::to_string(n * sizeof(T)) + " bytes failed");
    }
    ~DevAlloc() { reset(); }
    DevAlloc(DevAlloc&& o) noexcept
        : q_(std::move(o.q_)), p_(std::exchange(o.p_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    DevAlloc& operator=(DevAlloc&& o) noexcept {
        if (this != &o) {
            reset();
            q_ = std::move(o.q_);
            p_ = std::exchange(o.p_, nullptr);
            size_ = std::exchange(o.size_, 0);
        }
        return *this;
    }

    T* get() const { return p_; }
    size_t size() const { return size_; }
    // Drops ownership without freeing: used to quarantine USM when a peer queue drain fails.
    void leak() noexcept {
        p_ = nullptr;
        size_ = 0;
    }

private:
    void reset() noexcept {
        if (p_ && QueueDrain::drain(*q_)) {
            // free() may throw, and this runs in destructors.
            try {
                sycl::free(p_, *q_);
            } catch (const std::exception& e) {
                g_ltx25_drain_or_free_failures.fetch_add(1, std::memory_order_acq_rel);
                std::fprintf(stderr, "ltx25: device free failed: %s\n", e.what());
            } catch (...) {
                g_ltx25_drain_or_free_failures.fetch_add(1, std::memory_order_acq_rel);
                std::fprintf(stderr, "ltx25: device free failed\n");
            }
        }
        p_ = nullptr;
        size_ = 0;
    }
    std::optional<sycl::queue> q_;
    T* p_ = nullptr;
    size_t size_ = 0;
};

// Refuses a load that would spill card memory into host RAM: `bytes` must fit with `reserve` bytes left over. Needs a
// device that reports its free memory.
inline void require_free_vram(const sycl::queue& q, uint64_t bytes, uint64_t reserve = 0) {
    const sycl::device dev = q.get_device();
    if (!dev.has(sycl::aspect::ext_intel_free_memory))
        throw std::runtime_error("the device does not report free memory (is ZES_ENABLE_SYSMAN=1 set?); refusing to load LTX 2.5 weights blind");
    const uint64_t have = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    if (have < reserve || have - reserve < bytes)
        throw std::runtime_error("card has " + std::to_string(have) + " free bytes but LTX 2.5 needs " +
                                 std::to_string(bytes) + " plus a " + std::to_string(reserve) + " reserve");
}

namespace detail {
// The upload relies on dropping file pages to keep a 25 GB checkpoint out of host RAM, so a refusal stops the load.
inline void release_or_throw(const SingleSafetensorsFile& file, const StTensor& t, uint64_t off, size_t n) {
    if (!file.release(t, off, n))
        throw std::runtime_error(file.path() + ": cannot drop the file pages of " + t.name + ": " + std::strerror(errno));
}
} // namespace detail

// Copies a tensor's bytes to the device through one anonymous pageable host buffer so H2D never reads an unpinned
// file mapping directly. Each chunk is waited for before the buffer is reused or file pages are dropped.
inline void upload_raw(sycl::queue& q, const SingleSafetensorsFile& file, const StTensor& t, void* dst,
                       size_t chunk = kLtx25UploadChunk) {
    if (t.bytes == 0) return;
    ScopedHostStage<std::byte> host_stage(static_cast<size_t>(std::min<uint64_t>(t.bytes, chunk)), {&q});
    for_each_chunk(t.bytes, chunk, [&](uint64_t off, size_t n) {
        std::memcpy(host_stage.data(), file.bytes(t, off, n), n);
        q.memcpy(static_cast<std::byte*>(dst) + off, host_stage.data(), n);
        q.wait_and_throw();
        detail::release_or_throw(file, t, off, n);
    });
}

// BF16 tensors upload unchanged. F32 tensors are rounded on the host only when allow_rounding is set; without it a value
// BF16 cannot hold is an error. Returns the number of rounded values.
inline size_t upload_bf16(sycl::queue& q, const SingleSafetensorsFile& file, const StTensor& t, uint16_t* dst,
                          bool allow_rounding = false, size_t chunk = kLtx25UploadChunk) {
    if (t.dtype == StDtype::BF16) {
        upload_raw(q, file, t, dst, chunk);
        return 0;
    }
    if (t.dtype != StDtype::F32)
        throw std::runtime_error("upload_bf16: tensor " + t.name + " has dtype " + dtype_name(t.dtype));
    size_t inexact = 0;
    ScopedHostStage<uint16_t> staging(static_cast<size_t>(std::min<uint64_t>(chunk, t.bytes)) / 4, {&q});
    for_each_chunk(t.bytes, chunk, [&](uint64_t off, size_t n) {
        const std::span<uint16_t> part(staging.data(), n / 4);
        inexact += convert_f32_to_bf16(file.bytes(t, off, n), part);
        if (inexact && !allow_rounding)
            throw std::runtime_error("upload_bf16: tensor " + t.name + " has values BF16 cannot hold");
        q.memcpy(dst + off / 4, part.data(), part.size_bytes());
        q.wait_and_throw();
        detail::release_or_throw(file, t, off, n);
    });
    return inexact;
}

#endif // B70_SHARED_HOST_ONLY

} // namespace b70::ltx25
