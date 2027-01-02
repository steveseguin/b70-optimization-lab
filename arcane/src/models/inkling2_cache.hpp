#pragma once
// Inkling-2-Mini prefix state for the native graph (Wave-8W M7): an in-memory snapshot and a cache file of the state
// after the first n tokens, so a later request that starts with them reads only what follows. Clean-room for
// b70::Inkling2Graph (the legacy engine's snapshot / cache file were read for the idea: keep what later positions
// would overwrite, everything copied as it is, by position).
//
// The state is held in the one-card layout whatever the tensor-parallel width, so a state taken at TP = 1 restores at
// TP = 2 or 4 and the other way round (one-card sum order only; a partial-sum state names its topology, arith_id):
//   - every application's FP16 key and value rows of positions [n - count, n), all 8 KV heads per row (full-attention
//     applications: every position; windowed ones: the positions their ring holds);
//   - every application's convolution states (the 3 previous inputs of each K / V channel and of the two post-
//     convolutions), one-card channel order;
//   - the last logits row and the token chosen from it (the next one to feed; a file's must be that row's arg-max);
//   - the tokens read, and for every picture row among them its position and the digest of the row it stood for (a
//     state is reused only where the same ids still stand for the same rows);
//   - with a DFlash-2 drafter, its context inputs (the target taps) of the last WIN - 1 positions, from which the
//     drafter's own context is rebuilt on restore (the drafter only proposes guesses: the target checks every one, so
//     the emitted tokens never depend on it).
// Every value is copied bit for bit: a restored graph continues exactly as the uninterrupted one would.
// File format INKN0002: Header, tokens [n] int32, picture slots [picture_count] {pos, digest} uint64, logits [vocab]
// f32, convolution states f32, KV halfs, taps f32. The header names the model (tensor table and sampled weight bytes),
// the arithmetic, every size, and XXH64 digests of the header and of the payload; a reader checks all of it, the
// size, the tokens and the saved pick before it holds anything. A writer publishes through a unique temporary file in
// the same directory, synced, then renamed. Readers open without blocking and accept regular files only.
// Host memory is ordinary 4 KiB-aligned pageable RAM (PageAlignedBuffer); card copies are eager (copy, queue wait).
// Host-safe under -DB70_SHARED_HOST_ONLY: everything but the card-side kernels.

#include "platform.hpp"

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

#include <fcntl.h>
#include <stdlib.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <limits>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70::ink_state {

inline constexpr char file_magic[8] = {'I', 'N', 'K', 'N', '0', '0', '0', '2'};
inline constexpr int max_applications = 64;
// Ids from here up are picture rows (Inkling2Rank::picture_id0); every other token is below the vocabulary size.
inline constexpr int32_t picture_id0 = int32_t(1) << 30;

// A picture row fed at position pos: the XXH64 digest of the row's floats (Inkling2Graph::picture_digest).
struct PictureSlot {
    uint64_t pos = 0, digest = 0;
    bool operator==(const PictureSlot&) const = default;
};
static_assert(sizeof(PictureSlot) == 16, "ink_state::PictureSlot layout");

// The file header (and the header of an in-memory state; the digests are filled when it is written).
struct Header {
    char magic[8];
    uint64_t model_id;       // Inkling2Graph::model_identity(): tensor table and sampled weight bytes
    uint64_t arith_id;       // Inkling2Graph::arithmetic_identity(): one-card sum order (any TP) or the partial sums'
    uint64_t n;              // positions held
    uint64_t applications;   // 48
    uint64_t kv_width;       // KV heads x head width (1024)
    uint64_t conv_stride;    // floats of one application's convolution states
    uint64_t vocab;          // floats of the logits row
    uint64_t fcat;           // floats of one drafter tap row (0: no drafter context)
    uint64_t tap_count;      // drafter tap rows: positions [n - tap_count, n)
    int64_t next;            // the token chosen after position n - 1 (the arg-max of the logits row)
    uint64_t picture_count;  // picture slots
    uint64_t count[max_applications];   // KV positions held per application: [n - count, n)
    uint64_t payload_digest; // XXH64 of every byte after the header
    uint64_t header_digest;  // XXH64 of the header with this field 0
    uint64_t reserved[2];
};
static_assert(sizeof(Header) == 8 + 11 * 8 + 8 * max_applications + 4 * 8, "ink_state::Header layout");

// What a restoring graph requires of a state (Inkling2Graph::state_geometry).
struct Geometry {
    uint64_t model_id = 0, arith_id = 0, applications = 0, kv_width = 0, conv_stride = 0, vocab = 0;
    uint64_t fcat = 0;         // floats of a drafter tap row
    uint64_t tap_window = 0;   // tap rows of a whole drafter context (WIN - 1): a state carries min(n, this) or none
    // Positions application a must hold: min(n, keep[a]) (full attention: every position).
    std::array<uint64_t, max_applications> keep{};
};

// ---- XXH64 (Yann Collet's xxHash, 64-bit; streaming) ---------------------------------------------------------------
class Xxh64 {
public:
    explicit Xxh64(uint64_t seed = 0) : v_{seed + p1 + p2, seed + p2, seed, seed - p1}, seed_(seed) {}
    void update(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_ += n;
        if (fill_) {
            const size_t take = std::min(n, size_t(32) - fill_);
            std::memcpy(buf_ + fill_, p, take);
            fill_ += take; p += take; n -= take;
            if (fill_ < 32) return;
            stripe(buf_);
            fill_ = 0;
        }
        for (; n >= 32; p += 32, n -= 32) stripe(p);
        if (n) { std::memcpy(buf_, p, n); fill_ = n; }
    }
    uint64_t digest() const {
        uint64_t h;
        if (total_ >= 32) {
            h = std::rotl(v_[0], 1) + std::rotl(v_[1], 7) + std::rotl(v_[2], 12) + std::rotl(v_[3], 18);
            for (uint64_t v : v_) h = (h ^ round(0, v)) * p1 + p4;
        } else {
            h = seed_ + p5;
        }
        h += total_;
        const uint8_t* p = buf_;
        size_t n = fill_;
        for (; n >= 8; p += 8, n -= 8) h = std::rotl(h ^ round(0, load64(p)), 27) * p1 + p4;
        if (n >= 4) { h = std::rotl(h ^ (uint64_t(load32(p)) * p1), 23) * p2 + p3; p += 4; n -= 4; }
        for (; n; ++p, --n) h = std::rotl(h ^ (uint64_t(*p) * p5), 11) * p1;
        h ^= h >> 33; h *= p2; h ^= h >> 29; h *= p3; h ^= h >> 32;
        return h;
    }
    static uint64_t of(const void* data, size_t n, uint64_t seed = 0) {
        Xxh64 x(seed);
        x.update(data, n);
        return x.digest();
    }

private:
    static constexpr uint64_t p1 = 11400714785074694791ull, p2 = 14029467366897019727ull, p3 = 1609587929392839161ull,
                              p4 = 9650029242287828579ull, p5 = 2870177450012600261ull;
    static uint64_t round(uint64_t acc, uint64_t in) { return std::rotl(acc + in * p2, 31) * p1; }
    static uint64_t load64(const uint8_t* p) { uint64_t v; std::memcpy(&v, p, 8); return v; }   // little-endian host
    static uint32_t load32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
    void stripe(const uint8_t* p) {
        for (int i = 0; i < 4; ++i) v_[i] = round(v_[i], load64(p + 8 * i));
    }
    uint64_t v_[4];
    uint64_t seed_, total_ = 0;
    uint8_t buf_[32]{};
    size_t fill_ = 0;
};

// Bytes of a tensor that stand for its contents in a model identity: its size and up to four 256-byte windows (start,
// one third, two thirds, end). Different weights in the same layout differ there in practice; a few pages per tensor.
inline void sample_bytes(Xxh64& x, const uint8_t* p, size_t n) {
    const uint64_t n64 = n;
    x.update(&n64, sizeof(n64));
    if (!p || !n) return;
    constexpr size_t win = 256;
    if (n <= 4 * win) { x.update(p, n); return; }
    for (const size_t at : {size_t(0), n / 3, 2 * (n / 3), n - win}) x.update(p + std::min(at, n - win), win);
}

// The arg-max the head picks: the largest non-NaN value, the lowest index on ties, 0 when every value is NaN.
inline int32_t argmax_row(const float* v, size_t n) {
    float best = -std::numeric_limits<float>::infinity();
    int64_t id = -1;
    for (size_t k = 0; k < n; ++k)
        if (!std::isnan(v[k]) && (id < 0 || v[k] > best)) { best = v[k]; id = int64_t(k); }
    return id < 0 ? 0 : int32_t(id);
}

struct State {
    Header h{};
    std::vector<int32_t> tokens;         // [n]
    std::vector<PictureSlot> pictures;   // ascending positions; one per picture id among tokens
    PageAlignedBuffer<float> logits;     // [vocab]
    PageAlignedBuffer<float> conv;       // [applications][conv_stride]
    PageAlignedBuffer<uint16_t> kv;      // per application: K rows [count][kv_width], then V rows [count][kv_width]
    PageAlignedBuffer<float> taps;       // [tap_count][fcat]

    bool held() const { return h.n > 0; }
    size_t kv_offset(int a) const {      // halfs before application a's rows
        size_t off = 0;
        for (int b = 0; b < a; ++b) off += 2 * size_t(h.count[b]) * size_t(h.kv_width);
        return off;
    }
    size_t kv_halfs() const { return kv_offset(int(h.applications)); }
    // Host bytes this state holds (its file is the same size).
    size_t bytes() const {
        return sizeof(Header) + tokens.size() * sizeof(int32_t) + pictures.size() * sizeof(PictureSlot) +
               logits.count * sizeof(float) + conv.count * sizeof(float) + kv.count * sizeof(uint16_t) +
               taps.count * sizeof(float);
    }
    // ids start with the held tokens (equal or longer: a request that can continue from this state). The picture rows
    // among them are checked separately (Inkling2Graph::state_matches).
    bool fits(const std::vector<int32_t>& ids) const {
        return held() && ids.size() >= tokens.size() && std::equal(tokens.begin(), tokens.end(), ids.begin());
    }
};

enum class CaptureMode { strict, automatic };

// Keep the candidate private until every copy and the logits check have succeeded.
// Only these host allocations may fail softly for an automatic snapshot.
struct CaptureBuffers {
    State st;
    PageAlignedBuffer<float> local;
    PageAlignedBuffer<uint16_t> part;

    void reserve(const std::vector<int32_t>& tokens, const std::vector<PictureSlot>& pictures, size_t part_halfs) {
        st.tokens = tokens;
        st.pictures = pictures;
        st.logits.resize(size_t(st.h.vocab));
        st.conv.resize(size_t(st.h.applications * st.h.conv_stride));
        local.resize(st.conv.count);
        st.kv.resize(st.kv_halfs());
        part.resize(part_halfs);
        st.taps.resize(size_t(st.h.tap_count * st.h.fcat));
    }
};

namespace detail {
inline bool add_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a > std::numeric_limits<uint64_t>::max() - b) return false;
    out = a + b;
    return true;
}
inline bool mul_u64(uint64_t a, uint64_t b, uint64_t& out) {
    if (a != 0 && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}
inline uint64_t header_digest(Header h) {
    h.header_digest = 0;
    return Xxh64::of(&h, sizeof(h));
}
} // namespace detail

// Bytes of a state with this header, header included (overflow-checked; 0 when they do not fit in 64 bits or the
// application count is out of range). The same for its file and for its host copy (State::bytes).
inline uint64_t state_bytes(const Header& h) {
    using detail::add_u64;
    using detail::mul_u64;
    if (h.applications > uint64_t(max_applications)) return 0;
    uint64_t total = sizeof(Header), part = 0, kvh = 0;
    auto add = [&](uint64_t elems, uint64_t size) { return mul_u64(elems, size, part) && add_u64(total, part, total); };
    if (!add(h.n, sizeof(int32_t)) || !add(h.picture_count, sizeof(PictureSlot)) || !add(h.vocab, sizeof(float)))
        return 0;
    if (!mul_u64(h.applications, h.conv_stride, part) || !add(part, sizeof(float))) return 0;
    for (uint64_t a = 0; a < h.applications; ++a) {
        uint64_t rows = 0, width2 = 0;
        if (!mul_u64(2, h.kv_width, width2) || !mul_u64(h.count[a], width2, rows) || !add_u64(kvh, rows, kvh)) return 0;
    }
    if (!add(kvh, sizeof(uint16_t))) return 0;
    if (!mul_u64(h.tap_count, h.fcat, part) || !add(part, sizeof(float))) return 0;
    return total;
}

// Empty when header h is a state `want` can restore holding at most max_n positions; otherwise the reason. Checks the
// magic, the header digest (files: check_digest), the model and arithmetic, every size and position count, the tap
// geometry and the next token's range. Nothing else of the state is needed.
inline std::string header_error(const Header& h, const Geometry& want, uint64_t max_n, bool check_digest) {
    if (std::memcmp(h.magic, file_magic, sizeof(h.magic)) != 0) return "not an Inkling-2 state (magic INKN0002)";
    if (check_digest && detail::header_digest(h) != h.header_digest) return "header checksum mismatch (corrupt)";
    if (h.model_id != want.model_id) return "saved by another model (weights differ)";
    if (h.arith_id != want.arith_id) return "saved with another arithmetic (sum order / topology)";
    if (h.applications != want.applications || h.kv_width != want.kv_width || h.conv_stride != want.conv_stride ||
        h.vocab != want.vocab || h.applications > uint64_t(max_applications))
        return "saved with another engine geometry";
    if (h.n == 0) return "holds no positions";
    if (h.n > max_n) return "the context is too small for it (" + std::to_string(h.n) + " positions)";
    if (h.next < 0 || uint64_t(h.next) >= h.vocab) return "invalid next token";
    if (h.picture_count > h.n) return "invalid picture count";
    if (h.tap_count) {
        if (h.fcat != want.fcat || !want.fcat || h.tap_count != std::min(h.n, want.tap_window))
            return "invalid drafter context geometry";
    } else if (h.fcat) {
        return "invalid drafter context geometry";
    }
    for (int a = 0; a < max_applications; ++a) {
        if (uint64_t(a) >= h.applications) {
            if (h.count[a]) return "invalid position count";
            continue;
        }
        if (h.count[a] > h.n || h.count[a] < std::min(h.n, want.keep[size_t(a)])) return "invalid position count";
    }
    if (h.reserved[0] || h.reserved[1]) return "invalid header (reserved fields)";
    if (!state_bytes(h)) return "sizes overflow";
    return {};
}

// Empty when the tokens and picture slots agree: every token below the vocabulary or a picture id, and exactly one
// slot (ascending positions) per picture id.
inline std::string tokens_error(const std::vector<int32_t>& tokens, const std::vector<PictureSlot>& pictures,
                                uint64_t vocab) {
    size_t s = 0;
    for (size_t p = 0; p < tokens.size(); ++p) {
        const int32_t t = tokens[p];
        if (t >= picture_id0) {
            if (s >= pictures.size() || pictures[s].pos != p) return "picture slots do not match the tokens";
            ++s;
        } else if (t < 0 || uint64_t(t) >= vocab) {
            return "token " + std::to_string(t) + " at position " + std::to_string(p) + " is outside the vocabulary";
        }
    }
    if (s != pictures.size()) return "picture slots do not match the tokens";
    return {};
}

namespace detail {
[[noreturn]] inline void fail(const std::string& path, const std::string& why) {
    throw std::runtime_error("Inkling state file " + path + ": " + why);
}

// A state file opened for reading: without blocking (a FIFO or device never holds the caller), regular files only.
class Reader {
public:
    explicit Reader(const std::string& path) : path_(path) {
        fd_ = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
        if (fd_ < 0) fail(path_, std::strerror(errno));
        struct stat st {};
        if (::fstat(fd_, &st) != 0) { const int e = errno; ::close(fd_); fd_ = -1; fail(path_, std::strerror(e)); }
        if (!S_ISREG(st.st_mode) || st.st_size < 0) { ::close(fd_); fd_ = -1; fail(path_, "not a regular file"); }
        size_ = uint64_t(st.st_size);
    }
    ~Reader() { if (fd_ >= 0) ::close(fd_); }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;
    uint64_t size() const { return size_; }
    const std::string& path() const { return path_; }
    // n bytes into p (into the payload digest when digest is set).
    void get(void* p, size_t n, Xxh64* digest = nullptr) {
        auto* c = static_cast<char*>(p);
        while (n) {
            const ssize_t r = ::read(fd_, c, std::min(n, piece));
            if (r < 0 && errno == EINTR) continue;
            if (r < 0) fail(path_, std::string("read failed: ") + std::strerror(errno));
            if (r == 0) fail(path_, "shorter than its header says");
            if (digest) digest->update(c, size_t(r));
            c += r; n -= size_t(r); bytes += size_t(r);
        }
    }
    void drop_cache() { (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED); }
    size_t bytes = 0;

private:
    static constexpr size_t piece = size_t(64) << 20;
    std::string path_;
    int fd_ = -1;
    uint64_t size_ = 0;
};

// A unique temporary file beside `path` (mkostemp: O_CREAT | O_EXCL), removed unless publish() renamed it to path
// after a complete write and fsync. Concurrent writers never share a temporary file; the published file is whole.
class TempWriter {
public:
    explicit TempWriter(const std::string& path) : final_(path) {
        std::string tmpl = path + ".tmp.XXXXXX";
        fd_ = ::mkostemp(tmpl.data(), O_CLOEXEC);
        if (fd_ < 0) fail(path, std::string("cannot create a temporary file: ") + std::strerror(errno));
        tmp_ = tmpl;
        (void)::fchmod(fd_, 0644);
    }
    ~TempWriter() {
        if (fd_ >= 0) ::close(fd_);
        if (!published_) ::unlink(tmp_.c_str());
    }
    TempWriter(const TempWriter&) = delete;
    TempWriter& operator=(const TempWriter&) = delete;
    const std::string& temp_path() const { return tmp_; }
    void put(const void* p, size_t n, Xxh64* digest = nullptr) {
        if (digest) digest->update(p, n);
        const auto* c = static_cast<const char*>(p);
        while (n) {
            const ssize_t r = ::write(fd_, c, std::min(n, piece));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) fail(final_, std::string("write failed: ") + std::strerror(r < 0 ? errno : EIO));
            c += r; n -= size_t(r); bytes += size_t(r);
        }
    }
    void put_at(uint64_t off, const void* p, size_t n) {
        const auto* c = static_cast<const char*>(p);
        while (n) {
            const ssize_t r = ::pwrite(fd_, c, n, off_t(off));
            if (r < 0 && errno == EINTR) continue;
            if (r <= 0) fail(final_, std::string("write failed: ") + std::strerror(r < 0 ? errno : EIO));
            c += r; n -= size_t(r); off += uint64_t(r);
        }
    }
    // fsync, close, rename over path (atomic), then sync the directory (best effort). The bytes leave the page cache.
    void publish() {
        if (::fsync(fd_) != 0) fail(final_, std::string("fsync failed: ") + std::strerror(errno));
        (void)::posix_fadvise(fd_, 0, 0, POSIX_FADV_DONTNEED);
        const int fd = fd_;
        fd_ = -1;
        if (::close(fd) != 0) fail(final_, std::string("close failed: ") + std::strerror(errno));
        if (std::rename(tmp_.c_str(), final_.c_str()) != 0) fail(final_, std::string("rename failed: ") + std::strerror(errno));
        published_ = true;
        const size_t slash = final_.find_last_of('/');
        const std::string dir = slash == std::string::npos ? std::string(".") : final_.substr(0, std::max<size_t>(slash, 1));
        if (const int d = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC); d >= 0) {
            (void)::fsync(d);
            ::close(d);
        }
    }
    size_t bytes = 0;

private:
    static constexpr size_t piece = size_t(64) << 20;
    std::string final_, tmp_;
    int fd_ = -1;
    bool published_ = false;
};
} // namespace detail

// Writes the state to path (a unique temporary file in its directory, synced, then renamed). Returns the bytes written.
inline size_t save_file(const State& s, const std::string& path) {
    if (!s.held() || s.tokens.size() != s.h.n || s.pictures.size() != s.h.picture_count ||
        s.logits.count != s.h.vocab || s.conv.count != s.h.applications * s.h.conv_stride || s.kv.count != s.kv_halfs() ||
        s.taps.count != s.h.tap_count * s.h.fcat || !state_bytes(s.h))
        throw std::logic_error("Inkling state: nothing consistent to save");
    if (const std::string err = tokens_error(s.tokens, s.pictures, s.h.vocab); !err.empty())
        throw std::logic_error("Inkling state: " + err);
    Header h = s.h;
    std::memcpy(h.magic, file_magic, sizeof(h.magic));
    h.payload_digest = h.header_digest = 0;
    detail::TempWriter f(path);
    f.put(&h, sizeof(Header));   // rewritten with its digests below
    Xxh64 payload;
    f.put(s.tokens.data(), s.tokens.size() * sizeof(int32_t), &payload);
    if (!s.pictures.empty()) f.put(s.pictures.data(), s.pictures.size() * sizeof(PictureSlot), &payload);
    f.put(s.logits.data(), s.logits.count * sizeof(float), &payload);
    f.put(s.conv.data(), s.conv.count * sizeof(float), &payload);
    f.put(s.kv.data(), s.kv.count * sizeof(uint16_t), &payload);
    if (s.taps.count) f.put(s.taps.data(), s.taps.count * sizeof(float), &payload);
    h.payload_digest = payload.digest();
    h.header_digest = detail::header_digest(h);
    f.put_at(0, &h, sizeof(Header));
    const size_t bytes = f.bytes;
    f.publish();
    return bytes;
}

// The checked header of a state file: header_error, then the file's size against the one the header promises.
inline Header read_header(detail::Reader& f, const Geometry& want, uint64_t max_n) {
    if (f.size() < sizeof(Header)) detail::fail(f.path(), "shorter than its header");
    Header h{};
    f.get(&h, sizeof(Header));
    if (const std::string err = header_error(h, want, max_n, true); !err.empty()) detail::fail(f.path(), err);
    if (state_bytes(h) != f.size()) detail::fail(f.path(), "size does not match its header");
    return h;
}

// Reads a state file. Everything is checked before the large buffers are allocated (header, size, tokens, picture
// slots), and after reading: the payload digest and the saved pick against the saved logits row.
// A one-shot prompt can reject a different prefix before reading the bulky body. The caller's check only sees
// the parsed prefix of the same open file; a successful return still requires the full payload and logits checks.
template <class CheckPrefix>
inline State load_file_checked_prefix(const std::string& path, const Geometry& want, uint64_t max_n,
                                      CheckPrefix&& check_prefix) {
    detail::Reader f(path);
    State s;
    s.h = read_header(f, want, max_n);
    Xxh64 payload;
    s.tokens.resize(size_t(s.h.n));
    f.get(s.tokens.data(), s.tokens.size() * sizeof(int32_t), &payload);
    s.pictures.resize(size_t(s.h.picture_count));
    if (!s.pictures.empty()) f.get(s.pictures.data(), s.pictures.size() * sizeof(PictureSlot), &payload);
    if (const std::string err = tokens_error(s.tokens, s.pictures, s.h.vocab); !err.empty()) detail::fail(path, err);
    check_prefix(std::as_const(s));
    s.logits.resize(size_t(s.h.vocab));
    f.get(s.logits.data(), s.logits.count * sizeof(float), &payload);
    s.conv.resize(size_t(s.h.applications * s.h.conv_stride));
    f.get(s.conv.data(), s.conv.count * sizeof(float), &payload);
    s.kv.resize(s.kv_halfs());
    f.get(s.kv.data(), s.kv.count * sizeof(uint16_t), &payload);
    if (s.h.tap_count) {
        s.taps.resize(size_t(s.h.tap_count * s.h.fcat));
        f.get(s.taps.data(), s.taps.count * sizeof(float), &payload);
    }
    f.drop_cache();
    if (payload.digest() != s.h.payload_digest) detail::fail(path, "payload checksum mismatch (corrupt)");
    if (argmax_row(s.logits.data(), s.logits.count) != s.h.next)
        detail::fail(path, "the saved next token is not the arg-max of the saved logits row");
    return s;
}

inline State load_file(const std::string& path, const Geometry& want, uint64_t max_n) {
    return load_file_checked_prefix(path, want, max_n, [](const State&) {});
}

// The tokens of a state file (empty when it is not one this graph can restore or holds more than max_n positions).
inline std::vector<int32_t> file_tokens(const std::string& path, const Geometry& want, uint64_t max_n) {
    try {
        detail::Reader f(path);
        const Header h = read_header(f, want, max_n);
        std::vector<int32_t> t(size_t(h.n));
        f.get(t.data(), t.size() * sizeof(int32_t));
        f.drop_cache();
        return t;
    } catch (const std::exception&) {
        return {};
    }
}

// Runs of consecutive slots for positions [p0, p1) of a cache whose slot is position & mask: f(slot, first, count),
// first = position - p0.
template <class F> void slot_runs(int64_t p0, int64_t p1, int64_t mask, F&& f) {
    for (int64_t p = p0; p < p1;) {
        const int64_t s = p & mask, n = std::min(p1 - p, mask - s + 1);
        f(s, p - p0, n);
        p += n;
    }
}

#ifndef B70_SHARED_HOST_ONLY
// ---- Card side: a transposed value cache's rows of consecutive positions ------------------------------------------
// Copies are eager: the in-order queue is waited (never an event of it: rank queues may discard their events).
inline void copy_wait(sycl::queue& q, void* dst, const void* src, size_t bytes) {
    q.memcpy(dst, src, bytes);
    q.wait_and_throw();
}
// Drains the queues when the scope it closes is left by an exception. Declare it after the host buffers a transfer
// uses (so it runs first and a copy never outlives its buffer).
struct DrainOnThrow {
    std::vector<sycl::queue*> queues;
    sycl::queue* single_queue = nullptr;
    int pending = std::uncaught_exceptions();
    DrainOnThrow() = default;
    explicit DrainOnThrow(sycl::queue& q) noexcept : single_queue(&q) {}
    explicit DrainOnThrow(std::vector<sycl::queue*> qs) : queues(std::move(qs)) {}
    DrainOnThrow(const DrainOnThrow&) = delete;
    DrainOnThrow& operator=(const DrainOnThrow&) = delete;
    ~DrainOnThrow() {
        if (std::uncaught_exceptions() <= pending) return;
        if (single_queue) {
            try { single_queue->wait(); } catch (...) {}
        } else {
            for (auto* q : queues) {
                try { q->wait(); } catch (...) {}
            }
        }
    }
};

struct StateKernel {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};
// out[p][c] = Vt[c][slot(p0 + p)] (positions p < n, channels c < kd; slot = position & mask), FP16 bits.
struct ValueRows : StateKernel {
    const uint16_t* vt;
    uint16_t* rows;
    int kd, vld, mask, p0, n;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= size_t(n) * size_t(kd)) return;
        const int p = int(i / size_t(kd)), c = int(i % size_t(kd));
        rows[i] = vt[size_t(c) * size_t(vld) + size_t((p0 + p) & mask)];
    }
};
// Vt[c][slot(p0 + p)] = rows[p][c].
struct ValueScatter : StateKernel {
    const uint16_t* rows;
    uint16_t* vt;
    int kd, vld, mask, p0, n;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= size_t(n) * size_t(kd)) return;
        const int p = int(i / size_t(kd)), c = int(i % size_t(kd));
        vt[size_t(c) * size_t(vld) + size_t((p0 + p) & mask)] = rows[i];
    }
};
inline sycl::nd_range<1> rows_range(int n, int kd) {
    const size_t items = size_t(n) * size_t(kd);
    return sycl::nd_range<1>((items + 255) / 256 * 256, 256);
}
inline void value_rows(sycl::queue& q, const uint16_t* vt, int kd, int vld, int mask, int p0, int n, uint16_t* rows) {
    q.parallel_for(rows_range(n, kd), ValueRows{{}, vt, rows, kd, vld, mask, p0, n});
    q.wait_and_throw();
}
inline void value_scatter(sycl::queue& q, const uint16_t* rows, int kd, int vld, int mask, int p0, int n, uint16_t* vt) {
    q.parallel_for(rows_range(n, kd), ValueScatter{{}, rows, vt, kd, vld, mask, p0, n});
    q.wait_and_throw();
}

// In-order queues serialize the two scratch users. Wait once before host access or scratch reuse,
// without requesting events (rank queues may discard them).
inline void value_rows_copy_wait(sycl::queue& q, const uint16_t* vt, int kd, int vld, int mask, int p0, int n,
                                 uint16_t* scratch, uint16_t* dst) {
    if (!q.is_in_order()) throw std::invalid_argument("Inkling state: value_rows_copy_wait requires an in-order queue");
    q.parallel_for(rows_range(n, kd), ValueRows{{}, vt, scratch, kd, vld, mask, p0, n});
    q.memcpy(dst, scratch, size_t(n) * size_t(kd) * sizeof(uint16_t));
    q.wait_and_throw();
}
inline void copy_value_scatter_wait(sycl::queue& q, const uint16_t* src, uint16_t* scratch, int kd, int vld,
                                    int mask, int p0, int n, uint16_t* vt) {
    if (!q.is_in_order()) throw std::invalid_argument("Inkling state: copy_value_scatter_wait requires an in-order queue");
    q.memcpy(scratch, src, size_t(n) * size_t(kd) * sizeof(uint16_t));
    q.parallel_for(rows_range(n, kd), ValueScatter{{}, scratch, vt, kd, vld, mask, p0, n});
    q.wait_and_throw();
}
#endif // B70_SHARED_HOST_ONLY

// ---- In-memory snapshot ----------------------------------------------------------------------------------------
// try_take() after a prompt keeps the state in host memory; a later request that fits() (the same tokens, the same
// picture rows) restores it and reads only its remaining tokens. INK_SNAP=0: never taken (an explicitly loaded cache
// file is held apart from it and consulted either way).
template <class Graph> struct Snapshot {
    State st;
    size_t accepted = 0, skipped = 0;
    bool on = [] {
        const char* v = std::getenv("INK_SNAP");
        return !(v && *v && std::atoi(v) == 0);
    }();
    bool try_take(Graph& g, const std::vector<int32_t>& ids, State* saved = nullptr) {
        if (!on) return false;
        clear();  // release the previous prefix before reserving its replacement
        if (saved) {
            st = std::move(*saved);
        } else if constexpr (requires { g.capture_state(ids, CaptureMode::automatic); }) {
            st = g.capture_state(ids, CaptureMode::automatic);
            if (!st.held()) {
                ++skipped;
                std::fprintf(stderr, "[b70_engine] snapshot: skipped (%zu positions, host reservation failed)\n",
                             ids.size());
                return false;
            }
        } else {
            st = g.capture_state(ids);  // graphs without a separate reservation phase remain strict
        }
        ++accepted;
        return true;
    }
    bool fits(const Graph& g, const std::vector<int32_t>& ids) const { return st.fits(ids) && g.state_matches(st, ids); }
    // The next token after the held prefix (the graph is then at st.h.n positions).
    int32_t restore(Graph& g) { return g.restore_state(st); }
    void clear() { st = State{}; }
};

// ---- Same-slot prefix (#819) -----------------------------------------------------------------------------------
// The full-attention visits hold 32 KiB per position, so past ~24K positions a portable State exceeds the 1 GiB
// INK_SNAP_MAX_MB and nothing was kept. Those rows are append-only, though: after a prompt of n tokens, decoding only
// writes rows >= n. A same-slot state keeps just what decoding overwrites (the windowed tails, convolutions, drafter
// taps, logits row, tokens: ~239 MiB at any length) and leaves rows [0, n) of the 16 full-attention K/V planes on the
// card. It is valid only on exactly those planes, so it names them: the VMM allocation generation (every release bumps
// it, which also catches a re-grown plane at the same address), the V pitch, the 16 plane addresses, and the ticket of
// the graph's SameSlotGuard (a rewind below n or a sampled step voids it). It is never written to a file.
// Everything here is host-only, without SYCL: tests/test_inkling2_same_slot_wire_819_cpu.cpp runs it directly.
// Oracle: tests/test_inkling2_same_slot_prefix_reuse_819_cpu.cpp. Its per-plane digests are not computed here (that
// would read every kept row back from the card); generation, pitch, addresses and ticket stand in for them.

inline constexpr int same_slot_planes = 16;   // 8 full-attention visits: K in plane 2 i, V in plane 2 i + 1

// Why a same-slot state cannot be taken or used (none: it can).
enum class SameSlotMiss : int {
    none = 0, disabled, longer_file, not_held, unusable, cancelled, unchecked_rows, selection, pictures, multi_rank,
    not_paged, identity, alloc_generation, addresses, pitch, coverage, voided, prefix,
};
inline const char* same_slot_miss_name(SameSlotMiss m) noexcept {
    constexpr const char* names[] = {"none", "disabled", "the held cache file covers more", "nothing held",
                                     "the graph needs a reset", "cancelled", "unchecked rows", "sampling or JSON",
                                     "pictures", "more than one card", "no paged KV", "model or mode changed",
                                     "KV planes released", "KV planes moved", "V pitch changed", "rows not covered",
                                     "rewound or sampled since", "the prompt does not start with it"};
    const auto i = static_cast<size_t>(m);
    return i < std::size(names) ? names[i] : "?";
}

// What the kept values depend on besides the tokens.
struct SameSlotIdentity {
    uint64_t model_id = 0, arith_id = 0;   // as in Header
    uint64_t draft_id = 0, vision_id = 0;  // drafter geometry and draft ceiling; image projector (0: none)
    int mode = 0;                          // the engine's QualityMode
    bool operator==(const SameSlotIdentity&) const = default;
};

// The planes a graph holds now (Inkling2Rank::full_kv_planes).
struct SameSlotPlanes {
    uint64_t vmm_alloc_gen = 0;
    size_t v_pitch = 0;      // rows of every V channel; 0 when unset or not the same on all eight visits
    size_t committed = 0;    // rows mapped on every plane
    std::array<uintptr_t, same_slot_planes> va_tags{};
    bool paged = false;
};

// A graph's live state as far as a same-slot state is concerned (Inkling2Graph::same_slot_live).
struct SameSlotLive {
    SameSlotPlanes planes;
    SameSlotIdentity id;
    uint64_t ticket = 0;     // SameSlotGuard::ticket()
    size_t position = 0;
    int tp_world = 1;
    bool usable = true, cancelled = false, unchecked_rows = false, selection = false, pictures = false;
};

// The graph's side of the contract: which captured prefix is still intact below the live position. One prefix at a
// time; arm() voids the one before.
class SameSlotGuard {
public:
    uint64_t arm(size_t prefix_len) noexcept { prefix_len_ = prefix_len; return ticket_ = ++issued_; }
    void invalidate() noexcept { ticket_ = 0; prefix_len_ = 0; }
    // The position went back to new_pos: rows >= new_pos will be written again.
    void rewound(size_t new_pos) noexcept { if (new_pos < prefix_len_) invalidate(); }
    uint64_t ticket() const noexcept { return ticket_; }   // 0: none

private:
    uint64_t issued_ = 0, ticket_ = 0;
    size_t prefix_len_ = 0;
};

// The live state allows neither taking nor using a same-slot state.
inline SameSlotMiss same_slot_state_miss(const SameSlotLive& live) noexcept {
    if (!live.usable) return SameSlotMiss::unusable;
    if (live.cancelled) return SameSlotMiss::cancelled;
    if (live.unchecked_rows) return SameSlotMiss::unchecked_rows;
    if (live.selection) return SameSlotMiss::selection;
    if (live.pictures) return SameSlotMiss::pictures;
    if (live.tp_world != 1) return SameSlotMiss::multi_rank;
    if (!live.planes.paged) return SameSlotMiss::not_paged;
    return SameSlotMiss::none;
}

struct SameSlotState {
    uint64_t vmm_alloc_gen = 0, ticket = 0;
    size_t bound_v_pitch = 0, prefix_len = 0;
    std::array<uintptr_t, same_slot_planes> va_tags{};
    SameSlotIdentity id;
    State mut;   // a State whose full-attention applications hold no rows (omit_full_attention)

    bool held() const { return prefix_len > 0 && mut.held(); }
    size_t bytes() const { return mut.bytes(); }
    void bind(const SameSlotLive& live, uint64_t guard_ticket) noexcept {
        vmm_alloc_gen = live.planes.vmm_alloc_gen;
        bound_v_pitch = live.planes.v_pitch;
        va_tags = live.planes.va_tags;
        id = live.id;
        prefix_len = live.position;
        ticket = guard_ticket;
    }
    // none: req_tokens can continue from this state on the live planes, [0, prefix_len) as they stand.
    SameSlotMiss miss(const SameSlotLive& live, const std::vector<int32_t>& req_tokens) const noexcept {
        if (!held() || mut.tokens.size() != prefix_len || !mut.pictures.empty()) return SameSlotMiss::not_held;
        if (const auto m = same_slot_state_miss(live); m != SameSlotMiss::none) return m;
        if (live.id != id) return SameSlotMiss::identity;
        const auto& p = live.planes;
        if (p.vmm_alloc_gen != vmm_alloc_gen) return SameSlotMiss::alloc_generation;
        if (p.va_tags != va_tags || std::find(va_tags.begin(), va_tags.end(), uintptr_t(0)) != va_tags.end())
            return SameSlotMiss::addresses;
        if (p.v_pitch != bound_v_pitch) return SameSlotMiss::pitch;
        if (p.v_pitch < prefix_len || p.committed < prefix_len || live.position < prefix_len)
            return SameSlotMiss::coverage;
        if (!ticket || live.ticket != ticket) return SameSlotMiss::voided;
        if (req_tokens.size() < prefix_len ||
            !std::equal(mut.tokens.begin(), mut.tokens.end(), req_tokens.begin()))
            return SameSlotMiss::prefix;
        if (std::any_of(req_tokens.begin(), req_tokens.end(), [](int32_t t) { return t >= picture_id0; }))
            return SameSlotMiss::pictures;
        return SameSlotMiss::none;
    }
    bool matches_live_kv(const SameSlotLive& live, const std::vector<int32_t>& req_tokens) const noexcept {
        return miss(live, req_tokens) == SameSlotMiss::none;
    }
};

// The header of a same-slot state from a whole state's: no rows for the full-attention applications (il % 6 == 5).
// header_error refuses it wherever a portable state is wanted (Geometry::keep asks for every position there).
inline void omit_full_attention(Header& h) noexcept {
    for (uint64_t il = 5; il < std::min(h.applications, uint64_t(max_applications)); il += 6) h.count[il] = 0;
}
// What a graph requires of a same-slot state: its own geometry, without the full-attention rows.
inline Geometry same_slot_geometry(Geometry g) noexcept {
    for (uint64_t il = 5; il < std::min(g.applications, uint64_t(max_applications)); il += 6) g.keep[size_t(il)] = 0;
    return g;
}

// Serving: the one same-slot state an engine keeps. Opt-in with INK_SAME_SLOT=1; INK_SNAP=0 turns it off too.
struct SameSlot {
    SameSlotState st;
    size_t accepted = 0, skipped = 0, rolled_back = 0, hits = 0;
    int mode = 0;   // SameSlotIdentity::mode of the engine
    bool on = env_flag("INK_SAME_SLOT", false);
    void clear() { st = SameSlotState{}; }
};

// want more bytes next to `held` stay within cap.
inline bool snap_fits(uint64_t want, uint64_t held, uint64_t cap) noexcept { return want <= cap && held <= cap - want; }
inline size_t snap_cap_bytes() { return size_t(std::max(1, env_int("INK_SNAP_MAX_MB", 1024))) << 20; }

// The reset before a prompt read from position 0 has released the planes: free the state bound to them.
// (Keeper: NativeInklingEngine::Impl; the engine tests' keepers may have no same_slot.)
template <class Keeper> void drop_same_slot(Keeper& k) {
    if constexpr (requires { k.same_slot.clear(); }) k.same_slot.clear();
}

// Serving: keep the state after a prompt, for a later request that starts with it, within INK_SNAP_MAX_MB (1024) of
// host memory including the held cache file. Either the portable snapshot or the same-slot state, never both: the
// snapshot whenever it fits (it survives a reset), otherwise the same-slot state where the graph allows one. A
// replacement is built privately. Without host memory for it, or on any error, the same-slot path leaves what was kept
// as it was; on success the old state is freed before the new one is published. (The snapshot itself is still
// replaced free-first, Snapshot::try_take.) keep_ms grows by the time spent copying.
template <class Keeper, class Graph>
void keep_prompt_state(Keeper& k, Graph& g, const std::vector<int32_t>& ids, State* saved, double& keep_ms) {
    using clock = std::chrono::steady_clock;
    const auto add_ms = [&](clock::time_point t) {
        const double ms = std::chrono::duration<double, std::milli>(clock::now() - t).count();
        keep_ms += ms;
        return ms;
    };
    constexpr double mib = double(1u << 20);
    constexpr bool has_same_slot = requires { k.same_slot.st; };
    const size_t want = g.capture_bytes(), kept = k.held.held() ? k.held.bytes() : 0, cap = snap_cap_bytes();
    if (snap_fits(want, kept, cap)) {
        const auto t = clock::now();
        bool captured = false;
        if constexpr (has_same_slot) {   // set aside, so the two are never both kept; back if nothing replaces it
            SameSlotState prior = std::exchange(k.same_slot.st, SameSlotState{});
            try {
                captured = k.snap.try_take(g, ids, saved);
            } catch (...) {
                k.same_slot.st = std::move(prior);
                throw;
            }
            if (!captured) k.same_slot.st = std::move(prior);
        } else {
            captured = k.snap.try_take(g, ids, saved);
        }
        const double ms = add_ms(t);
        if (captured)
            std::fprintf(stderr, "[b70_engine] snapshot: %zu positions kept (%.1f MiB, %.3f s)\n", ids.size(),
                         double(k.snap.st.bytes()) / mib, ms / 1e3);
        return;
    }
    ++k.snap.skipped;
    std::fprintf(stderr, "[b70_engine] snapshot: %zu positions not kept (%.1f MiB%s exceeds INK_SNAP_MAX_MB)\n",
                 ids.size(), double(want) / mib, kept ? " with the held cache file" : "");
    if constexpr (has_same_slot) {
        auto& slot = k.same_slot;
        if (!slot.on) return;
        if (const auto m = same_slot_state_miss(g.same_slot_live(slot.mode)); m != SameSlotMiss::none) {
            ++slot.skipped;
            std::fprintf(stderr, "[b70_engine] same-slot: not kept (%s)\n", same_slot_miss_name(m));
            return;
        }
        const size_t part = g.same_slot_capture_bytes();
        if (!part || !snap_fits(part, kept, cap)) {
            ++slot.skipped;
            slot.clear();
            if (k.snap.st.held() && !snap_fits(k.snap.st.bytes(), kept, cap)) k.snap.clear();
            std::fprintf(stderr, "[b70_engine] same-slot: %zu positions not kept (%.1f MiB exceeds INK_SNAP_MAX_MB)\n",
                         ids.size(), double(part) / mib);
            return;
        }
        const auto t = clock::now();
        SameSlotState next = g.capture_same_slot(ids, slot.mode);
        const double ms = add_ms(t);
        if (!next.held()) {
            ++slot.rolled_back;
            std::fprintf(stderr, "[b70_engine] same-slot: skipped (%zu positions, host reservation failed)\n", ids.size());
            return;
        }
        k.snap.clear();
        slot.clear();
        slot.st = std::move(next);
        ++slot.accepted;
        std::fprintf(stderr, "[b70_engine] same-slot: %zu positions kept in place (%.1f MiB on the host, %.3f s)\n",
                     ids.size(), double(slot.st.bytes()) / mib, ms / 1e3);
    }
}

// Before any reset: whether a prompt that replaces the live sequence can continue from the kept same-slot state.
// Changes nothing. An explicit cache file to load or save, or a held one that covers more, goes the ordinary way.
template <class Keeper, class Graph>
SameSlotMiss same_slot_probe(const Keeper& k, const Graph& g, const std::vector<int32_t>& ids) {
    if (!k.snapshots || !k.same_slot.on || !k.cache_load_path.empty() || !k.cache_save_path.empty())
        return SameSlotMiss::disabled;
    if (const auto m = k.same_slot.st.miss(g.same_slot_live(k.same_slot.mode), ids); m != SameSlotMiss::none) return m;
    if (k.held.held() && k.held.tokens.size() > k.same_slot.st.prefix_len && g.state_matches(k.held, ids))
        return SameSlotMiss::longer_file;
    return SameSlotMiss::none;
}

} // namespace b70::ink_state
