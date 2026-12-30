#pragma once
// runtime/dense_prefix_ckpt.hpp — Wave-18N (Issue #416): opt-in exact-prefix checkpoints for the Dense --serve worker.
//
// Host-only (no SYCL). Included by exactly two translation units:
//   - tools/b70_engine.cpp         : --prefix-cache-dir / --prefix-cache-max-bytes, @@CAP prefix_ckpt=, the PC commands
//   - src/models/other_models_tu.cpp: make_dense_graph_ops(), the DenseGraph adapter behind GraphOps
// Nothing here runs, allocates or touches the disk unless b70_engine was started with --prefix-cache-dir.
//
// One entry per id: <dir>/ckpt_<hex(SHA-256(id))>.arcpckp, so no id can name a path outside <dir>. Layout:
//   header   "ARCPCKP1", version 2, endian tag 0x01020304, header size, then
//            weights identity   total bytes and shard count of every loaded GGUF file, SHA-256 of all of their bytes
//                               plus the loaded tensor table (gguf_loaded_weights_digest; Issue #418), architecture
//                               and hyperparameters (float fields as bit patterns)
//            tokenizer identity SHA-256 of the loaded vocabulary + SHA-256 of the GGUF metadata and tensor table
//            runtime contract   layout 1, FP16 KV, lossless, TP 1, one slot, prefill flags, engine build tag
//            entry              the exact id bytes, positions (>= 1), token bytes, payload bytes
//            SHA-256 of the header bytes above
//   tokens   int32[positions]
//   payload  K/V rows [0, positions) of every layer, FP16, in DenseGraph::hc_visit(0, positions) order
//   trailer  SHA-256 of every byte before it
// A save stores one position less than the live sequence (cur_pos - 1). Resuming therefore always evaluates at
// least the prompt's final token, so the next-token logits, the greedy or sampled pick and the sampler position
// come from the model itself; no logits or sampler state are ever stored.
// Writes go to a 0600 temporary sibling (O_CREAT|O_EXCL on POSIX) and are renamed over the entry. Entries are
// evicted oldest-first (last_write_time, then file name; a hit refreshes the time) to stay within max_bytes.
// Host memory: ordinary pageable PageAlignedBuffer / std::vector only (no USM host memory, no mlock).
// Version 1 entries (Wave-18N) bound the weights by a 384 KiB sample only; they now miss as option_mismatch.
// SHA-256 runs on the x86 SHA extensions when the CPU has them (host code only, never in a SYCL device pass) and on
// the portable scalar rounds otherwise; both produce the same digest (tests/test_dense_prefix_ckpt.py).

#include "platform.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && \
    (defined(__GNUC__) || defined(__clang__) || defined(_MSC_VER)) && \
    !defined(__SYCL_DEVICE_ONLY__)
#define B70_PCKPT_SHA_NI 1
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <cpuid.h>
#endif
#include <immintrin.h>
#else
#define B70_PCKPT_SHA_NI 0
#endif

namespace b70 {
class ModelGraphBase;
}

namespace b70::pckpt {

namespace fs = std::filesystem;
using Digest = std::array<uint8_t, 32>;

inline constexpr uint64_t kDefaultMaxBytes = 536870912ull;   // 512 MiB
inline constexpr size_t kMaxIdLen = 64;
inline constexpr uint32_t kFormatVersion = 2;   // 1 = Wave-18N sampled weights digest
inline constexpr uint32_t kEndianTag = 0x01020304u;
inline constexpr uint32_t kLayoutVersion = 1;
inline constexpr char kMagic[8] = {'A', 'R', 'C', 'P', 'C', 'K', 'P', '1'};
inline constexpr std::string_view kEntryPrefix = "ckpt_";
inline constexpr std::string_view kEntryExt = ".arcpckp";
inline constexpr size_t kFixedPrefixBytes = 24;     // magic, version, endian tag, header size, reserved
inline constexpr size_t kMaxHeaderBytes = 4096;
inline constexpr size_t kMaxNameBytes = 256;        // architecture and engine tag strings

// ---------------------------------------------------------------------------------------------------------------
// SHA-256 (FIPS 180-4)
// ---------------------------------------------------------------------------------------------------------------
inline constexpr uint32_t kSha256K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

#if B70_PCKPT_SHA_NI
// SHA-NI + SSE4.1 + SSSE3, checked once per process with CPUID.
inline bool sha_ni_supported() noexcept {
    static const bool ok = [] {
#if defined(_MSC_VER)
        int regs[4] = {};
        __cpuid(regs, 0);
        if (regs[0] < 7) return false;
        __cpuid(regs, 1);
        const bool sse = (static_cast<unsigned>(regs[2]) & (1u << 19)) != 0 &&
                         (static_cast<unsigned>(regs[2]) & (1u << 9)) != 0;   // SSE4.1, SSSE3
        if (!sse) return false;
        __cpuidex(regs, 7, 0);
        return (static_cast<unsigned>(regs[1]) & (1u << 29)) != 0;   // SHA
#else
        unsigned a = 0, b = 0, c = 0, d = 0;
        if (!__get_cpuid(1, &a, &b, &c, &d)) return false;
        const bool sse = (c & (1u << 19)) != 0 && (c & (1u << 9)) != 0;   // SSE4.1, SSSE3
        if (!sse || __get_cpuid_max(0, nullptr) < 7) return false;
        a = b = c = d = 0;
        __cpuid_count(7, 0, a, b, c, d);
        return (b & (1u << 29)) != 0;   // SHA
#endif
    }();
    return ok;
}

// `nblocks` 64-byte blocks through the SHA-NI rounds (state in the usual a..h order).
#if defined(__GNUC__) || defined(__clang__)
__attribute__((target("sha,sse4.1,ssse3")))
#endif
inline void sha256_blocks_ni(uint32_t* state, const uint8_t* p, size_t nblocks) noexcept {
#if defined(__GNUC__) || defined(__clang__)
    using UnalignedM128i = __m128i_u;
#else
    using UnalignedM128i = __m128i;
#endif
    const __m128i kBswap = _mm_set_epi64x(0x0c0d0e0f08090a0bll, 0x0405060700010203ll);
    __m128i tmp = _mm_loadu_si128(reinterpret_cast<const UnalignedM128i*>(state));
    __m128i st1 = _mm_loadu_si128(reinterpret_cast<const UnalignedM128i*>(state + 4));
    tmp = _mm_shuffle_epi32(tmp, 0xB1);        // CDAB
    st1 = _mm_shuffle_epi32(st1, 0x1B);        // EFGH
    __m128i st0 = _mm_alignr_epi8(tmp, st1, 8);   // ABEF
    st1 = _mm_blend_epi16(st1, tmp, 0xF0);     // CDGH
    for (; nblocks > 0; --nblocks, p += 64) {
        const __m128i save0 = st0, save1 = st1;
        __m128i x[4];
#if defined(__GNUC__) || defined(__clang__)
#pragma GCC unroll 16
#endif
        for (int i = 0; i < 16; ++i) {
            __m128i& w = x[i & 3];
            if (i < 4) {
                w = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const UnalignedM128i*>(p + 16 * i)), kBswap);
            } else {
                // W[t] = s1(W[t-2]) + W[t-7] + s0(W[t-15]) + W[t-16] for the four words of group i.
                const __m128i prev = x[(i + 3) & 3];
                w = _mm_add_epi32(_mm_sha256msg1_epu32(w, x[(i + 1) & 3]), _mm_alignr_epi8(prev, x[(i + 2) & 3], 4));
                w = _mm_sha256msg2_epu32(w, prev);
            }
            __m128i m = _mm_add_epi32(w, _mm_loadu_si128(reinterpret_cast<const UnalignedM128i*>(kSha256K + 4 * i)));
            st1 = _mm_sha256rnds2_epu32(st1, st0, m);
            m = _mm_shuffle_epi32(m, 0x0E);
            st0 = _mm_sha256rnds2_epu32(st0, st1, m);
        }
        st0 = _mm_add_epi32(st0, save0);
        st1 = _mm_add_epi32(st1, save1);
    }
    tmp = _mm_shuffle_epi32(st0, 0x1B);        // FEBA
    st1 = _mm_shuffle_epi32(st1, 0xB1);        // DCHG
    st0 = _mm_blend_epi16(tmp, st1, 0xF0);     // DCBA
    st1 = _mm_alignr_epi8(st1, tmp, 8);        // HGFE
    _mm_storeu_si128(reinterpret_cast<UnalignedM128i*>(state), st0);
    _mm_storeu_si128(reinterpret_cast<UnalignedM128i*>(state + 4), st1);
}
#else
inline bool sha_ni_supported() noexcept { return false; }
#endif

class Sha256 {
public:
    Sha256() noexcept : hw_(sha_ni_supported()) { reset(); }
    // force_scalar: always use the portable rounds (the differential tests compare both paths).
    explicit Sha256(bool force_scalar) noexcept : hw_(!force_scalar && sha_ni_supported()) { reset(); }
    bool uses_sha_ni() const noexcept { return hw_; }
    void reset() noexcept {
        h_ = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        used_ = 0;
        bytes_ = 0;
    }
    void update(const void* data, size_t n) noexcept {
        if (n == 0) return;
        const auto* p = static_cast<const uint8_t*>(data);
        bytes_ += n;
        if (used_) {
            const size_t take = std::min(n, buf_.size() - used_);
            std::memcpy(buf_.data() + used_, p, take);
            used_ += take;
            p += take;
            n -= take;
            if (used_ < buf_.size()) return;
            blocks(buf_.data(), 1);
            used_ = 0;
        }
        if (n >= 64) {
            blocks(p, n / 64);
            p += n & ~size_t{63};
            n &= 63;
        }
        if (n) std::memcpy(buf_.data(), p, n);
        used_ = n;
    }
    Digest finish() noexcept {
        const uint64_t bits = bytes_ * 8u;
        const uint8_t one = 0x80;
        update(&one, 1);
        const uint8_t zero[64] = {};
        update(zero, used_ <= 56 ? 56 - used_ : 120 - used_);
        uint8_t len[8];
        for (int i = 0; i < 8; ++i) len[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        update(len, 8);
        Digest out{};
        for (int i = 0; i < 8; ++i)
            for (int b = 0; b < 4; ++b) out[size_t(4 * i + b)] = static_cast<uint8_t>(h_[size_t(i)] >> (24 - 8 * b));
        reset();
        return out;
    }

private:
    bool hw_ = false;
    std::array<uint32_t, 8> h_{};
    std::array<uint8_t, 64> buf_{};
    size_t used_ = 0;
    uint64_t bytes_ = 0;

    void blocks(const uint8_t* p, size_t n) noexcept {
#if B70_PCKPT_SHA_NI
        if (hw_) {
            sha256_blocks_ni(h_.data(), p, n);
            return;
        }
#endif
        for (; n > 0; --n, p += 64) block(p);
    }

    // The portable FIPS 180-4 rounds: the reference every accelerated path must match.
    void block(const uint8_t* p) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(p[4 * i]) << 24) | (uint32_t(p[4 * i + 1]) << 16) | (uint32_t(p[4 * i + 2]) << 8) |
                   uint32_t(p[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = std::rotr(w[i - 15], 7) ^ std::rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = std::rotr(w[i - 2], 17) ^ std::rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (std::rotr(e, 6) ^ std::rotr(e, 11) ^ std::rotr(e, 25)) + ((e & f) ^ (~e & g)) +
                                kSha256K[i] + w[i];
            const uint32_t t2 = (std::rotr(a, 2) ^ std::rotr(a, 13) ^ std::rotr(a, 22)) + ((a & b) ^ (a & c) ^ (b & c));
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + t2;
        }
        h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
        h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
};

inline Digest sha256(const void* data, size_t n) noexcept {
    Sha256 h;
    h.update(data, n);
    return h.finish();
}

inline std::string hex(const uint8_t* p, size_t n) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string s(n * 2, '0');
    for (size_t i = 0; i < n; ++i) {
        s[2 * i] = kHex[p[i] >> 4];
        s[2 * i + 1] = kHex[p[i] & 15u];
    }
    return s;
}

// ---------------------------------------------------------------------------------------------------------------
// Checkpoint ids and entry paths
// ---------------------------------------------------------------------------------------------------------------
// "" when `id` is usable: 1..64 characters from [A-Za-z0-9._-], and not "." or "..".
inline std::string id_error(std::string_view id) {
    if (id.empty() || id.size() > kMaxIdLen) return "id must be 1 to 64 characters";
    if (id == "." || id == "..") return "id must not be '.' or '..'";
    for (const char c : id) {
        const bool ok = (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '.' ||
                        c == '_' || c == '-';
        if (!ok) return "id may only contain A-Z, a-z, 0-9, '.', '_' and '-'";
    }
    return {};
}

inline std::string entry_file_name(std::string_view id) {
    const Digest d = sha256(id.data(), id.size());
    return std::string(kEntryPrefix) + hex(d.data(), d.size()) + std::string(kEntryExt);
}

inline fs::path entry_path(const fs::path& dir, std::string_view id) { return dir / entry_file_name(id); }

inline bool is_entry_file_name(std::string_view name) {
    if (name.size() != kEntryPrefix.size() + 64 + kEntryExt.size()) return false;
    if (name.substr(0, kEntryPrefix.size()) != kEntryPrefix || name.substr(name.size() - kEntryExt.size()) != kEntryExt)
        return false;
    for (const char c : name.substr(kEntryPrefix.size(), 64))
        if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'))) return false;
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Identity: weights, tokenizer and the runtime contract a checkpoint was written under
// ---------------------------------------------------------------------------------------------------------------
struct WeightsIdentity {
    uint64_t total_bytes = 0;     // bytes of every loaded GGUF file (primary, split shards, --ple sidecar)
    uint32_t shard_count = 1;     // loaded GGUF files
    Digest full_digest{};         // gguf_loaded_weights_digest: all of their bytes plus the loaded tensor table
    std::string arch;
    // n_layers, n_embd, n_ff, n_heads, n_kv_heads, head_dim, rope_dim, vocab_size, max_ctx_train, orig_ctx_len,
    // rope_neox
    std::array<uint32_t, 11> dims{};
    std::array<uint32_t, 3> float_bits{};   // rms_eps, rope_theta, rope_freq_scale
    bool operator==(const WeightsIdentity&) const = default;

    uint32_t n_layers() const noexcept { return dims[0]; }
    uint32_t n_kv_heads() const noexcept { return dims[4]; }
    uint32_t head_dim() const noexcept { return dims[5]; }
};

struct TokenizerIdentity {
    uint8_t has_tokenizer = 0;
    Digest tokenizer{};
    uint8_t has_gguf_meta = 0;
    Digest gguf_meta{};
    bool operator==(const TokenizerIdentity&) const = default;
};

// Prefill flag bits (GraphOps::prefill_flags): every lever that can change the bytes prefill writes into the KV.
inline constexpr uint32_t kFlagEsimdHcUp = 1u << 0;
inline constexpr uint32_t kFlagXebit4Int8 = 1u << 1;
inline constexpr uint32_t kFlagRopeShort = 1u << 2;   // rope_factors_short applied
inline constexpr uint32_t kFlagRopeLong = 1u << 3;    // rope_factors_long applied

struct RuntimeContract {
    uint32_t layout_version = kLayoutVersion;
    uint32_t kv_format = 0;      // 0 = FP16
    uint32_t quality_mode = 0;   // 0 = lossless
    uint32_t tp = 1;
    uint32_t wide_slots = 1;
    uint32_t prefill_flags = 0;
    std::string engine_tag;      // build of the TU that owns the Dense kernels (other_models_tu.cpp)
    bool operator==(const RuntimeContract&) const = default;
};

struct Identity {
    WeightsIdentity weights;
    TokenizerIdentity tokenizer;
    RuntimeContract contract;
};


inline uint32_t float_bits(float f) noexcept { return std::bit_cast<uint32_t>(f); }

// Architecture and hyperparameters from a ModelConfig (gguf.hpp); a template so this header needs no loader include.
template <class Cfg>
void set_model_fields(WeightsIdentity& w, const Cfg& cfg) {
    auto u = [](int v) { return static_cast<uint32_t>(v); };
    w.arch = cfg.arch;
    w.dims = {u(cfg.n_layers), u(cfg.n_embd), u(cfg.n_ff), u(cfg.n_heads), u(cfg.n_kv_heads), u(cfg.head_dim),
              u(cfg.rope_dim), u(cfg.vocab_size), u(cfg.max_ctx_train), u(cfg.orig_ctx_len), cfg.rope_neox ? 1u : 0u};
    w.float_bits = {float_bits(cfg.rms_eps), float_bits(cfg.rope_theta), float_bits(cfg.rope_freq_scale)};
}

// Format-1 weights fingerprint (Wave-18N): file size plus SHA-256 over [u64 size (little endian) | first 256 KiB |
// middle 64 KiB | last 64 KiB] (the whole file when it is at most 256 KiB). Reads at most 384 KiB. Two revisions that
// differ only outside those windows share it, which is why format 2 binds every byte (Issue #418). Kept for tests and
// diagnostics; the identity no longer uses it.
inline bool sample_file_digest(const fs::path& path, uint64_t& size, Digest& out, std::string& err) {
    constexpr uint64_t kHead = 256u * 1024u, kWindow = 64u * 1024u;
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) {
        err = "not a regular file";
        return false;
    }
    size = fs::file_size(path, ec);
    if (ec) {
        err = ec.message();
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open the file";
        return false;
    }
    Sha256 h;
    uint8_t le[8];
    for (int i = 0; i < 8; ++i) le[i] = static_cast<uint8_t>(size >> (8 * i));
    h.update(le, sizeof(le));
    std::vector<char> buf(static_cast<size_t>(kHead));
    auto region = [&](uint64_t off, uint64_t len) {
        f.clear();
        f.seekg(static_cast<std::streamoff>(off));
        if (!f.read(buf.data(), static_cast<std::streamsize>(len))) return false;
        h.update(buf.data(), static_cast<size_t>(len));
        return true;
    };
    bool ok = region(0, std::min(size, kHead));
    if (ok && size > kHead) ok = region(size / 2 - kWindow / 2, kWindow) && region(size - kWindow, kWindow);
    if (!ok) {
        err = "short read";
        return false;
    }
    out = h.finish();
    return true;
}

inline void hash_u32(Sha256& h, uint32_t v) noexcept {
    uint8_t b[4];
    for (int i = 0; i < 4; ++i) b[i] = static_cast<uint8_t>(v >> (8 * i));
    h.update(b, sizeof(b));
}

inline void hash_u64(Sha256& h, uint64_t v) noexcept {
    uint8_t b[8];
    for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>(v >> (8 * i));
    h.update(b, sizeof(b));
}

inline constexpr size_t kHashChunk = size_t{1} << 20;    // pread chunk / streaming buffer
inline constexpr size_t kHashWindow = size_t{64} << 20;  // mmap window hashed, then its pages released

// Adds [u64 mf.size (little endian) | every byte of the file] to `h`. A mapped file is hashed straight from its
// mapping (no copy) one 64 MiB window at a time: the next window is advised WILLNEED and each hashed window's pages
// are released again, so a multi-GiB GGUF never stays resident in host memory because of this pass. An unmapped
// file goes through MappedFile::read_at in 1 MiB chunks.
inline bool hash_mapped_file(Sha256& h, const MappedFile& mf, std::string& err) {
    if (mf.size == 0) {
        err = "empty weights file " + mf.path;
        return false;
    }
    hash_u64(h, static_cast<uint64_t>(mf.size));
    if (mf.data) {
        for (size_t off = 0; off < mf.size;) {
            const size_t n = std::min(kHashWindow, mf.size - off);
            if (off + n < mf.size) mf.advise_willneed(mf.data + off + n, std::min(kHashWindow, mf.size - off - n));
            h.update(mf.data + off, n);
            mf.release_pages(mf.data + off, n);
            off += n;
        }
        return true;
    }
    try {
        std::vector<uint8_t> buf(std::min(kHashChunk, mf.size));
        for (size_t off = 0; off < mf.size;) {
            const size_t n = std::min(buf.size(), mf.size - off);
            mf.read_at(buf.data(), n, static_cast<uint64_t>(off));
            h.update(buf.data(), n);
            off += n;
        }
    } catch (const std::exception& e) {
        err = std::string(e.what()) + ": " + mf.path;
        return false;
    }
    return true;
}

// shard_count = 1 + extra_files.size(), total_bytes = the sum of their sizes; fails on a missing shard or overflow.
template <class GGUF>
bool weights_shard_totals(const GGUF& gguf, uint64_t& total_bytes, uint32_t& shard_count, std::string& err) {
    if (gguf.extra_files.size() >= std::numeric_limits<uint32_t>::max()) {
        err = "too many weights shards";
        return false;
    }
    shard_count = static_cast<uint32_t>(1 + gguf.extra_files.size());
    total_bytes = static_cast<uint64_t>(gguf.file.size);
    for (const auto& ef : gguf.extra_files) {
        if (!ef) {
            err = "missing weights shard";
            return false;
        }
        const uint64_t sz = static_cast<uint64_t>(ef->size);
        if (sz > std::numeric_limits<uint64_t>::max() - total_bytes) {
            err = "weights size overflow";
            return false;
        }
        total_bytes += sz;
    }
    return true;
}

// The loaded tensor table part of the weights digest (see gguf_loaded_weights_digest): u64 tensor count, then per
// tensor sorted by name its name, type, shape, offset, size, owning shard and absolute byte offset in that shard.
// Shared by gguf_loaded_weights_digest and StreamedWeightsDigest::finish so both produce the same bytes.
template <class GGUF>
void hash_tensor_directory(Sha256& h, const GGUF& gguf) {
    struct Row {
        const std::string* name;
        uint32_t type, n_dims, shard;
        uint64_t ne[4], offset, nbytes, abs;
    };
    std::vector<Row> rows;
    rows.reserve(gguf.tensors.size());
    for (const auto& kv : gguf.tensors) {
        const auto& t = kv.second;
        Row r{&kv.first, static_cast<uint32_t>(t.type), static_cast<uint32_t>(t.n_dims), UINT32_MAX,
              {static_cast<uint64_t>(t.ne[0]), static_cast<uint64_t>(t.ne[1]), static_cast<uint64_t>(t.ne[2]),
               static_cast<uint64_t>(t.ne[3])},
              static_cast<uint64_t>(t.offset), static_cast<uint64_t>(t.nbytes), UINT64_MAX};
        const MappedFile* owner = nullptr;
        if (t.file_ptr == nullptr || t.file_ptr == &gguf.file) {
            r.shard = 0;
            owner = &gguf.file;
        } else {
            for (size_t i = 0; i < gguf.extra_files.size(); ++i)
                if (t.file_ptr == gguf.extra_files[i].get()) {
                    r.shard = static_cast<uint32_t>(1 + i);
                    owner = t.file_ptr;
                    break;
                }
        }
        if (owner && owner->data && t.host_ptr && t.host_ptr >= owner->data && t.host_ptr <= owner->data + owner->size)
            r.abs = static_cast<uint64_t>(t.host_ptr - owner->data);
        rows.push_back(r);
    }
    std::sort(rows.begin(), rows.end(), [](const Row& a, const Row& b) { return *a.name < *b.name; });
    hash_u64(h, static_cast<uint64_t>(rows.size()));
    for (const Row& r : rows) {
        hash_u64(h, static_cast<uint64_t>(r.name->size()));
        h.update(r.name->data(), r.name->size());
        hash_u32(h, r.type);
        hash_u32(h, r.n_dims);
        for (const uint64_t v : r.ne) hash_u64(h, v);
        hash_u64(h, r.offset);
        hash_u64(h, r.nbytes);
        hash_u32(h, r.shard);
        hash_u64(h, r.abs);
    }
}

// The weight revision a loaded GGUFFile (gguf.hpp; a template so this header needs no loader include) runs:
//   SHA-256 of ["ARCPCKP2/weights" | u32 shard_count | hash_mapped_file(file) | hash_mapped_file(each extra file) |
//               u64 tensor count | per tensor, sorted by name: u64 name length, name, u32 type, u32 n_dims, u64 ne[4],
//               u64 offset, u64 nbytes, u32 shard (0 primary, 1 + i extra_files[i], UINT32_MAX unknown),
//               u64 absolute byte offset in that shard (UINT64_MAX unknown)]
// The tensor table binds which file serves which tensor (split shards, a --ple override of the PLE table).
// shard_count = 1 + extra_files.size(); total_bytes = the sum of their sizes. Reads every weight byte once.
template <class GGUF>
bool gguf_loaded_weights_digest(const GGUF& gguf, uint64_t& total_bytes, uint32_t& shard_count, Digest& out,
                                std::string& err) {
    if (!weights_shard_totals(gguf, total_bytes, shard_count, err)) return false;
    Sha256 h;
    h.update("ARCPCKP2/weights", 16);
    hash_u32(h, shard_count);
    if (!hash_mapped_file(h, gguf.file, err)) return false;
    for (const auto& ef : gguf.extra_files)
        if (!hash_mapped_file(h, *ef, err)) return false;
    hash_tensor_directory(h, gguf);
    out = h.finish();
    return true;
}

// ---------------------------------------------------------------------------------------------------------------
// Issue #422: the same weights digest, computed while the Dense graph uploads the weights.
// ---------------------------------------------------------------------------------------------------------------
// gguf_loaded_weights_digest runs after the graph is built. The upload has already released each tensor's pages by
// then, so every weight byte is read from disk twice and the hash adds its whole duration to the cold start.
// StreamedWeightsDigest hashes the mapped shards on one worker thread in file order, in 16 MiB windows, while the
// uploader reads the same pages, and a window's pages are released only once it is both hashed and uploaded:
//   - hashing ahead of the upload holds at most kMaxAheadWindows hashed windows that still wait for their upload;
//     the worker then waits (backpressure), so a multi-GiB GGUF is never pinned by the hash side;
//   - uploading ahead of the hash holds at most kMaxBehindWindows uploaded windows that still wait for the hash;
//     past that a finished window is released at once and the worker reads it again (counted, never wrong).
// The bytes fed to SHA-256 are exactly gguf_loaded_weights_digest's, so the digest, total_bytes and shard_count are
// bit-identical (tests/test_dense_prefix_ckpt.py). Protocol: init_from_gguf, expect_tensor for every tensor the
// uploader reads, start, on_tensor_uploaded once per expected tensor (any thread), finish. A mismatch between
// expected and uploaded tensors costs page residency or a re-read, never a different digest; finish lifts the
// backpressure first, so it cannot wait on an upload that never comes. The destructor aborts and joins the worker,
// so an exception that unwinds the graph constructor never leaves it reading an unmapped file.
inline constexpr size_t kStreamWindow = size_t{16} << 20;   // 16 MiB (a multiple of 4 KiB and 2 MiB pages)
inline constexpr size_t kMaxAheadWindows = 4;              // 64 MiB hashed, waiting for the upload
inline constexpr size_t kMaxBehindWindows = 64;            // 1 GiB uploaded, waiting for the hash

namespace detail {
inline bool env_flag(const char* key, bool dflt) noexcept {
    const char* v = std::getenv(key);
    if (!v || !*v) return dflt;
    std::string s(v);
    for (char& c : s) c = static_cast<char>((c >= 'A' && c <= 'Z') ? c - 'A' + 'a' : c);
    if (s == "0" || s == "false" || s == "off" || s == "no") return false;
    if (s == "1" || s == "true" || s == "on" || s == "yes") return true;
    return dflt;
}

// One "<key> <integer>" field of a /proc/self file; -1 when it is missing or unreadable.
inline long long proc_self_field(const char* file, const char* key) noexcept {
#if defined(__linux__)
    std::FILE* f = std::fopen(file, "r");
    if (!f) return -1;
    char line[256];
    long long v = -1;
    const size_t klen = std::strlen(key);
    while (std::fgets(line, sizeof(line), f)) {
        if (std::strncmp(line, key, klen) != 0) continue;
        long long x = 0;
        if (std::sscanf(line + klen, " %lld", &x) == 1) v = x;
        break;
    }
    std::fclose(f);
    return v;
#else
    (void)file;
    (void)key;
    return -1;
#endif
}
}  // namespace detail

// B70_PCKPT_OVERLAP_DIGEST: 0 / false / off hashes after the load instead (gguf_loaded_weights_digest). Default on.
inline bool overlap_digest_enabled() noexcept { return detail::env_flag("B70_PCKPT_OVERLAP_DIGEST", true); }
// B70_PCKPT_PROFILE=1: one "[b70_engine] prefix checkpoints profile:" line per weights digest. Default off.
inline bool profile_digest_enabled() noexcept { return detail::env_flag("B70_PCKPT_PROFILE", false); }
// Bytes this process caused to be fetched from storage (/proc/self/io read_bytes); -1 off Linux or when unreadable.
inline long long io_read_bytes() noexcept { return detail::proc_self_field("/proc/self/io", "read_bytes:"); }
// Peak resident set size in KiB (/proc/self/status VmHWM); -1 off Linux or when unreadable.
inline long long vm_hwm_kib() noexcept { return detail::proc_self_field("/proc/self/status", "VmHWM:"); }

class StreamedWeightsDigest {
public:
    // force_scalar: hash with the portable SHA-256 rounds (the differential tests compare both paths).
    explicit StreamedWeightsDigest(bool force_scalar = false) noexcept : h_(force_scalar) {}
    StreamedWeightsDigest(const StreamedWeightsDigest&) = delete;
    StreamedWeightsDigest& operator=(const StreamedWeightsDigest&) = delete;

    ~StreamedWeightsDigest() {
        {
            std::lock_guard<std::mutex> lk(mu_);
            abort_ = true;
        }
        cv_.notify_all();
        try {
            if (worker_.joinable()) worker_.join();
        } catch (...) {
        }
    }

    template <class GGUF>
    bool init_from_gguf(const GGUF& gguf, std::string& err) {
        if (initialized_ || started_) {
            err = "streamed weights digest already initialized";
            return false;
        }
        if (!weights_shard_totals(gguf, total_bytes_, shard_count_, err)) return false;
        shards_.clear();
        shards_.push_back(&gguf.file);
        for (const auto& ef : gguf.extra_files) shards_.push_back(ef.get());
        win_.assign(shards_.size(), {});
        for (size_t s = 0; s < shards_.size(); ++s) {
            const MappedFile* mf = shards_[s];
            if (mf->size == 0) {
                err = "empty weights file " + mf->path;
                return false;
            }
            if (mf->data) win_[s].assign((mf->size + kStreamWindow - 1) / kStreamWindow, Window{});
        }
        initialized_ = true;
        return true;
    }

    // Registers one upload of `ti` (before start()). Tensors outside every mapped shard are ignored.
    template <class Tensor>
    void expect_tensor(const Tensor& ti) {
        if (!initialized_ || started_) return;
        size_t s = 0, w0 = 0, w1 = 0;
        if (!locate(ti, s, w0, w1)) return;
        std::lock_guard<std::mutex> lk(mu_);
        for (size_t w = w0; w <= w1; ++w) ++win_[s][w].uploads;
        ++expected_;
    }

    bool start() {
        if (!initialized_ || started_) return false;
        h_.update("ARCPCKP2/weights", 16);
        hash_u32(h_, shard_count_);
        t_start_ = std::chrono::steady_clock::now();
        started_ = true;
        try {
            worker_ = std::thread([this] { run(); });
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(mu_);
            worker_err_ = std::string("cannot start the weights digest thread: ") + e.what();
            has_error_ = true;
            return false;
        }
        return true;
    }

    // `ti` is on the device; no later upload reads its bytes again. One call per expect_tensor.
    template <class Tensor>
    void on_tensor_uploaded(const Tensor& ti) {
        size_t s = 0, w0 = 0, w1 = 0;
        if (!locate(ti, s, w0, w1)) return;
        const MappedFile* mf = shards_[s];
        struct Span {
            size_t off, len;
        };
        Span spans[8];
        size_t n_spans = 0;
        bool wake = false;
        auto flush = [&] {
            for (size_t i = 0; i < n_spans; ++i) mf->release_pages(mf->data + spans[i].off, spans[i].len);
            n_spans = 0;
        };
        std::unique_lock<std::mutex> lk(mu_);
        ++uploaded_;
        for (size_t w = w0; w <= w1; ++w) {
            Window& win = win_[s][w];
            if (win.uploads == 0) continue;   // more notifications than expect_tensor calls: ignore the extra one
            if (--win.uploads != 0) continue;
            const size_t off = w * kStreamWindow, len = std::min(kStreamWindow, mf->size - off);
            if (win.hashed) {
                if (win.released) continue;
                win.released = true;
                --unreleased_hashed_;
                wake = true;
            } else if (uploaded_unhashed_ < kMaxBehindWindows) {
                win.behind = true;   // keep it for the worker
                ++uploaded_unhashed_;
                continue;
            } else {
                ++early_released_;   // the worker reads this window again
            }
            spans[n_spans++] = {off, len};
            if (n_spans == sizeof(spans) / sizeof(spans[0])) {
                lk.unlock();
                flush();
                lk.lock();
            }
        }
        lk.unlock();
        if (wake) cv_.notify_one();
        flush();
    }

    template <class GGUF>
    bool finish(const GGUF& gguf, uint64_t& total_bytes, uint32_t& shard_count, Digest& out, std::string& err) {
        if (!started_ || finished_) {
            err = finished_ ? "streamed weights digest already finished" : "streamed weights digest was not started";
            return false;
        }
        finished_ = true;
        const auto t_join = std::chrono::steady_clock::now();
        {
            std::lock_guard<std::mutex> lk(mu_);
            draining_ = true;   // never wait for an upload that will not come
        }
        cv_.notify_all();
        if (worker_.joinable()) worker_.join();
        join_wait_ms_ = ms_since(t_join);
        // worker_ is joined: release any leftover mapped pages lock-free.
        for (size_t s = 0; s < shards_.size(); ++s) {
            const MappedFile* mf = shards_[s];
            for (size_t w = 0; w < win_[s].size(); ++w) {
                Window& win = win_[s][w];
                if (win.released) continue;
                win.released = true;
                const size_t off = w * kStreamWindow;
                mf->release_pages(mf->data + off, std::min(kStreamWindow, mf->size - off));
            }
        }
        if (has_error_ || aborted_) {
            err = has_error_ ? worker_err_ : "streamed weights digest aborted";
            return false;
        }
        hash_tensor_directory(h_, gguf);
        out = h_.finish();
        total_bytes = total_bytes_;
        shard_count = shard_count_;
        finish_ms_ = ms_since(t_start_);
        return true;
    }

    // Telemetry. The times are final after finish(); the counters may be read at any time.
    bool started() const noexcept { return started_; }
    bool uses_sha_ni() const noexcept { return h_.uses_sha_ni(); }
    double hash_ms() const noexcept { return hash_ms_; }              // worker: start() to the last shard byte
    double join_wait_ms() const noexcept { return join_wait_ms_; }    // finish(): waiting for the worker
    double finish_ms() const noexcept { return finish_ms_; }          // start() to the digest
    double hash_wait_ms() const { return locked(hash_wait_ms_); }     // worker: backpressure waits
    uint64_t backpressure_waits() const { return locked(backpressure_waits_); }
    size_t peak_unreleased_hashed() const { return locked(peak_unreleased_hashed_); }
    uint64_t early_released_windows() const { return locked(early_released_); }
    uint64_t expected_tensors() const { return locked(expected_); }
    uint64_t uploaded_tensors() const { return locked(uploaded_); }
    size_t unreleased_windows() const {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = 0;
        for (const auto& v : win_)
            for (const Window& w : v) n += w.released ? 0u : 1u;
        return n;
    }

private:
    struct Window {
        uint32_t uploads = 0;   // expected uploads not yet notified
        bool hashed = false;
        bool released = false;  // final release done (hashed, and every upload notified or finish() swept it)
        bool behind = false;    // counted in uploaded_unhashed_
    };

    Sha256 h_;
    std::vector<const MappedFile*> shards_;
    std::vector<std::vector<Window>> win_;   // [shard][window]; empty for an unmapped shard
    uint64_t total_bytes_ = 0;
    uint32_t shard_count_ = 0;
    bool initialized_ = false;
    bool started_ = false;
    bool finished_ = false;

    mutable std::mutex mu_;
    std::condition_variable cv_;
    std::thread worker_;
    bool abort_ = false;
    bool aborted_ = false;
    bool draining_ = false;
    bool has_error_ = false;
    std::string worker_err_;
    size_t unreleased_hashed_ = 0;
    size_t uploaded_unhashed_ = 0;
    size_t peak_unreleased_hashed_ = 0;
    uint64_t backpressure_waits_ = 0;
    uint64_t early_released_ = 0;
    uint64_t expected_ = 0;
    uint64_t uploaded_ = 0;

    std::chrono::steady_clock::time_point t_start_{};
    double hash_ms_ = 0.0, hash_wait_ms_ = 0.0, join_wait_ms_ = 0.0, finish_ms_ = 0.0;

    template <class T>
    T locked(const T& v) const {
        std::lock_guard<std::mutex> lk(mu_);
        return v;
    }

    static double ms_since(std::chrono::steady_clock::time_point t) noexcept {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    }

    // The mapped shard and the windows [w0, w1] holding `ti`'s bytes (clipped to the shard).
    template <class Tensor>
    bool locate(const Tensor& ti, size_t& s, size_t& w0, size_t& w1) const noexcept {
        if (shards_.empty() || !ti.host_ptr || ti.nbytes == 0) return false;
        if (ti.file_ptr == nullptr || ti.file_ptr == shards_[0]) {
            s = 0;
        } else {
            s = shards_.size();
            for (size_t i = 1; i < shards_.size(); ++i)
                if (ti.file_ptr == shards_[i]) {
                    s = i;
                    break;
                }
            if (s == shards_.size()) return false;
        }
        const MappedFile* mf = shards_[s];
        if (!mf->data) return false;
        const auto base = reinterpret_cast<std::uintptr_t>(mf->data);
        const auto p = reinterpret_cast<std::uintptr_t>(ti.host_ptr);
        if (p < base || p - base >= mf->size) return false;
        const size_t b = static_cast<size_t>(p - base);
        const size_t e = b + std::min(static_cast<size_t>(ti.nbytes), mf->size - b);
        w0 = b / kStreamWindow;
        w1 = (e - 1) / kStreamWindow;
        return true;
    }

    void run() noexcept {
        try {
            for (size_t s = 0; s < shards_.size(); ++s) {
                const MappedFile* mf = shards_[s];
                hash_u64(h_, static_cast<uint64_t>(mf->size));
                if (mf->data) {
                    if (!hash_mapped_shard(s)) return;
                } else {
                    std::vector<uint8_t> buf(std::min(kHashChunk, mf->size));
                    for (size_t off = 0; off < mf->size;) {
                        {
                            std::lock_guard<std::mutex> lk(mu_);
                            if (abort_) {
                                aborted_ = true;
                                return;
                            }
                        }
                        const size_t n = std::min(buf.size(), mf->size - off);
                        try {
                            mf->read_at(buf.data(), n, static_cast<uint64_t>(off));
                        } catch (const std::exception& e) {
                            throw std::runtime_error(std::string(e.what()) + ": " + mf->path);
                        }
                        h_.update(buf.data(), n);
                        off += n;
                    }
                }
            }
            hash_ms_ = ms_since(t_start_);
        } catch (const std::exception& e) {
            std::lock_guard<std::mutex> lk(mu_);
            worker_err_ = e.what();
            has_error_ = true;
        } catch (...) {
            std::lock_guard<std::mutex> lk(mu_);
            worker_err_ = "weights digest worker failed";
            has_error_ = true;
        }
    }

    bool hash_mapped_shard(size_t s) {
        const MappedFile* mf = shards_[s];
        std::vector<Window>& wins = win_[s];
        for (size_t w = 0; w < wins.size(); ++w) {
            const size_t off = w * kStreamWindow, len = std::min(kStreamWindow, mf->size - off);
            {
                std::unique_lock<std::mutex> lk(mu_);
                if (unreleased_hashed_ >= kMaxAheadWindows && !abort_ && !draining_) {
                    ++backpressure_waits_;
                    const auto tw = std::chrono::steady_clock::now();
                    cv_.wait(lk, [&] { return unreleased_hashed_ < kMaxAheadWindows || abort_ || draining_; });
                    hash_wait_ms_ += ms_since(tw);
                }
                if (abort_) {
                    aborted_ = true;
                    return false;
                }
            }
            if (off + len < mf->size) {
                const size_t next = std::min(kStreamWindow, mf->size - off - len);
#ifndef _WIN32
                mf->advise_fd_willneed(static_cast<uint64_t>(off + len), next);
#else
                mf->advise_willneed(mf->data + off + len, next);
#endif
            }
            h_.update(mf->data + off, len);
            bool release_now = false;
            {
                std::lock_guard<std::mutex> lk(mu_);
                Window& win = wins[w];
                win.hashed = true;
                if (win.behind) {
                    win.behind = false;
                    --uploaded_unhashed_;
                }
                if (win.uploads == 0) {
                    win.released = true;
                    release_now = true;
                } else {
                    ++unreleased_hashed_;
                    peak_unreleased_hashed_ = std::max(peak_unreleased_hashed_, unreleased_hashed_);
                }
            }
            if (release_now) mf->release_pages(mf->data + off, len);
        }
        return true;
    }
};

// Standalone counterpart of hash_mapped_file for one file on disk (host tests and fixtures): SHA-256 of
// [u64 size (little endian) | every byte], streamed in 1 MiB chunks. total_bytes = the file size.
inline bool full_file_digest(const fs::path& path, uint64_t& total_bytes, Digest& out, std::string& err) {
    std::error_code ec;
    if (!fs::is_regular_file(path, ec) || ec) {
        err = "not a regular file";
        return false;
    }
    total_bytes = fs::file_size(path, ec);
    if (ec) {
        err = ec.message();
        return false;
    }
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        err = "cannot open the file";
        return false;
    }
    Sha256 h;
    hash_u64(h, total_bytes);
    std::vector<char> buf(kHashChunk);
    for (uint64_t left = total_bytes; left > 0;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(left, buf.size()));
        if (!f.read(buf.data(), static_cast<std::streamsize>(n))) {
            err = "short read";
            return false;
        }
        h.update(buf.data(), n);
        left -= n;
    }
    if (f.peek() != std::char_traits<char>::eof()) {
        err = "the file grew while it was hashed";
        return false;
    }
    out = h.finish();
    return true;
}

// SHA-256 of a GGUF file's bytes [0, end of the tensor-info table): magic, version, every metadata key/value
// (tokenizer.ggml.tokens, .merges, .scores, chat template, ...) and the tensor table. False for a non-GGUF file,
// an unsupported layout or a header above 1 GiB; callers then record has_gguf_meta = 0.
inline bool gguf_metadata_digest(const fs::path& path, Digest& out) {
    constexpr uint64_t kMaxHeader = 1ull << 30;
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    auto rd = [&](void* p, size_t n) { return static_cast<bool>(f.read(static_cast<char*>(p), static_cast<std::streamsize>(n))); };
    auto u32 = [&](uint32_t& v) {
        uint8_t b[4];
        if (!rd(b, 4)) return false;
        v = uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
        return true;
    };
    auto u64 = [&](uint64_t& v) {
        uint8_t b[8];
        if (!rd(b, 8)) return false;
        v = 0;
        for (int i = 7; i >= 0; --i) v = (v << 8) | b[i];
        return true;
    };
    auto skip = [&](uint64_t n) {
        if (n > kMaxHeader) return false;
        f.seekg(static_cast<std::streamoff>(n), std::ios::cur);
        return static_cast<bool>(f);
    };
    auto skip_str = [&] {
        uint64_t n = 0;
        return u64(n) && skip(n);
    };
    auto scalar = [](uint32_t t) -> uint64_t {
        switch (t) {
            case 0: case 1: case 7: return 1;
            case 2: case 3: return 2;
            case 4: case 5: case 6: return 4;
            case 10: case 11: case 12: return 8;
            default: return 0;
        }
    };
    auto skip_value = [&](uint32_t t) {
        if (t == 8) return skip_str();
        if (t == 9) {
            uint32_t at = 0;
            uint64_t count = 0;
            if (!u32(at) || !u64(count) || count > kMaxHeader) return false;
            if (at == 8) {
                for (uint64_t i = 0; i < count; ++i)
                    if (!skip_str()) return false;
                return true;
            }
            const uint64_t sz = scalar(at);
            return sz > 0 && skip(sz * count);
        }
        const uint64_t sz = scalar(t);
        return sz > 0 && skip(sz);
    };
    char magic[4] = {};
    uint32_t version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!rd(magic, 4) || std::memcmp(magic, "GGUF", 4) != 0 || !u32(version) || (version != 2 && version != 3) ||
        !u64(n_tensors) || !u64(n_kv) || n_tensors > (1u << 24) || n_kv > (1u << 20))
        return false;
    for (uint64_t i = 0; i < n_kv; ++i) {
        uint32_t type = 0;
        if (!skip_str() || !u32(type) || !skip_value(type)) return false;
    }
    for (uint64_t i = 0; i < n_tensors; ++i) {
        uint32_t n_dims = 0, type = 0;
        uint64_t offset = 0;
        if (!skip_str() || !u32(n_dims) || n_dims > 8 || !skip(8ull * n_dims) || !u32(type) || !u64(offset)) return false;
    }
    const std::streamoff end = f.tellg();
    if (end <= 0 || static_cast<uint64_t>(end) > kMaxHeader) return false;
    f.clear();
    f.seekg(0);
    Sha256 h;
    std::vector<char> buf(1u << 20);
    for (uint64_t left = static_cast<uint64_t>(end); left > 0;) {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(left, buf.size()));
        if (!rd(buf.data(), n)) return false;
        h.update(buf.data(), n);
        left -= n;
    }
    out = h.finish();
    return true;
}

// SHA-256 of the loaded tokenizer (GGUFTokenizer): ids, flags, pre-tokenizer, chat template and every token's text,
// score and type. Merges are covered by gguf_metadata_digest.
template <class Tok>
Digest tokenizer_digest(const Tok& t) {
    Sha256 h;
    auto i64 = [&](int64_t v) {
        uint8_t b[8];
        for (int i = 0; i < 8; ++i) b[i] = static_cast<uint8_t>(static_cast<uint64_t>(v) >> (8 * i));
        h.update(b, sizeof(b));
    };
    auto str = [&](const std::string& s) {
        i64(static_cast<int64_t>(s.size()));
        h.update(s.data(), s.size());
    };
    h.update("ARCPCKP1/tokenizer", 18);
    i64(static_cast<int64_t>(t.tokens.size()));
    for (const int64_t v : {int64_t(t.bos_id), int64_t(t.eos_id), int64_t(t.eot_id), int64_t(t.pad_id), int64_t(t.unk_id),
                            int64_t(t.add_bos), int64_t(t.add_eos), int64_t(t.add_space_prefix),
                            int64_t(t.has_add_space_prefix)})
        i64(v);
    str(t.arch);
    str(t.model_type);
    str(t.pre_type);
    str(t.chat_template);
    i64(static_cast<int64_t>(t.scores.size()));
    i64(static_cast<int64_t>(t.token_types.size()));
    for (size_t i = 0; i < t.tokens.size(); ++i) {
        str(t.tokens[i]);
        i64(i < t.scores.size() ? int64_t(float_bits(t.scores[i])) : -1);
        i64(i < t.token_types.size() ? int64_t(t.token_types[i]) : std::numeric_limits<int64_t>::min());
    }
    return h.finish();
}

// ---------------------------------------------------------------------------------------------------------------
// Header encoding (explicit little-endian fields; tokens and payload are raw host order, see the endian tag)
// ---------------------------------------------------------------------------------------------------------------
enum class Miss : uint8_t { None, NotFound, Corrupt, ModelMismatch, TokenizerMismatch, OptionMismatch, CtxTooSmall };

inline const char* miss_name(Miss m) noexcept {
    switch (m) {
        case Miss::None: return "none";
        case Miss::NotFound: return "not_found";
        case Miss::Corrupt: return "corrupt";
        case Miss::ModelMismatch: return "model_mismatch";
        case Miss::TokenizerMismatch: return "tokenizer_mismatch";
        case Miss::OptionMismatch: return "option_mismatch";
        case Miss::CtxTooSmall: return "ctx_too_small";
    }
    return "corrupt";
}

struct EntryHeader {
    Identity identity;
    std::string id;
    uint32_t positions = 0;
    uint64_t tokens_bytes = 0;
    uint64_t payload_bytes = 0;
};

class ByteWriter {
public:
    std::vector<uint8_t> b;
    void raw(const void* p, size_t n) {
        const auto* c = static_cast<const uint8_t*>(p);
        b.insert(b.end(), c, c + n);
    }
    void u8(uint8_t v) { b.push_back(v); }
    void u32(uint32_t v) {
        for (int i = 0; i < 4; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
    void u64(uint64_t v) {
        for (int i = 0; i < 8; ++i) b.push_back(static_cast<uint8_t>(v >> (8 * i)));
    }
    void str(std::string_view s) {
        u32(static_cast<uint32_t>(s.size()));
        raw(s.data(), s.size());
    }
    void digest(const Digest& d) { raw(d.data(), d.size()); }
};

class ByteReader {
public:
    ByteReader(const uint8_t* p, size_t n) noexcept : p_(p), n_(n) {}
    bool ok() const noexcept { return ok_; }
    size_t offset() const noexcept { return off_; }
    void raw(void* dst, size_t n) noexcept {
        if (!ok_ || n > n_ - off_) {
            ok_ = false;
            if (n) std::memset(dst, 0, n);
            return;
        }
        if (n) std::memcpy(dst, p_ + off_, n);
        off_ += n;
    }
    uint8_t u8() noexcept {
        uint8_t v = 0;
        raw(&v, 1);
        return v;
    }
    uint32_t u32() noexcept {
        uint8_t b[4];
        raw(b, 4);
        return uint32_t(b[0]) | (uint32_t(b[1]) << 8) | (uint32_t(b[2]) << 16) | (uint32_t(b[3]) << 24);
    }
    uint64_t u64() noexcept {
        uint8_t b[8];
        raw(b, 8);
        uint64_t v = 0;
        for (int i = 7; i >= 0; --i) v = (v << 8) | b[i];
        return v;
    }
    std::string str(size_t max) {
        const uint32_t n = u32();
        if (!ok_ || n > max || n > n_ - off_) {
            ok_ = false;
            return {};
        }
        std::string s(reinterpret_cast<const char*>(p_ + off_), n);
        off_ += n;
        return s;
    }
    Digest digest() noexcept {
        Digest d{};
        raw(d.data(), d.size());
        return d;
    }

private:
    const uint8_t* p_;
    size_t n_;
    size_t off_ = 0;
    bool ok_ = true;
};

// The header block, its own SHA-256 last. Field 3 (offset 16) is the block's total size.
inline std::vector<uint8_t> encode_header(const EntryHeader& e) {
    ByteWriter w;
    w.raw(kMagic, sizeof(kMagic));
    w.u32(kFormatVersion);
    const uint32_t tag = kEndianTag;
    w.raw(&tag, sizeof(tag));   // host order: tells a reader the byte order of the tokens and the payload
    w.u32(0);                   // header size, patched below
    w.u32(0);                   // reserved
    const WeightsIdentity& wi = e.identity.weights;
    w.u64(wi.total_bytes);
    w.u32(wi.shard_count);
    w.digest(wi.full_digest);
    w.str(wi.arch);
    for (const uint32_t v : wi.dims) w.u32(v);
    for (const uint32_t v : wi.float_bits) w.u32(v);
    const TokenizerIdentity& ti = e.identity.tokenizer;
    w.u8(ti.has_tokenizer);
    w.digest(ti.tokenizer);
    w.u8(ti.has_gguf_meta);
    w.digest(ti.gguf_meta);
    const RuntimeContract& c = e.identity.contract;
    for (const uint32_t v : {c.layout_version, c.kv_format, c.quality_mode, c.tp, c.wide_slots, c.prefill_flags}) w.u32(v);
    w.str(c.engine_tag);
    w.str(e.id);
    w.u32(e.positions);
    w.u64(e.tokens_bytes);
    w.u64(e.payload_bytes);
    const auto total = static_cast<uint32_t>(w.b.size() + 32);
    for (int i = 0; i < 4; ++i) w.b[size_t(16 + i)] = static_cast<uint8_t>(total >> (8 * i));
    w.digest(sha256(w.b.data(), w.b.size()));
    return std::move(w.b);
}

// Parse one complete header block. Integrity first (its SHA-256), then the format, then the fields.
inline Miss decode_header(const uint8_t* p, size_t n, EntryHeader& e, std::string& detail) {
    if (n < kFixedPrefixBytes + 32 || std::memcmp(p, kMagic, sizeof(kMagic)) != 0) {
        detail = "not a prefix checkpoint";
        return Miss::Corrupt;
    }
    Digest stored{};
    std::memcpy(stored.data(), p + n - 32, 32);
    if (sha256(p, n - 32) != stored) {
        detail = "header checksum mismatch";
        return Miss::Corrupt;
    }
    ByteReader r(p, n - 32);
    char magic[8];
    r.raw(magic, sizeof(magic));
    const uint32_t version = r.u32();
    uint32_t tag = 0;
    r.raw(&tag, sizeof(tag));
    const uint32_t size = r.u32();
    (void)r.u32();
    if (version != kFormatVersion) {
        detail = "format version " + std::to_string(version);
        return Miss::OptionMismatch;
    }
    if (tag != kEndianTag) {
        detail = "written on a host with another byte order";
        return Miss::OptionMismatch;
    }
    if (size != n) {
        detail = "header size field";
        return Miss::Corrupt;
    }
    WeightsIdentity& wi = e.identity.weights;
    wi.total_bytes = r.u64();
    wi.shard_count = r.u32();
    wi.full_digest = r.digest();
    wi.arch = r.str(kMaxNameBytes);
    for (uint32_t& v : wi.dims) v = r.u32();
    for (uint32_t& v : wi.float_bits) v = r.u32();
    TokenizerIdentity& ti = e.identity.tokenizer;
    ti.has_tokenizer = r.u8();
    ti.tokenizer = r.digest();
    ti.has_gguf_meta = r.u8();
    ti.gguf_meta = r.digest();
    RuntimeContract& c = e.identity.contract;
    for (uint32_t* v : {&c.layout_version, &c.kv_format, &c.quality_mode, &c.tp, &c.wide_slots, &c.prefill_flags})
        *v = r.u32();
    c.engine_tag = r.str(kMaxNameBytes);
    e.id = r.str(kMaxIdLen);
    e.positions = r.u32();
    e.tokens_bytes = r.u64();
    e.payload_bytes = r.u64();
    if (!r.ok() || r.offset() != n - 32) {
        detail = "header fields";
        return Miss::Corrupt;
    }
    return Miss::None;
}

// ---------------------------------------------------------------------------------------------------------------
// Files
// ---------------------------------------------------------------------------------------------------------------
inline unsigned long process_id() noexcept {
#ifdef _WIN32
    return static_cast<unsigned long>(::_getpid());
#else
    return static_cast<unsigned long>(::getpid());
#endif
}

inline uint64_t next_tmp_counter() noexcept {
    static std::atomic<uint64_t> counter{0};
    return counter.fetch_add(1, std::memory_order_relaxed);
}

// A new file that did not exist before: O_CREAT|O_EXCL with mode 0600 on POSIX (never follows a planted link).
class NewFile {
public:
    NewFile() = default;
    NewFile(const NewFile&) = delete;
    NewFile& operator=(const NewFile&) = delete;
    ~NewFile() { (void)close(); }
    bool open(const fs::path& p) {
#ifdef _WIN32
        out_.open(p, std::ios::binary | std::ios::trunc);
        return out_.is_open();
#else
        fd_ = ::open(p.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, 0600);
        return fd_ >= 0;
#endif
    }
    bool write(const void* data, size_t n) {
#ifdef _WIN32
        out_.write(static_cast<const char*>(data), static_cast<std::streamsize>(n));
        return static_cast<bool>(out_);
#else
        const char* p = static_cast<const char*>(data);
        while (n > 0) {
            const ssize_t w = ::write(fd_, p, std::min<size_t>(n, size_t{1} << 30));
            if (w < 0 && errno == EINTR) continue;
            if (w <= 0) return false;
            p += w;
            n -= static_cast<size_t>(w);
        }
        return true;
#endif
    }
    bool close() {
#ifdef _WIN32
        if (!out_.is_open()) return true;
        out_.close();
        return !out_.fail();
#else
        if (fd_ < 0) return true;
        const int rc = ::close(fd_);
        fd_ = -1;
        return rc == 0;
#endif
    }

private:
#ifdef _WIN32
    std::ofstream out_;
#else
    int fd_ = -1;
#endif
};

// Cooperating writers share a budget on local filesystems with coherent flock or Win32 LockFileEx.
// This cannot synchronize legacy writers that ignore the lock or network filesystems without coherent locks.
// cfg_.max_bytes bounds retained committed entries (ckpt_<64hex>.arcpckp). Concurrent staging files
// (*.tmp.*), hashing and reads stay outside the lock, so peak disk use can exceed the budget.
// Never unlink the lock file on release: waiters may already have its inode open.
class StoreMutationLock {
public:
    explicit StoreMutationLock(const fs::path& dir) {
        const auto path = dir / ".arcane-prefix-cache.lock";
#ifdef _WIN32
        file_ = ::CreateFileW(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                              FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_ALWAYS,
                              FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file_ == INVALID_HANDLE_VALUE) fail(path, ::GetLastError(), std::system_category());
        OVERLAPPED range{};
        if (!::LockFileEx(file_, LOCKFILE_EXCLUSIVE_LOCK, 0, 1, 0, &range)) {
            const auto error = ::GetLastError();
            ::CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
            fail(path, error, std::system_category());
        }
#else
        fd_ = ::open(path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC | O_NOFOLLOW, 0600);
        if (fd_ < 0) fail(path, errno, std::generic_category());
        int rc;
        do { rc = ::flock(fd_, LOCK_EX); } while (rc < 0 && errno == EINTR);
        if (rc < 0) {
            const int error = errno;
            ::close(fd_);
            fd_ = -1;
            fail(path, error, std::generic_category());
        }
#endif
    }

    StoreMutationLock(const StoreMutationLock&) = delete;
    StoreMutationLock& operator=(const StoreMutationLock&) = delete;

    ~StoreMutationLock() {
#ifdef _WIN32
        if (file_ != INVALID_HANDLE_VALUE) {
            OVERLAPPED range{};
            (void)::UnlockFileEx(file_, 0, 1, 0, &range);
            (void)::CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
        }
#else
        if (fd_ >= 0) {
            (void)::close(fd_);   // releases flock
            fd_ = -1;
        }
#endif
    }

private:
    [[noreturn]] static void fail(const fs::path& path, int error, const std::error_category& category) {
        throw fs::filesystem_error("cannot lock prefix checkpoint directory", path, std::error_code(error, category));
    }

#ifdef _WIN32
    HANDLE file_ = INVALID_HANDLE_VALUE;
#else
    int fd_ = -1;
#endif
};

struct StoreConfig {
    fs::path dir;
    uint64_t max_bytes = kDefaultMaxBytes;
};

struct SaveResult {
    std::string error;   // "" on success, else the @@ERR code (prefix_ckpt_too_large)
    std::string detail;
    uint64_t file_bytes = 0;
    int evicted = 0;
};

struct LoadResult {
    Miss miss = Miss::None;
    std::string detail;
    uint32_t positions = 0;
    std::vector<int32_t> tokens;
    PageAlignedBuffer<uint8_t> payload;
    uint64_t file_bytes = 0;
};

// The cache directory. Missing entries and a missing directory are ordinary misses; I/O failures throw.
class Store {
public:
    explicit Store(StoreConfig cfg) : cfg_(std::move(cfg)) {}
    const StoreConfig& config() const noexcept { return cfg_; }

    static uint64_t entry_bytes(size_t header_bytes, uint32_t positions, uint64_t payload_bytes) noexcept {
        return uint64_t(header_bytes) + uint64_t(positions) * 4u + payload_bytes + 32u;
    }

    // Write header | tokens | payload | SHA-256 to a temporary sibling, evict the oldest other entries until it fits,
    // then rename it over the entry. Nothing on disk changes when the entry alone exceeds max_bytes.
    SaveResult save(const std::vector<uint8_t>& header, std::string_view id, const int32_t* tokens, uint32_t positions,
                    const uint8_t* payload, uint64_t payload_bytes) {
        SaveResult r;
        const uint64_t bytes = entry_bytes(header.size(), positions, payload_bytes);
        if (bytes > cfg_.max_bytes) {
            r.error = "prefix_ckpt_too_large";
            r.detail = "bytes=" + std::to_string(bytes) + " max_bytes=" + std::to_string(cfg_.max_bytes);
            return r;
        }
        ensure_dir();
        const std::string name = entry_file_name(id);
        const fs::path target = cfg_.dir / name;
        const fs::path tmp = cfg_.dir / (name + ".tmp." + std::to_string(process_id()) + "." +
                                         std::to_string(next_tmp_counter()));
        struct RemoveTmp {
            const fs::path* p = nullptr;
            ~RemoveTmp() {
                std::error_code ec;
                if (p) fs::remove(*p, ec);
            }
        } cleanup;
        {
            NewFile f;
            if (!f.open(tmp)) throw std::runtime_error("cannot create " + tmp.string());
            cleanup.p = &tmp;
            Sha256 h;
            auto put = [&](const void* p, size_t n) {
                h.update(p, n);
                if (!f.write(p, n)) throw std::runtime_error("cannot write " + tmp.string());
            };
            put(header.data(), header.size());
            put(tokens, size_t(positions) * sizeof(int32_t));
            put(payload, static_cast<size_t>(payload_bytes));
            const Digest d = h.finish();
            if (!f.write(d.data(), d.size()) || !f.close()) throw std::runtime_error("cannot write " + tmp.string());
        }
        const StoreMutationLock mutation(cfg_.dir);
        auto entries = list_entries();
        uint64_t total = 0;
        for (const auto& e : entries)
            if (e.name != name) total += e.bytes;
        std::sort(entries.begin(), entries.end(), [](const Listed& a, const Listed& b) {
            return a.mtime != b.mtime ? a.mtime < b.mtime : a.name < b.name;
        });
        for (const auto& e : entries) {
            if (total <= cfg_.max_bytes - bytes) break;
            if (e.name == name) continue;
            std::error_code ec;
            const bool removed = fs::remove(e.path, ec);
            if (ec) continue;
            total -= e.bytes;
            if (removed) ++r.evicted;
        }
        if (total > cfg_.max_bytes - bytes) throw std::runtime_error("cannot evict enough older checkpoints");
        fs::rename(tmp, target);
        cleanup.p = nullptr;
        r.file_bytes = bytes;
        return r;
    }

    // Read and check the whole entry for `id` against `expect` before returning a hit; a miss holds no buffers.
    // graph_payload(positions) is the K/V byte count the live graph restores for that many rows.
    LoadResult load(const Identity& expect, std::string_view id, int max_ctx, int vocab,
                    const std::function<uint64_t(uint32_t)>& graph_payload) const {
        LoadResult r;
        auto miss = [&](Miss m, std::string detail) {
            r.miss = m;
            r.detail = std::move(detail);
            r.tokens = {};
            r.payload.reset();
            r.positions = 0;
            return std::move(r);
        };
        const fs::path path = entry_path(cfg_.dir, id);
        std::error_code ec;
        const fs::file_status st = fs::status(path, ec);
        if (ec || !fs::exists(st)) return miss(Miss::NotFound, "no entry");
        if (!fs::is_regular_file(st)) return miss(Miss::Corrupt, "not a regular file");
        const uint64_t size = fs::file_size(path, ec);
        if (ec) return miss(Miss::Corrupt, ec.message());
        r.file_bytes = size;
        if (size < kFixedPrefixBytes + 64) return miss(Miss::Corrupt, "file too small");
        std::ifstream f(path, std::ios::binary);
        if (!f) return miss(Miss::Corrupt, "cannot open the entry");
        auto rd = [&](void* p, uint64_t n) {
            auto* c = static_cast<char*>(p);
            while (n > 0) {
                const auto chunk = static_cast<std::streamsize>(std::min<uint64_t>(n, uint64_t{1} << 30));
                if (!f.read(c, chunk)) return false;
                c += chunk;
                n -= static_cast<uint64_t>(chunk);
            }
            return true;
        };
        uint8_t prefix[kFixedPrefixBytes];
        if (!rd(prefix, sizeof(prefix))) return miss(Miss::Corrupt, "truncated header");
        if (std::memcmp(prefix, kMagic, sizeof(kMagic)) != 0) return miss(Miss::Corrupt, "not a prefix checkpoint");
        const uint32_t header_bytes = uint32_t(prefix[16]) | (uint32_t(prefix[17]) << 8) | (uint32_t(prefix[18]) << 16) |
                                      (uint32_t(prefix[19]) << 24);
        if (header_bytes < kFixedPrefixBytes + 32 || header_bytes > kMaxHeaderBytes || header_bytes > size - 32)
            return miss(Miss::Corrupt, "header size field");
        std::vector<uint8_t> header(header_bytes);
        std::memcpy(header.data(), prefix, sizeof(prefix));
        if (!rd(header.data() + sizeof(prefix), header_bytes - sizeof(prefix))) return miss(Miss::Corrupt, "truncated header");
        EntryHeader e;
        std::string detail;
        if (const Miss m = decode_header(header.data(), header.size(), e, detail); m != Miss::None)
            return miss(m, detail);
        if (e.id != id) return miss(Miss::Corrupt, "stored id differs");
        if (e.positions == 0 || e.tokens_bytes != uint64_t(e.positions) * 4u) return miss(Miss::Corrupt, "positions");
        if (e.payload_bytes > size || uint64_t(header_bytes) + e.tokens_bytes + e.payload_bytes + 32u != size)
            return miss(Miss::Corrupt, "file size does not match the header (truncated?)");
        if (!(e.identity.weights == expect.weights)) return miss(Miss::ModelMismatch, "weights or architecture differ");
        if (!(e.identity.tokenizer == expect.tokenizer)) return miss(Miss::TokenizerMismatch, "tokenizer differs");
        if (!(e.identity.contract == expect.contract)) return miss(Miss::OptionMismatch, "runtime contract differs");
        if (max_ctx <= 0 || e.positions >= static_cast<uint32_t>(max_ctx))
            return miss(Miss::CtxTooSmall, std::to_string(e.positions) + " positions need --ctx > " +
                                               std::to_string(e.positions));
        const WeightsIdentity& w = expect.weights;
        const uint64_t formula = 4ull * e.positions * w.n_layers() * w.n_kv_heads() * w.head_dim();
        if (e.payload_bytes != formula) return miss(Miss::Corrupt, "payload size");
        if (graph_payload(e.positions) != e.payload_bytes) return miss(Miss::OptionMismatch, "KV layout differs");
        Sha256 h;
        h.update(header.data(), header.size());
        header = {};
        r.tokens.resize(e.positions);
        r.payload.resize(static_cast<size_t>(e.payload_bytes));
        if (!rd(r.tokens.data(), e.tokens_bytes)) return miss(Miss::Corrupt, "truncated tokens");
        h.update(r.tokens.data(), static_cast<size_t>(e.tokens_bytes));
        if (!rd(r.payload.data(), e.payload_bytes)) return miss(Miss::Corrupt, "truncated payload");
        h.update(r.payload.data(), static_cast<size_t>(e.payload_bytes));
        Digest stored{};
        if (!rd(stored.data(), stored.size())) return miss(Miss::Corrupt, "truncated trailer");
        if (h.finish() != stored) return miss(Miss::Corrupt, "checksum mismatch");
        for (const int32_t t : r.tokens)
            if (t < 0 || t >= vocab) return miss(Miss::Corrupt, "token id out of range");
        fs::last_write_time(path, fs::file_time_type::clock::now(), ec);   // a hit counts as recent use
        r.positions = e.positions;
        return r;
    }

    // 1 when the entry existed and was removed, 0 when there was none.
    int remove(std::string_view id) {
        const auto mutation = try_lock_existing_dir();
        if (!mutation) return 0;
        std::error_code ec;
        const bool removed = fs::remove(entry_path(cfg_.dir, id), ec);
        if (ec) throw fs::filesystem_error("cannot remove the entry", entry_path(cfg_.dir, id), ec);
        return removed ? 1 : 0;
    }

    // Removes every entry (ckpt_<64 hex>.arcpckp) and nothing else.
    int purge() {
        const auto mutation = try_lock_existing_dir();
        if (!mutation) return 0;
        int n = 0;
        for (const auto& e : list_entries()) {
            std::error_code ec;
            if (fs::remove(e.path, ec) && !ec) ++n;
        }
        return n;
    }

    uint64_t total_bytes() const {
        uint64_t total = 0;
        for (const auto& e : list_entries()) total += e.bytes;
        return total;
    }

private:
    struct Listed {
        fs::path path;
        std::string name;
        uint64_t bytes = 0;
        fs::file_time_type mtime{};
    };
    StoreConfig cfg_;

    std::optional<StoreMutationLock> try_lock_existing_dir() const {
        std::error_code ec;
        if (!fs::is_directory(cfg_.dir, ec) || ec) return std::nullopt;
        try {
            return std::optional<StoreMutationLock>(std::in_place, cfg_.dir);
        } catch (const fs::filesystem_error& e) {
            // The directory may have disappeared between is_directory and opening the lock file.
            if (e.code() == std::errc::no_such_file_or_directory) return std::nullopt;
#ifdef _WIN32
            if (e.code().category() == std::system_category() &&
                (e.code().value() == ERROR_FILE_NOT_FOUND || e.code().value() == ERROR_PATH_NOT_FOUND))
                return std::nullopt;
#endif
            throw;
        }
    }

    void ensure_dir() {
        std::error_code ec;
        if (fs::is_directory(cfg_.dir, ec)) return;
        if (fs::create_directories(cfg_.dir)) {
#ifndef _WIN32
            fs::permissions(cfg_.dir, fs::perms::owner_all, fs::perm_options::replace, ec);
#endif
        }
    }

    std::vector<Listed> list_entries() const {
        std::vector<Listed> out;
        std::error_code ec;
        fs::directory_iterator it(cfg_.dir, ec), end;
        for (; !ec && it != end; it.increment(ec)) {
            std::error_code e2;
            if (!it->is_regular_file(e2) || e2) continue;
            std::string name = it->path().filename().string();
            if (!is_entry_file_name(name)) continue;
            Listed l;
            l.bytes = it->file_size(e2);
            if (e2) continue;
            l.mtime = it->last_write_time(e2);
            if (e2) continue;
            l.path = it->path();
            l.name = std::move(name);
            out.push_back(std::move(l));
        }
        return out;
    }
};

// ---------------------------------------------------------------------------------------------------------------
// The graph side (DenseGraph adapter in other_models_tu.cpp; a CPU double in tests/test_dense_prefix_ckpt.py)
// ---------------------------------------------------------------------------------------------------------------
class GraphOps {
public:
    virtual ~GraphOps() = default;
    virtual std::string runtime_block() const = 0;    // "" while lossless, lookup off and no J constraint
    virtual int current_pos() const = 0;
    virtual int max_ctx() const = 0;
    virtual int vocab_size() const = 0;
    virtual size_t history_size() const = 0;          // tokens recorded behind KV rows [0, current_pos)
    virtual uint32_t prefill_flags() const = 0;       // kFlag* bits in force now
    virtual std::string engine_tag() const = 0;
    virtual uint64_t payload_bytes(uint32_t positions) = 0;
    // Device -> pageable host copy of K/V rows [0, positions) and their tokens, waited before returning.
    virtual void snapshot(uint32_t positions, std::vector<int32_t>& tokens, PageAlignedBuffer<uint8_t>& payload) = 0;
    // Stage a validated checkpoint for the next prefill (which consumes or drops it). The sequence stays empty.
    virtual void arm(uint32_t positions, std::vector<int32_t>&& tokens, PageAlignedBuffer<uint8_t>&& payload,
                     double io_ms) = 0;
    virtual void disarm() noexcept = 0;
    virtual bool armed() const noexcept = 0;
};

// Defined in src/models/other_models_tu.cpp. nullptr (reason in `why`) unless `graph` is a DenseGraph on one card with
// one slot, no experts, no image encoder, FP16 KV, lossless mode and prompt lookup off. While the adapter lives the
// graph records the tokens behind its KV rows; destroying it turns that off again.
std::unique_ptr<GraphOps> make_dense_graph_ops(ModelGraphBase& graph, std::string& why);

// ---------------------------------------------------------------------------------------------------------------
// The PC command family of the --serve worker
// ---------------------------------------------------------------------------------------------------------------
struct ServeState {
    bool needs_reset = false;
    int32_t pending_tok = -1;
    bool json_active = false;
};

struct Reply {
    std::string line;
    bool sequence_failed = false;   // the worker must answer needs_reset until an R succeeds
};

inline std::string flat(std::string s) {
    std::replace(s.begin(), s.end(), '\n', ' ');
    std::replace(s.begin(), s.end(), '\r', ' ');
    return s;
}

inline std::string fmt_ms(double ms) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.2f", ms);
    return buf;
}

//   PC save <id>    -> @@PCOK save <id> positions=<n> bytes=<file bytes> ms=<ms> evicted=<k>
//   PC load <id>    -> @@PCOK load <id> positions=<n> bytes=<file bytes> ms=<disk + checks ms> | @@PCMISS <reason> <ms>
//   PC delete <id>  -> @@PCOK delete <id> removed=<0|1>
//   PC purge        -> @@PCOK purge removed=<count>
class Session {
public:
    Session(StoreConfig cfg, Identity identity, std::unique_ptr<GraphOps> ops)
        : store_(std::move(cfg)), identity_(std::move(identity)), ops_(std::move(ops)) {
        if (!ops_) throw std::invalid_argument("prefix checkpoint session without a graph");
        identity_.contract.engine_tag = ops_->engine_tag();
    }
    const Store& store() const noexcept { return store_; }
    void disarm() noexcept { ops_->disarm(); }
    bool armed() const noexcept { return ops_->armed(); }

    Reply handle(const std::vector<std::string_view>& fields, const ServeState& st) {
        static const std::string usage = "@@ERR bad_request PC: expected PC save|load|delete <id> or PC purge";
        const auto t0 = std::chrono::steady_clock::now();
        auto ms = [&] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); };
        if (fields.size() < 2) return {usage};
        const std::string_view sub = fields[1];
        try {
            if (sub == "purge") {
                if (fields.size() != 2) return {usage};
                return {"@@PCOK purge removed=" + std::to_string(store_.purge())};
            }
            if ((sub != "save" && sub != "load" && sub != "delete") || fields.size() != 3) return {usage};
            const std::string id(fields[2]);
            if (const std::string err = id_error(id); !err.empty()) return {"@@ERR bad_request PC: " + err};
            if (sub == "delete") return {"@@PCOK delete " + id + " removed=" + std::to_string(store_.remove(id))};
            if (st.needs_reset) return {"@@ERR needs_reset"};
            if (st.json_active) return {"@@ERR bad_request PC: prefix checkpoints need unconstrained output (J reset)"};
            if (const std::string why = ops_->runtime_block(); !why.empty()) return {"@@ERR bad_request PC: " + why};
            return sub == "save" ? save(id, ms) : load(id, st, ms);
        } catch (const std::exception& e) {
            return {"@@ERR failed PC: " + flat(e.what())};
        }
    }

private:
    Store store_;
    Identity identity_;
    std::unique_ptr<GraphOps> ops_;

    Identity current_identity() const {
        Identity id = identity_;
        id.contract.prefill_flags = ops_->prefill_flags();
        return id;
    }

    template <class Ms>
    Reply save(const std::string& id, Ms& ms) {
        const int pos = ops_->current_pos();
        if (pos < 2)
            return {"@@ERR bad_request PC: save needs a sequence of at least 2 positions (have " + std::to_string(pos) + ")"};
        if (ops_->history_size() != static_cast<size_t>(pos))
            return {"@@ERR bad_request PC: the token history does not cover this sequence (R, then F the whole prompt)"};
        EntryHeader e;
        e.identity = current_identity();
        e.id = id;
        e.positions = static_cast<uint32_t>(pos - 1);
        e.tokens_bytes = uint64_t(e.positions) * 4u;
        e.payload_bytes = ops_->payload_bytes(e.positions);
        const std::vector<uint8_t> header = encode_header(e);
        const uint64_t bytes = Store::entry_bytes(header.size(), e.positions, e.payload_bytes);
        if (bytes > store_.config().max_bytes)
            return {"@@ERR prefix_ckpt_too_large bytes=" + std::to_string(bytes) +
                    " max_bytes=" + std::to_string(store_.config().max_bytes)};
        std::vector<int32_t> tokens;
        PageAlignedBuffer<uint8_t> payload;
        try {
            ops_->snapshot(e.positions, tokens, payload);
        } catch (const std::exception& ex) {
            return {"@@ERR failed PC: " + flat(ex.what()), true};
        }
        if (tokens.size() != e.positions || payload.count != e.payload_bytes)
            return {"@@ERR failed PC: snapshot size mismatch", true};
        const SaveResult r = store_.save(header, id, tokens.data(), e.positions, payload.data(), e.payload_bytes);
        if (!r.error.empty()) return {"@@ERR " + r.error + " " + r.detail};
        return {"@@PCOK save " + id + " positions=" + std::to_string(e.positions) + " bytes=" +
                std::to_string(r.file_bytes) + " ms=" + fmt_ms(ms()) + " evicted=" + std::to_string(r.evicted)};
    }

    template <class Ms>
    Reply load(const std::string& id, const ServeState& st, Ms& ms) {
        if (ops_->current_pos() != 0 || st.pending_tok >= 0)
            return {"@@ERR bad_request PC: load needs an empty sequence (send R first)"};
        ops_->disarm();   // a newer load replaces a staged one, and a miss leaves none
        LoadResult r = store_.load(current_identity(), id, ops_->max_ctx(), ops_->vocab_size(),
                                   [this](uint32_t positions) { return ops_->payload_bytes(positions); });
        const double io_ms = ms();
        if (r.miss != Miss::None) {
            std::fprintf(stderr, "[b70_engine] PC load %s: %s (%s)\n", id.c_str(), miss_name(r.miss), r.detail.c_str());
            return {std::string("@@PCMISS ") + miss_name(r.miss) + " " + fmt_ms(io_ms)};
        }
        const uint32_t positions = r.positions;
        const uint64_t bytes = r.file_bytes;
        ops_->arm(positions, std::move(r.tokens), std::move(r.payload), io_ms);
        return {"@@PCOK load " + id + " positions=" + std::to_string(positions) + " bytes=" + std::to_string(bytes) +
                " ms=" + fmt_ms(io_ms)};
    }
};

}  // namespace b70::pckpt

namespace b70 {
class GGUFFile;
// Issue #422, defined in src/models/other_models_tu.cpp: make_dense_graph that, with a non-null ckpt_digest set up by
// StreamedWeightsDigest::init_from_gguf, builds the DenseGraph in file order and feeds the digest while it uploads
// (expect_tensor + start before the first upload, on_tensor_uploaded after each). The caller calls finish() after.
// Declared here rather than in models/model_factories.hpp so that header stays free of this one.
std::unique_ptr<ModelGraphBase> make_dense_graph_with_ckpt_digest(const GGUFFile& gguf, const std::vector<int>& cards,
                                                                  int ctx_limit, bool use_q8_kv, int num_slots,
                                                                  pckpt::StreamedWeightsDigest* ckpt_digest);
}  // namespace b70
