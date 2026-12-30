#pragma once
// runtime/vision_shm_ring_consumer.hpp — Wave CO (W75M5I-Host): Cross-platform C++20 consumer for
// arcane/serve/vision_shm_ring.py bounded POSIX/Windows shared-memory raw-RGB24 ring buffers.
//
// Pure host C++20 (zero SYCL, zero std::getenv(), zero third-party deps).
// Binary layout matches arcane/serve/vision_shm_ring.py byte-for-byte (little-endian):
//   Control header (64 bytes):
//     magic[8]             = "ARCNSRM1"
//     version              = uint32(1)
//     slot_count           = uint32 (1..64)
//     slot_payload_bytes   = uint64 (1..64 MiB)
//     write_seq            = uint64 (monotonic)
//     ack_seq              = uint64 (monotonic)
//     flags                = uint32 (bit 0 = ACTIVE, bit 1 = CLOSED)
//     reserved[20]
//   Slot descriptor table (slot_count * 64 bytes):
//     seq                  = uint64
//     owner                = uint32 (0=FREE, 1=WRITING, 2=READY, 3=READING, 4=ACKED)
//     pixel_format         = uint32 (1=RGB24)
//     width                = uint32 (1..16384)
//     height               = uint32 (1..16384)
//     byte_len             = uint64 (== width * height * 3 <= slot_payload_bytes)
//     frame_key            = uint64
//     timestamp_us         = uint64
//     max_slice_nums       = uint32 (1..9)
//     flags                = uint32
//     reserved[8]
//   Slot payload region (slot_count * slot_payload_bytes bytes):
//     Contiguous raw RGB24 frame buffers.

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#undef OUT
#undef small
#undef near
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace b70::vision_shm {

inline constexpr char kMagic[8] = {'A', 'R', 'C', 'N', 'S', 'R', 'M', '1'};
inline constexpr uint32_t kVersion = 1u;
inline constexpr size_t kMaxNameLen = 30u;
inline constexpr size_t kHeaderSize = 64u;
inline constexpr size_t kSlotDescSize = 64u;

inline constexpr uint32_t kMinSlotCount = 1u;
inline constexpr uint32_t kMaxSlotCount = 64u;
inline constexpr uint64_t kMinSlotPayloadBytes = 1ull;
inline constexpr uint64_t kMaxSlotPayloadBytes = 64ull * 1024ull * 1024ull;
inline constexpr uint32_t kMaxFrameDim = 16384u;
inline constexpr uint32_t kRgb24Channels = 3u;
inline constexpr uint32_t kMinMaxSliceNums = 1u;
inline constexpr uint32_t kMaxMaxSliceNums = 9u;

inline constexpr uint32_t kHeaderFlagActive = 1u << 0;
inline constexpr uint32_t kHeaderFlagClosed = 1u << 1;
inline constexpr uint32_t kHeaderKnownFlags = kHeaderFlagActive | kHeaderFlagClosed;

inline constexpr uint32_t kSlotFree = 0u;
inline constexpr uint32_t kSlotWriting = 1u;
inline constexpr uint32_t kSlotReady = 2u;
inline constexpr uint32_t kSlotReading = 3u;
inline constexpr uint32_t kSlotAcked = 4u;
inline constexpr uint32_t kPixelFmtRgb24 = 1u;

struct ControlHeader {
    char magic[8];
    uint32_t version;
    uint32_t slot_count;
    uint64_t slot_payload_bytes;
    uint64_t write_seq;
    uint64_t ack_seq;
    uint32_t flags;
    uint8_t reserved[20];
};
static_assert(sizeof(ControlHeader) == kHeaderSize, "ControlHeader must be exactly 64 bytes");
static_assert(offsetof(ControlHeader, magic) == 0);
static_assert(offsetof(ControlHeader, version) == 8);
static_assert(offsetof(ControlHeader, slot_count) == 12);
static_assert(offsetof(ControlHeader, slot_payload_bytes) == 16);
static_assert(offsetof(ControlHeader, write_seq) == 24);
static_assert(offsetof(ControlHeader, ack_seq) == 32);
static_assert(offsetof(ControlHeader, flags) == 40);

struct SlotDescriptor {
    uint64_t seq;
    uint32_t owner;
    uint32_t pixel_format;
    uint32_t width;
    uint32_t height;
    uint64_t byte_len;
    uint64_t frame_key;
    uint64_t timestamp_us;
    uint32_t max_slice_nums;
    uint32_t flags;
    uint8_t reserved[8];
};
static_assert(sizeof(SlotDescriptor) == kSlotDescSize, "SlotDescriptor must be exactly 64 bytes");
static_assert(offsetof(SlotDescriptor, seq) == 0);
static_assert(offsetof(SlotDescriptor, owner) == 8);
static_assert(offsetof(SlotDescriptor, pixel_format) == 12);
static_assert(offsetof(SlotDescriptor, width) == 16);
static_assert(offsetof(SlotDescriptor, height) == 20);
static_assert(offsetof(SlotDescriptor, byte_len) == 24);
static_assert(offsetof(SlotDescriptor, frame_key) == 32);
static_assert(offsetof(SlotDescriptor, timestamp_us) == 40);
static_assert(offsetof(SlotDescriptor, max_slice_nums) == 48);
static_assert(offsetof(SlotDescriptor, flags) == 52);

struct AcquiredSlot {
    uint32_t slot_index = 0;
    uint64_t seq = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint64_t byte_len = 0;
    uint64_t frame_key = 0;
    uint64_t timestamp_us = 0;
    uint32_t max_slice_nums = kMaxMaxSliceNums;
    uint32_t flags = 0;
    const uint8_t* payload_ptr = nullptr;
};

inline bool validate_shm_name(std::string_view name) noexcept {
    if (name.empty() || name.size() > kMaxNameLen) return false;
    auto is_alnum = [](char c) {
        return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');
    };
    if (!is_alnum(name[0])) return false;
    for (size_t i = 1; i < name.size(); ++i) {
        const char c = name[i];
        if (!is_alnum(c) && c != '.' && c != '_' && c != '-') return false;
    }
    return true;
}

inline bool compute_total_ring_bytes(uint32_t slot_count, uint64_t slot_payload_bytes,
                                     size_t& total_out) noexcept {
    if (slot_count < kMinSlotCount || slot_count > kMaxSlotCount) return false;
    if (slot_payload_bytes < kMinSlotPayloadBytes || slot_payload_bytes > kMaxSlotPayloadBytes) return false;
    const uint64_t desc_bytes = uint64_t(slot_count) * uint64_t(kSlotDescSize);
    const uint64_t meta_bytes = uint64_t(kHeaderSize) + desc_bytes;
    if (slot_payload_bytes > (std::numeric_limits<uint64_t>::max() - meta_bytes) / uint64_t(slot_count)) {
        return false;
    }
    const uint64_t total = meta_bytes + uint64_t(slot_count) * slot_payload_bytes;
    if (total > uint64_t(std::numeric_limits<size_t>::max())) return false;
    total_out = static_cast<size_t>(total);
    return true;
}

namespace detail {

inline uint32_t load_u32_le(const uint8_t* p) noexcept {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t load_u64_le(const uint8_t* p) noexcept {
    uint64_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void store_u32_le(uint8_t* p, uint32_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline void store_u64_le(uint8_t* p, uint64_t v) noexcept {
    std::memcpy(p, &v, sizeof(v));
}

inline ControlHeader read_header(const uint8_t* base) noexcept {
    std::atomic_thread_fence(std::memory_order_acquire);
    ControlHeader h{};
    std::memcpy(h.magic, base, 8);
    h.version = load_u32_le(base + 8);
    h.slot_count = load_u32_le(base + 12);
    h.slot_payload_bytes = load_u64_le(base + 16);
    h.write_seq = load_u64_le(base + 24);
    h.ack_seq = load_u64_le(base + 32);
    h.flags = load_u32_le(base + 40);
    return h;
}

inline SlotDescriptor read_slot_desc(const uint8_t* base, uint32_t slot_index) noexcept {
    std::atomic_thread_fence(std::memory_order_acquire);
    const uint8_t* p = base + kHeaderSize + size_t(slot_index) * kSlotDescSize;
    SlotDescriptor d{};
    d.seq = load_u64_le(p + 0);
    d.owner = load_u32_le(p + 8);
    d.pixel_format = load_u32_le(p + 12);
    d.width = load_u32_le(p + 16);
    d.height = load_u32_le(p + 20);
    d.byte_len = load_u64_le(p + 24);
    d.frame_key = load_u64_le(p + 32);
    d.timestamp_us = load_u64_le(p + 40);
    d.max_slice_nums = load_u32_le(p + 48);
    d.flags = load_u32_le(p + 52);
    return d;
}

inline void write_slot_owner(uint8_t* base, uint32_t slot_index, uint32_t new_owner) noexcept {
    uint8_t* p = base + kHeaderSize + size_t(slot_index) * kSlotDescSize + 8;
    std::atomic_thread_fence(std::memory_order_release);
    store_u32_le(p, new_owner);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

inline void write_header_ack_seq(uint8_t* base, uint64_t new_ack_seq) noexcept {
    std::atomic_thread_fence(std::memory_order_release);
    store_u64_le(base + 32, new_ack_seq);
    std::atomic_thread_fence(std::memory_order_seq_cst);
}

}  // namespace detail

// RAII cross-platform shared-memory raw-RGB24 ring consumer.
// Attaches to an existing producer-owned SHM mapping (never unlinks creator-owned name).
class VisionShmRingConsumer {
public:
    VisionShmRingConsumer() = default;
    VisionShmRingConsumer(const VisionShmRingConsumer&) = delete;
    VisionShmRingConsumer& operator=(const VisionShmRingConsumer&) = delete;

    VisionShmRingConsumer(VisionShmRingConsumer&& o) noexcept { move_from(std::move(o)); }
    VisionShmRingConsumer& operator=(VisionShmRingConsumer&& o) noexcept {
        if (this != &o) {
            close();
            move_from(std::move(o));
        }
        return *this;
    }

    ~VisionShmRingConsumer() noexcept { close(); }

    static VisionShmRingConsumer attach(const std::string& name,
                                        uint32_t expected_slot_count = 0,
                                        uint64_t expected_slot_payload_bytes = 0) {
        if (!validate_shm_name(name)) {
            throw std::invalid_argument("vision shm ring: invalid shared memory name");
        }
        VisionShmRingConsumer ring;
        ring.name_ = name;

#ifdef _WIN32
        HANDLE hmap = ::OpenFileMappingA(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, name.c_str());
        if (!hmap) {
            throw std::invalid_argument("vision shm ring: OpenFileMappingA failed for " + name);
        }
        void* view = ::MapViewOfFile(hmap, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, 0);
        if (!view) {
            ::CloseHandle(hmap);
            throw std::invalid_argument("vision shm ring: MapViewOfFile failed for " + name);
        }
        MEMORY_BASIC_INFORMATION mbi{};
        if (::VirtualQuery(view, &mbi, sizeof(mbi)) == 0 || mbi.RegionSize < kHeaderSize) {
            ::UnmapViewOfFile(view);
            ::CloseHandle(hmap);
            throw std::invalid_argument("vision shm ring: VirtualQuery failed or mapping too small");
        }
        ring.hmap_ = hmap;
        ring.base_ = static_cast<uint8_t*>(view);
        ring.mapped_bytes_ = static_cast<size_t>(mbi.RegionSize);
#else
        const std::string posix_name = "/" + name;
        const int fd = ::shm_open(posix_name.c_str(), O_RDWR, 0);
        if (fd < 0) {
            throw std::invalid_argument("vision shm ring: shm_open failed for " + name + ": " +
                                        std::strerror(errno));
        }
        struct stat st {};
        if (::fstat(fd, &st) != 0 || st.st_size < static_cast<off_t>(kHeaderSize)) {
            ::close(fd);
            throw std::invalid_argument("vision shm ring: fstat failed or mapping smaller than header");
        }
        const size_t map_len = static_cast<size_t>(st.st_size);
        void* view = ::mmap(nullptr, map_len, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (view == MAP_FAILED) {
            throw std::invalid_argument("vision shm ring: mmap failed for " + name + ": " +
                                        std::strerror(errno));
        }
        ring.base_ = static_cast<uint8_t*>(view);
        ring.mapped_bytes_ = map_len;
#endif

        // Fail-closed header validation (closes mapping via RAII on any throw).
        const ControlHeader h = detail::read_header(ring.base_);
        if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0) {
            throw std::invalid_argument("vision shm ring: invalid magic header");
        }
        if (h.version != kVersion) {
            throw std::invalid_argument("vision shm ring: unsupported protocol version");
        }
        if ((h.flags & ~kHeaderKnownFlags) != 0u) {
            throw std::invalid_argument("vision shm ring: unknown header flags");
        }
        if ((h.flags & kHeaderFlagClosed) != 0u) {
            throw std::invalid_argument("vision shm ring: ring is already closed");
        }
        if ((h.flags & kHeaderFlagActive) == 0u) {
            throw std::invalid_argument("vision shm ring: ring is not marked active");
        }

        size_t req_bytes = 0;
        if (!compute_total_ring_bytes(h.slot_count, h.slot_payload_bytes, req_bytes)) {
            throw std::invalid_argument("vision shm ring: invalid or overflowing geometry");
        }
        if (expected_slot_count != 0 && h.slot_count != expected_slot_count) {
            throw std::invalid_argument("vision shm ring: slot_count mismatch on attach");
        }
        if (expected_slot_payload_bytes != 0 && h.slot_payload_bytes != expected_slot_payload_bytes) {
            throw std::invalid_argument("vision shm ring: slot_payload_bytes mismatch on attach");
        }
        if (ring.mapped_bytes_ < req_bytes) {
            throw std::invalid_argument("vision shm ring: shared memory mapping truncated");
        }
        if (h.ack_seq > h.write_seq || (h.write_seq - h.ack_seq) > uint64_t(h.slot_count)) {
            throw std::invalid_argument("vision shm ring: corrupt initial sequence counters");
        }

        ring.slot_count_ = h.slot_count;
        ring.slot_payload_bytes_ = h.slot_payload_bytes;
        ring.payload_base_offset_ = kHeaderSize + size_t(h.slot_count) * kSlotDescSize;
        ring.total_bytes_ = req_bytes;
        return ring;
    }

    bool is_open() const noexcept { return base_ != nullptr; }
    const std::string& name() const noexcept { return name_; }
    uint32_t slot_count() const noexcept { return slot_count_; }
    uint64_t slot_payload_bytes() const noexcept { return slot_payload_bytes_; }
    size_t total_bytes() const noexcept { return total_bytes_; }

    uint64_t write_seq() const {
        require_open();
        return detail::read_header(base_).write_seq;
    }

    uint64_t ack_seq() const {
        require_open();
        return detail::read_header(base_).ack_seq;
    }

    // Acquire the next monotonic READY slot (validating header, sequence, ownership, dimensions & byte bounds).
    // If expected_* arguments are non-zero (or expected_slot_index >= 0), enforces exact wire-vs-SHM parity.
    AcquiredSlot acquire_next(uint64_t expected_seq = 0,
                              int32_t expected_slot_index = -1,
                              uint64_t expected_frame_key = 0,
                              bool check_frame_key = false,
                              uint32_t expected_width = 0,
                              uint32_t expected_height = 0,
                              uint64_t expected_byte_len = 0) {
        require_open();
        const ControlHeader h = validate_open_header();
        const uint64_t next_seq = h.ack_seq + 1ull;
        if (next_seq == 0ull) {
            throw std::invalid_argument("vision shm ring: sequence uint64 overflow");
        }
        if (expected_seq != 0 && expected_seq != next_seq) {
            throw std::invalid_argument("vision shm ring: sequence mismatch (expected next monotonic seq)");
        }
        if (h.write_seq < next_seq) {
            throw std::invalid_argument("vision shm ring: no ready slot available");
        }

        const uint32_t slot_idx = static_cast<uint32_t>((next_seq - 1ull) % uint64_t(slot_count_));
        if (expected_slot_index >= 0 && uint32_t(expected_slot_index) != slot_idx) {
            throw std::invalid_argument("vision shm ring: slot_index mismatch");
        }

        const SlotDescriptor d = detail::read_slot_desc(base_, slot_idx);
        if (d.owner != kSlotReady) {
            throw std::invalid_argument("vision shm ring: slot is not in SLOT_READY state");
        }
        if (d.seq != next_seq) {
            throw std::invalid_argument("vision shm ring: slot descriptor seq mismatch");
        }
        if (d.pixel_format != kPixelFmtRgb24) {
            throw std::invalid_argument("vision shm ring: unsupported pixel_format (expected RGB24)");
        }
        if (d.width < 1u || d.width > kMaxFrameDim || d.height < 1u || d.height > kMaxFrameDim) {
            throw std::invalid_argument("vision shm ring: slot dimensions out of bounds");
        }
        const uint64_t calc_bytes = uint64_t(d.width) * uint64_t(d.height) * uint64_t(kRgb24Channels);
        if (d.byte_len != calc_bytes || d.byte_len > slot_payload_bytes_) {
            throw std::invalid_argument("vision shm ring: slot byte_len mismatch or exceeds slot_payload_bytes");
        }
        if (d.max_slice_nums < kMinMaxSliceNums || d.max_slice_nums > kMaxMaxSliceNums) {
            throw std::invalid_argument("vision shm ring: slot max_slice_nums out of range 1..9");
        }
        if (check_frame_key && d.frame_key != expected_frame_key) {
            throw std::invalid_argument("vision shm ring: slot frame_key mismatch");
        }
        if (expected_width != 0 && d.width != expected_width) {
            throw std::invalid_argument("vision shm ring: slot width mismatch");
        }
        if (expected_height != 0 && d.height != expected_height) {
            throw std::invalid_argument("vision shm ring: slot height mismatch");
        }
        if (expected_byte_len != 0 && d.byte_len != expected_byte_len) {
            throw std::invalid_argument("vision shm ring: slot byte_len mismatch against wire command");
        }

        const size_t payload_off = payload_base_offset_ + size_t(slot_idx) * size_t(slot_payload_bytes_);
        if (payload_off > mapped_bytes_ || d.byte_len > uint64_t(mapped_bytes_ - payload_off)) {
            throw std::invalid_argument("vision shm ring: slot payload out of mapped bounds");
        }

        // Transition SLOT_READY -> SLOT_READING.
        detail::write_slot_owner(base_, slot_idx, kSlotReading);

        AcquiredSlot out{};
        out.slot_index = slot_idx;
        out.seq = d.seq;
        out.width = d.width;
        out.height = d.height;
        out.byte_len = d.byte_len;
        out.frame_key = d.frame_key;
        out.timestamp_us = d.timestamp_us;
        out.max_slice_nums = d.max_slice_nums;
        out.flags = d.flags;
        out.payload_ptr = base_ + payload_off;
        return out;
    }

    // Explicitly acknowledge completion of monotonic `seq == ack_seq + 1` (SLOT_READING -> SLOT_ACKED).
    void ack(uint64_t seq) {
        require_open();
        const ControlHeader h = validate_open_header();
        const uint64_t expected_seq = h.ack_seq + 1ull;
        if (seq == 0ull || seq != expected_seq || seq > h.write_seq) {
            throw std::invalid_argument("vision shm ring: invalid ack seq (must be monotonic ack_seq + 1)");
        }
        const uint32_t slot_idx = static_cast<uint32_t>((seq - 1ull) % uint64_t(slot_count_));
        const SlotDescriptor d = detail::read_slot_desc(base_, slot_idx);
        if (d.seq != seq || (d.owner != kSlotReading && d.owner != kSlotReady)) {
            throw std::invalid_argument("vision shm ring: slot cannot be acked in its current state");
        }
        detail::write_slot_owner(base_, slot_idx, kSlotAcked);
        detail::write_header_ack_seq(base_, seq);
    }

    void close() noexcept {
        if (base_ != nullptr) {
#ifdef _WIN32
            ::UnmapViewOfFile(base_);
            if (hmap_ != nullptr) {
                ::CloseHandle(hmap_);
                hmap_ = nullptr;
            }
#else
            ::munmap(base_, mapped_bytes_);
#endif
            base_ = nullptr;
        }
        mapped_bytes_ = 0;
        slot_count_ = 0;
        slot_payload_bytes_ = 0;
        payload_base_offset_ = 0;
        total_bytes_ = 0;
        name_.clear();
    }

private:
    void require_open() const {
        if (!base_) throw std::invalid_argument("vision shm ring: consumer is closed");
    }

    ControlHeader validate_open_header() const {
        const ControlHeader h = detail::read_header(base_);
        if (std::memcmp(h.magic, kMagic, sizeof(kMagic)) != 0 || h.version != kVersion ||
            h.slot_count != slot_count_ || h.slot_payload_bytes != slot_payload_bytes_) {
            throw std::invalid_argument("vision shm ring: header corrupted or geometry changed");
        }
        if ((h.flags & ~kHeaderKnownFlags) != 0u) {
            throw std::invalid_argument("vision shm ring: unknown header flags");
        }
        if ((h.flags & kHeaderFlagClosed) != 0u || (h.flags & kHeaderFlagActive) == 0u) {
            throw std::invalid_argument("vision shm ring: ring closed by producer");
        }
        if (h.ack_seq > h.write_seq) {
            throw std::invalid_argument("vision shm ring: corrupt sequence counters");
        }
        return h;
    }

    void move_from(VisionShmRingConsumer&& o) noexcept {
        name_ = std::move(o.name_);
        base_ = o.base_;
        mapped_bytes_ = o.mapped_bytes_;
        slot_count_ = o.slot_count_;
        slot_payload_bytes_ = o.slot_payload_bytes_;
        payload_base_offset_ = o.payload_base_offset_;
        total_bytes_ = o.total_bytes_;
#ifdef _WIN32
        hmap_ = o.hmap_;
        o.hmap_ = nullptr;
#endif
        o.base_ = nullptr;
        o.mapped_bytes_ = 0;
        o.slot_count_ = 0;
        o.slot_payload_bytes_ = 0;
        o.payload_base_offset_ = 0;
        o.total_bytes_ = 0;
    }

    std::string name_;
    uint8_t* base_ = nullptr;
    size_t mapped_bytes_ = 0;
    uint32_t slot_count_ = 0;
    uint64_t slot_payload_bytes_ = 0;
    size_t payload_base_offset_ = 0;
    size_t total_bytes_ = 0;
#ifdef _WIN32
    HANDLE hmap_ = nullptr;
#endif
};

// Zero-tempfile thread-local RGB view bridging b70_engine.cpp `IS` directly into q35_vision::read_rgb
// (zero edits to qwen35_graph.hpp, zero getenv(), 100% unchanged legacy `I` filesystem path when inactive).
struct ActiveShmRgbSource {
    const uint8_t* data = nullptr;
    size_t bytes = 0;
    std::string_view token{};
};

namespace detail {
inline ActiveShmRgbSource& active_shm_rgb_tls() noexcept {
    thread_local ActiveShmRgbSource src{};
    return src;
}
}  // namespace detail

inline const ActiveShmRgbSource* active_shm_rgb_source() noexcept {
    const auto& src = detail::active_shm_rgb_tls();
    return (src.data != nullptr && !src.token.empty()) ? &src : nullptr;
}

class ScopedShmRgbSource {
public:
    ScopedShmRgbSource(const uint8_t* data, size_t bytes, std::string_view token) noexcept
        : prev_(detail::active_shm_rgb_tls()) {
        detail::active_shm_rgb_tls() = ActiveShmRgbSource{data, bytes, token};
    }
    ScopedShmRgbSource(const ScopedShmRgbSource&) = delete;
    ScopedShmRgbSource& operator=(const ScopedShmRgbSource&) = delete;
    ~ScopedShmRgbSource() noexcept {
        detail::active_shm_rgb_tls() = prev_;
    }

private:
    ActiveShmRgbSource prev_;
};

}  // namespace b70::vision_shm
