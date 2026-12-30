// Standalone C++20 CPU Lifetime & State-Restore Oracle for Wave 6 (W75M5L):
// Device-Resident picture_slab_ (128 MiB geometry), 4-Slot VRAM Duplex SNAP/REWIND Ring,
// Exception-Safe Queue Drain, Token-0 & TTS Visual D2H Skip, and Multi-Frame+Audio Packing.
//
// Pure standard C++20 only: zero process-environment access, zero SYCL, zero third-party deps.
// Compiles cleanly under:
//   g++     -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//   clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all
//   g++     -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=thread -pthread
//   cl      /nologo /std:c++20 /O2 /W4 /WX /EHsc

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace {

std::atomic<int> g_checks{0};
std::atomic<int> g_failures{0};

void check_impl(bool cond, const char* expr, int line) {
    g_checks.fetch_add(1, std::memory_order_relaxed);
    if (!cond) {
        g_failures.fetch_add(1, std::memory_order_relaxed);
        std::fprintf(stderr, "FAIL [line %d]: %s\n", line, expr);
    }
}

#define CHECK(cond) check_impl((cond), #cond, __LINE__)

// ============================================================================
// 1. MiniCPM-o 5.5 Architecture & Wave 6 VRAM Constants
// ============================================================================

inline constexpr int32_t kPictureId0 = int32_t{1} << 30;
inline constexpr int32_t kTtsTextVocab = 248168;
inline constexpr size_t kHiddenDim = 2048;
inline constexpr size_t kRowBytesFp32 = kHiddenDim * sizeof(float);       // 8,192 B (8 KiB)
inline constexpr size_t kSlabBytes128MiB = size_t{128} << 20;             // 134,217,728 B
inline constexpr size_t kSlabRows128MiB = kSlabBytes128MiB / kRowBytesFp32;  // 16,384 rows

inline constexpr size_t kGdnLayers = 30;
inline constexpr size_t kGdnConvDim = 8192;
inline constexpr size_t kGdnHv = 32;
inline constexpr size_t kGdnStateS = 128;
inline constexpr size_t kGdnConvBytesPerLayer = 3u * kGdnConvDim * sizeof(float);                 // 98,304 B
inline constexpr size_t kGdnSsmBytesPerLayer = kGdnHv * kGdnStateS * kGdnStateS * sizeof(float);  // 2,097,152 B
inline constexpr size_t kGdnSnapBytesPerSlot = kGdnLayers * (kGdnConvBytesPerLayer + kGdnSsmBytesPerLayer);  // 65,863,680 B
inline constexpr size_t kVramSnapSlots = 4;
inline constexpr size_t kVramSnapRingBytes = kVramSnapSlots * kGdnSnapBytesPerSlot;  // 263,454,720 B (251.25 MiB)

static_assert(kSlabRows128MiB == 16384u);
static_assert(kGdnSnapBytesPerSlot == 65863680u);
static_assert(kVramSnapRingBytes == 263454720u);

// Adaptive VRAM budget planner (mirrors qwen35_graph.hpp:3271 free - 512 MiB reserve guard)
struct AdaptiveVramBudget {
    size_t slab_bytes = 0;
    size_t snap_slots = 0;
    size_t snap_bytes = 0;
};

inline AdaptiveVramBudget plan_wave6_vram(size_t free_bytes, size_t limit_bytes, size_t used_bytes,
                                          size_t reserve_bytes = size_t{512} << 20) noexcept {
    const size_t avail_free = (free_bytes > reserve_bytes) ? (free_bytes - reserve_bytes) : 0u;
    const size_t avail_limit = (limit_bytes > used_bytes) ? (limit_bytes - used_bytes) : 0u;
    size_t avail = std::min(avail_free, avail_limit);

    AdaptiveVramBudget out{};
    // Prefer 128 MiB slab, else 64 MiB, else 0 (host fallback)
    if (avail >= (size_t{128} << 20)) {
        out.slab_bytes = size_t{128} << 20;
    } else if (avail >= (size_t{64} << 20)) {
        out.slab_bytes = size_t{64} << 20;
    }
    avail -= out.slab_bytes;
    // Prefer 4 VRAM SNAP slots (251.25 MiB), else 2 slots (125.625 MiB), else 0 (host fallback)
    if (avail >= 4u * kGdnSnapBytesPerSlot) {
        out.snap_slots = 4u;
    } else if (avail >= 2u * kGdnSnapBytesPerSlot) {
        out.snap_slots = 2u;
    } else {
        out.snap_slots = 0u;
    }
    out.snap_bytes = out.snap_slots * kGdnSnapBytesPerSlot;
    return out;
}

// ============================================================================
// 2. DevicePictureSlab Lifetime Model (LRU Eviction, Rebind, Scratch Isolation)
// ============================================================================

struct SlabPic {
    std::vector<float> host_rows;  // empty when resident on device slab (TP=1), populated on eviction/fallback
    float* d_rows = nullptr;       // non-null iff resident in slab
    int32_t first_id = 0;
    int count = 0;
    uint64_t content_hash = 0;
    uint64_t projector_id = 0;
    uint64_t used = 0;
    bool is_audio = false;
};

struct SlabRowRef {
    const float* data = nullptr;
    int32_t end_id = 0;
    uint32_t key = 0;
    bool is_audio = false;
};

class DevicePictureSlab {
public:
    DevicePictureSlab(size_t slab_rows, size_t scratch_rows, size_t row_width, size_t host_cap_rows)
        : row_width_(row_width),
          slab_(slab_rows * row_width, 0.0f),
          encoder_scratch_(scratch_rows * row_width, 0.0f),
          host_cap_elems_(host_cap_rows * row_width) {}

    // Expose scratch range so invariant verifier can prove ZERO picture_rows ever alias encoder_scratch_!
    const float* scratch_begin() const noexcept { return encoder_scratch_.data(); }
    const float* scratch_end() const noexcept { return encoder_scratch_.data() + encoder_scratch_.size(); }
    const float* slab_begin() const noexcept { return slab_.data(); }
    const float* slab_end() const noexcept { return slab_.data() + slab_.size(); }

    size_t slab_evictions() const noexcept { return slab_evictions_; }
    size_t host_evictions() const noexcept { return host_evictions_; }
    size_t cache_hits() const noexcept { return cache_hits_; }
    size_t d2d_copies() const noexcept { return d2d_copies_; }

    bool is_picture(int32_t id) const noexcept { return rows_.count(id) != 0; }
    const SlabRowRef& row_at(int32_t id) const { return rows_.at(id); }

    // Register a picture: encodes into encoder_scratch_ (or host staging when count > scratch),
    // plans LRU slab slice, materializes victims BEFORE overwriting slab, and binds picture_rows.
    int32_t register_picture(uint32_t key, int count, uint64_t content_hash, uint64_t projector_id,
                             const std::vector<float>& encoded_data) {
        const size_t elems = static_cast<size_t>(count) * row_width_;
        if (count <= 0 || encoded_data.size() != elems) {
            throw std::invalid_argument("bad encoded_data size");
        }
        if (elems > host_cap_elems_) {
            throw std::invalid_argument("exceeds host cap");
        }

        // Check existing key: hit, mode-switch refresh, or content collision
        if (auto it = pics_.find(key); it != pics_.end()) {
            SlabPic& existing = it->second;
            if (existing.content_hash != content_hash) {
                throw std::invalid_argument("image-id-collision");
            }
            if (existing.projector_id == projector_id) {
                existing.used = ++clock_;
                ++cache_hits_;
                return existing.first_id;
            }
            if (existing.count != count) {
                throw std::logic_error("row count changed on refresh");
            }
            // Mode-switch refresh: stage in encoder_scratch_ first, then copy to resident d_rows or host_rows
            if (elems <= encoder_scratch_.size()) {
                std::memcpy(encoder_scratch_.data(), encoded_data.data(), elems * sizeof(float));
                if (existing.d_rows) {
                    std::memcpy(existing.d_rows, encoder_scratch_.data(), elems * sizeof(float));
                    ++d2d_copies_;
                } else {
                    std::memcpy(existing.host_rows.data(), encoder_scratch_.data(), elems * sizeof(float));
                }
            } else {
                if (existing.d_rows) {
                    std::memcpy(existing.d_rows, encoded_data.data(), elems * sizeof(float));
                } else {
                    std::memcpy(existing.host_rows.data(), encoded_data.data(), elems * sizeof(float));
                }
            }
            existing.projector_id = projector_id;
            existing.used = ++clock_;
            return existing.first_id;
        }

        // New picture: plan contiguous slab slice + LRU victims
        std::vector<SlabPic*> victims;
        float* dst_slab = plan_slab_slice(elems, victims);

        // Always simulate encoder writing into reusable encoder_scratch_ when it fits
        const bool used_scratch = (elems <= encoder_scratch_.size());
        if (used_scratch) {
            std::memcpy(encoder_scratch_.data(), encoded_data.data(), elems * sizeof(float));
        }

        SlabPic pic;
        pic.first_id = next_id_;
        pic.count = count;
        pic.content_hash = content_hash;
        pic.projector_id = projector_id;
        pic.d_rows = dst_slab;
        if (!dst_slab) {
            pic.host_rows = encoded_data;
        }

        const auto [entry, inserted] = pics_.emplace(key, std::move(pic));
        CHECK(inserted);
        SlabPic& held = entry->second;
        const int32_t end_id = held.first_id + held.count;
        const float* base = held.d_rows ? held.d_rows : held.host_rows.data();

        // Bind row table
        for (int32_t id = held.first_id; id < end_id; ++id) {
            const size_t off = static_cast<size_t>(id - held.first_id) * row_width_;
            rows_.emplace(id, SlabRowRef{base + off, end_id, key, false});
        }

        // Materialize & rebind ALL LRU victims BEFORE overwriting their slab bytes!
        if (!victims.empty()) {
            for (SlabPic* old : victims) {
                materialize_victim(*old);
            }
            for (SlabPic* old : victims) {
                for (int i = 0; i < old->count; ++i) {
                    rows_.at(old->first_id + i).data = old->host_rows.data() + static_cast<size_t>(i) * row_width_;
                }
                old->d_rows = nullptr;
                host_used_elems_ += old->host_rows.size();
                ++slab_evictions_;
            }
        }

        // Copy encoded payload into owned slab slice (NEVER leave rows_ pointing into encoder_scratch_!)
        if (held.d_rows) {
            const float* src = used_scratch ? encoder_scratch_.data() : encoded_data.data();
            std::memcpy(held.d_rows, src, elems * sizeof(float));
            if (used_scratch) ++d2d_copies_;
        } else {
            host_used_elems_ += elems;
        }

        // Poison reusable encoder_scratch_ to catch any accidental aliasing immediately!
        if (used_scratch) {
            std::fill(encoder_scratch_.begin(), encoder_scratch_.begin() + static_cast<std::ptrdiff_t>(elems), -9999.0f);
        }

        held.used = ++clock_;
        next_id_ = end_id;
        trim_host_cache();
        verify_all_invariants();
        return held.first_id;
    }

    // Strict lifetime & pointer-ownership audit
    void verify_all_invariants() const {
        struct Interval {
            const float* lo;
            const float* hi;
        };
        std::vector<Interval> live_slab_intervals;
        size_t accounted_host = 0;
        size_t accounted_rows = 0;

        for (const auto& [key, pic] : pics_) {
            const size_t elems = static_cast<size_t>(pic.count) * row_width_;
            accounted_rows += static_cast<size_t>(pic.count);
            if (pic.d_rows) {
                CHECK(pic.d_rows >= slab_begin() && pic.d_rows + elems <= slab_end());
                CHECK(pic.host_rows.empty());
                live_slab_intervals.push_back({pic.d_rows, pic.d_rows + elems});
            } else {
                CHECK(pic.host_rows.size() == elems);
                accounted_host += elems;
            }
            const float* expected_base = pic.d_rows ? pic.d_rows : pic.host_rows.data();
            for (int i = 0; i < pic.count; ++i) {
                const auto& r = rows_.at(pic.first_id + i);
                CHECK(r.key == key);
                CHECK(r.end_id == pic.first_id + pic.count);
                CHECK(r.data == expected_base + static_cast<size_t>(i) * row_width_);
                // CRITICAL: NEVER alias reusable encoder_scratch_!
                const bool in_scratch = (r.data >= scratch_begin() && r.data < scratch_end());
                CHECK(!in_scratch);
            }
        }
        CHECK(accounted_rows == rows_.size());
        CHECK(accounted_host == host_used_elems_);
        CHECK(host_used_elems_ <= host_cap_elems_);

        // Pairwise disjointness of all live slab intervals
        std::sort(live_slab_intervals.begin(), live_slab_intervals.end(),
                  [](const Interval& a, const Interval& b) { return a.lo < b.lo; });
        for (size_t i = 1; i < live_slab_intervals.size(); ++i) {
            CHECK(live_slab_intervals[i - 1].hi <= live_slab_intervals[i].lo);
        }
    }

private:
    float* plan_slab_slice(size_t elems, std::vector<SlabPic*>& victims) {
        if (elems > slab_.size()) return nullptr;
        std::vector<SlabPic*> residents;
        for (auto& [k, p] : pics_) {
            if (p.d_rows) residents.push_back(&p);
        }
        std::sort(residents.begin(), residents.end(),
                  [](const SlabPic* a, const SlabPic* b) { return a->d_rows < b->d_rows; });
        for (;;) {
            size_t off = 0;
            for (const SlabPic* p : residents) {
                const size_t start = static_cast<size_t>(p->d_rows - slab_.data());
                if (start - off >= elems) return slab_.data() + off;
                off = start + static_cast<size_t>(p->count) * row_width_;
            }
            if (slab_.size() - off >= elems) return slab_.data() + off;
            const auto oldest = std::min_element(residents.begin(), residents.end(),
                                                 [](const SlabPic* a, const SlabPic* b) { return a->used < b->used; });
            victims.push_back(*oldest);
            residents.erase(oldest);
        }
    }

    void materialize_victim(SlabPic& pic) {
        if (!pic.host_rows.empty()) return;
        const size_t elems = static_cast<size_t>(pic.count) * row_width_;
        pic.host_rows.resize(elems);
        std::memcpy(pic.host_rows.data(), pic.d_rows, elems * sizeof(float));
    }

    void trim_host_cache() {
        while (host_used_elems_ > host_cap_elems_) {
            auto oldest = pics_.end();
            for (auto it = pics_.begin(); it != pics_.end(); ++it) {
                if (it->second.d_rows) continue;
                if (oldest == pics_.end() || it->second.used < oldest->second.used) oldest = it;
            }
            if (oldest == pics_.end()) break;
            const auto& old = oldest->second;
            for (int i = 0; i < old.count; ++i) rows_.erase(old.first_id + i);
            host_used_elems_ -= old.host_rows.size();
            pics_.erase(oldest);
            ++host_evictions_;
        }
    }

    size_t row_width_ = 0;
    std::vector<float> slab_;
    std::vector<float> encoder_scratch_;
    size_t host_cap_elems_ = 0;
    size_t host_used_elems_ = 0;
    uint64_t clock_ = 0;
    int32_t next_id_ = kPictureId0;
    size_t slab_evictions_ = 0;
    size_t host_evictions_ = 0;
    size_t cache_hits_ = 0;
    size_t d2d_copies_ = 0;
    std::unordered_map<uint32_t, SlabPic> pics_;
    std::unordered_map<int32_t, SlabRowRef> rows_;
};

// ============================================================================
// 3. 4-Slot VRAM Duplex SNAP/REWIND Ring (with Generation Tags & Thread Safety)
// ============================================================================

struct SnapHandle {
    int slot = -1;
    uint64_t generation = 0;
};

enum class RewindStatus : uint8_t {
    OK = 0,
    INVALID_SLOT = 1,
    EMPTY_SLOT = 2,
    STALE_GENERATION = 3
};

class VramDuplexSnapRing {
public:
    explicit VramDuplexSnapRing(size_t conv_floats, size_t ssm_floats)
        : conv_floats_(conv_floats),
          ssm_floats_(ssm_floats),
          live_conv_(conv_floats, 0.0f),
          live_ssm_(ssm_floats, 0.0f) {
        for (auto& s : slots_) {
            s.vram_conv.assign(conv_floats, 0.0f);
            s.vram_ssm.assign(ssm_floats, 0.0f);
        }
    }

    void mutate_live(int new_pos, float seed) {
        std::lock_guard<std::mutex> lk(mu_);
        cur_pos_ = new_pos;
        for (size_t i = 0; i < conv_floats_; ++i) {
            live_conv_[i] = seed + static_cast<float>(i) * 0.01f;
        }
        for (size_t i = 0; i < ssm_floats_; ++i) {
            live_ssm_[i] = seed * 1.5f - static_cast<float>(i) * 0.0025f;
        }
    }

    std::pair<std::vector<float>, std::vector<float>> copy_live_state_for_check() const {
        std::lock_guard<std::mutex> lk(mu_);
        return {live_conv_, live_ssm_};
    }

    int current_pos() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cur_pos_;
    }

    // Explicit slot snapshot (matches `SNAP <slot 0..3>` wire command)
    SnapHandle snap_slot(int slot) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot < 0 || slot >= static_cast<int>(kVramSnapSlots)) {
            throw std::invalid_argument("invalid snap slot");
        }
        Slot& s = slots_[static_cast<size_t>(slot)];
        // D2D device-resident copy (zero pageable PCIe D2H!)
        std::memcpy(s.vram_conv.data(), live_conv_.data(), conv_floats_ * sizeof(float));
        std::memcpy(s.vram_ssm.data(), live_ssm_.data(), ssm_floats_ * sizeof(float));
        s.pos = cur_pos_;
        s.generation = ++next_gen_;
        s.valid = true;
        return {slot, s.generation};
    }

    // Ring-append snapshot (rotates 0 -> 1 -> 2 -> 3 -> 0)
    SnapHandle snap_ring_next() {
        int slot = 0;
        {
            std::lock_guard<std::mutex> lk(mu_);
            slot = ring_cursor_;
            ring_cursor_ = (ring_cursor_ + 1) % static_cast<int>(kVramSnapSlots);
        }
        return snap_slot(slot);
    }

    // Fail-closed generation-checked REWIND (invalidates snapshots with pos > restored_pos)
    RewindStatus rewind(SnapHandle h, int* out_pos = nullptr) {
        std::lock_guard<std::mutex> lk(mu_);
        if (h.slot < 0 || h.slot >= static_cast<int>(kVramSnapSlots)) {
            return RewindStatus::INVALID_SLOT;
        }
        const Slot& s = slots_[static_cast<size_t>(h.slot)];
        if (!s.valid) return RewindStatus::EMPTY_SLOT;
        if (s.generation != h.generation) return RewindStatus::STALE_GENERATION;

        // D2D restore into live device state
        std::memcpy(live_conv_.data(), s.vram_conv.data(), conv_floats_ * sizeof(float));
        std::memcpy(live_ssm_.data(), s.vram_ssm.data(), ssm_floats_ * sizeof(float));
        cur_pos_ = s.pos;
        if (out_pos) *out_pos = cur_pos_;

        // Invalidate snapshots of later positions (matches qwen35_graph.hpp:3671)
        for (auto& other : slots_) {
            if (other.valid && other.pos > cur_pos_) {
                other.valid = false;
                other.pos = 0;
            }
        }
        return RewindStatus::OK;
    }

    // Thread-safe metadata read (for concurrent TSan readers)
    int live_valid_slot_count() const {
        std::lock_guard<std::mutex> lk(mu_);
        int cnt = 0;
        for (const auto& s : slots_) {
            if (s.valid) ++cnt;
        }
        return cnt;
    }

private:
    struct Slot {
        bool valid = false;
        int pos = 0;
        uint64_t generation = 0;
        std::vector<float> vram_conv;
        std::vector<float> vram_ssm;
    };

    mutable std::mutex mu_;
    size_t conv_floats_ = 0;
    size_t ssm_floats_ = 0;
    int cur_pos_ = 0;
    int ring_cursor_ = 0;
    uint64_t next_gen_ = 0;
    std::vector<float> live_conv_;
    std::vector<float> live_ssm_;
    std::array<Slot, kVramSnapSlots> slots_{};
};

// ============================================================================
// 4. Test Suites
// ============================================================================

void test_vram_budget_and_slab_lifetime() {
    std::printf("=== [1] VRAM Headroom Budget, DevicePictureSlab Lifetime, Drain & Skip Proofs ===\n");

    // 1a. Exact 128 MiB slab & 4-slot VRAM SNAP ring math
    CHECK(kSlabRows128MiB == 16384u);
    CHECK(kSlabRows128MiB / 578u == 28u);   // 28 full 9-chunk 1080p frames (578 rows/frame)
    CHECK(kSlabRows128MiB / 64u == 256u);   // 256 full 448x448 overview frames (64 rows/frame)
    const size_t wave6_total = kSlabBytes128MiB + kVramSnapRingBytes;
    CHECK(wave6_total == 397672448u);       // 379.25 MiB << 700 MiB Vision Sprint ceiling
    CHECK(wave6_total < (size_t{700} << 20));

    // Adaptive sizing checks (full-omni 8K, full-omni 131K, tight 250 MiB, ultra-tight 32 MiB)
    {
        const size_t b70_total = size_t{32656} << 20;
        const size_t limit_131k = size_t{27500} << 20;
        const size_t omni_8k = size_t{24433} << 20;    // ~23.86 GiB
        const size_t omni_131k = size_t{26829} << 20;  // ~26.20 GiB

        const auto b8k = plan_wave6_vram(b70_total - omni_8k, b70_total, omni_8k);
        CHECK(b8k.slab_bytes == kSlabBytes128MiB && b8k.snap_slots == 4u);

        const auto b131k = plan_wave6_vram(b70_total - omni_131k, limit_131k, omni_131k);
        CHECK(b131k.slab_bytes == kSlabBytes128MiB && b131k.snap_slots == 4u);  // fits inside 27.5 GiB cap!

        const auto btight = plan_wave6_vram(size_t{760} << 20, b70_total, 0u);  // 248 MiB above 512 MiB reserve
        CHECK(btight.slab_bytes == kSlabBytes128MiB && btight.snap_slots == 0u);  // 120 MiB left < 125.6 MiB -> 0 slots

        const auto b2slot = plan_wave6_vram(size_t{770} << 20, b70_total, 0u);  // 258 MiB above reserve
        CHECK(b2slot.slab_bytes == kSlabBytes128MiB && b2slot.snap_slots == 2u);  // adapts cleanly to 2 slots!
    }

    // 1b. Stress DevicePictureSlab with mixed 1080p (576), 448p (64), 320, 578 frames, LRU wraparound & rebind
    constexpr size_t kRowW = 16;
    DevicePictureSlab slab(/*slab_rows=*/1536, /*scratch_rows=*/640, kRowW, /*host_cap_rows=*/4096);

    auto make_payload = [](uint32_t key, int rows, uint64_t mode_tag) {
        std::vector<float> v(static_cast<size_t>(rows) * kRowW);
        for (size_t i = 0; i < v.size(); ++i) {
            v[i] = static_cast<float>(key * 1000u + mode_tag * 100u) + static_cast<float>(i) * 0.01f;
        }
        return v;
    };

    struct Registered {
        uint32_t key;
        int32_t first_id;
        int rows;
        std::vector<float> expected;
    };
    std::vector<Registered> history;
    const std::array<int, 8> sizes = {576, 64, 578, 320, 64, 576, 128, 578};
    for (uint32_t i = 0; i < sizes.size(); ++i) {
        const uint32_t key = 100u + i;
        auto data = make_payload(key, sizes[i], 1u);
        const int32_t fid = slab.register_picture(key, sizes[i], key * 99991ULL, 1u, data);
        history.push_back({key, fid, sizes[i], std::move(data)});
    }
    CHECK(slab.slab_evictions() >= 2u);  // 2,884 total rows > 1,536 slab -> forced LRU evictions + host rebinds!
    CHECK(slab.d2d_copies() == sizes.size());

    // Verify EVERY picture (both slab-resident AND evicted-to-host) still reads bit-exact!
    for (const auto& h : history) {
        for (int r = 0; r < h.rows; ++r) {
            const auto& ref = slab.row_at(h.first_id + r);
            CHECK(std::memcmp(ref.data, h.expected.data() + static_cast<size_t>(r) * kRowW,
                              kRowW * sizeof(float)) == 0);
        }
    }

    // Repeat-key cache hit bumps clock, mode-switch refresh updates bits in-place keeping IDs, collision throws
    const int32_t hit_id = slab.register_picture(100u, 576, 100ULL * 99991ULL, 1u, history[0].expected);
    CHECK(hit_id == history[0].first_id);
    CHECK(slab.cache_hits() == 1u);

    auto refreshed_data = make_payload(100u, 576, 2u);
    const int32_t ref_id = slab.register_picture(100u, 576, 100ULL * 99991ULL, 2u, refreshed_data);
    CHECK(ref_id == history[0].first_id);
    CHECK(std::memcmp(slab.row_at(ref_id).data, refreshed_data.data(), kRowW * sizeof(float)) == 0);

    bool collision_threw = false;
    try {
        (void)slab.register_picture(100u, 576, 0xDEADBEEFULL, 2u, refreshed_data);
    } catch (const std::invalid_argument&) {
        collision_threw = true;
    }
    CHECK(collision_threw);

    // Oversized frame (> 1,536 slab_rows, <= 4,096 host_cap) cleanly falls back to host without evicting slab
    const size_t ev_before = slab.slab_evictions();
    auto huge_data = make_payload(999u, 1800, 1u);
    const int32_t huge_id = slab.register_picture(999u, 1800, 999ULL * 99991ULL, 1u, huge_data);
    CHECK(slab.slab_evictions() == ev_before);
    CHECK(std::memcmp(slab.row_at(huge_id + 1799).data, huge_data.data() + 1799u * kRowW, kRowW * sizeof(float)) == 0);

    // 1c. Exception-safe queue drain proof (DrainOnThrow MUST drain BEFORE host staging vector destructor!)
    {
        std::vector<std::string> trace;
        struct HostStage {
            std::vector<std::string>& log;
            std::vector<float> buf;
            HostStage(std::vector<std::string>& l, size_t n) : log(l), buf(n, 1.0f) {}
            ~HostStage() { log.push_back("host_stage_dtor"); }
        };
        struct DrainOnThrow {
            std::vector<std::string>& log;
            int pending = std::uncaught_exceptions();
            explicit DrainOnThrow(std::vector<std::string>& l) : log(l) {}
            ~DrainOnThrow() {
                if (std::uncaught_exceptions() > pending) {
                    log.push_back("queue_wait_drain");
                }
            }
        };
        bool caught = false;
        try {
            // HostStage declared BEFORE DrainOnThrow -> C++ reverse-destruction drains queue FIRST!
            HostStage stage(trace, 1024);
            DrainOnThrow drain(trace);
            trace.push_back("copy_queued");
            (void)stage.buf[0];
            trace.push_back("throw_injected");
            throw std::runtime_error("simulated mid-transfer failure");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        CHECK(caught);
        CHECK(trace.size() == 4u);
        CHECK(trace[0] == "copy_queued");
        CHECK(trace[1] == "throw_injected");
        CHECK(trace[2] == "queue_wait_drain");
        CHECK(trace[3] == "host_stage_dtor");
    }

    // 1d. Token-0 visual-span skip & TTS visual hidden-state D2H skip proof (597-token 1080p prompt + 32 decode)
    {
        constexpr int kPromptM = 597;
        constexpr int kVisRows = 578;
        constexpr int kTextRows = kPromptM - kVisRows;  // 19
        constexpr int kDecodeRows = 32;
        constexpr size_t kW = 16;

        std::vector<int32_t> prompt_ids(kPromptM);
        for (int i = 0; i < 10; ++i) prompt_ids[static_cast<size_t>(i)] = 100 + i;
        for (int i = 0; i < kVisRows; ++i) prompt_ids[static_cast<size_t>(10 + i)] = kPictureId0 + i;
        for (int i = 0; i < 9; ++i) prompt_ids[static_cast<size_t>(10 + kVisRows + i)] = 200 + i;

        std::vector<float> vis_rows(static_cast<size_t>(kVisRows) * kW);
        for (size_t i = 0; i < vis_rows.size(); ++i) vis_rows[i] = 3.0f + static_cast<float>(i) * 0.001f;

        auto embed_tok = [](int32_t tok, size_t c) noexcept -> float {
            return static_cast<float>(tok) * 0.1f + static_cast<float>(c) * 0.01f;
        };

        // Naive path: lookup token-0 on visual rows, then overwrite
        std::vector<float> dx_naive(static_cast<size_t>(kPromptM) * kW, 0.0f);
        int naive_lookups = 0;
        for (int m = 0; m < kPromptM; ++m) {
            const int32_t lut_id = (prompt_ids[static_cast<size_t>(m)] >= kPictureId0) ? 0 : prompt_ids[static_cast<size_t>(m)];
            ++naive_lookups;
            for (size_t c = 0; c < kW; ++c) dx_naive[static_cast<size_t>(m) * kW + c] = embed_tok(lut_id, c);
        }
        std::memcpy(dx_naive.data() + 10u * kW, vis_rows.data(), vis_rows.size() * sizeof(float));

        // Optimized path: skip embed lookup on visual rows completely
        std::vector<float> dx_opt(static_cast<size_t>(kPromptM) * kW, -777.0f);
        int opt_lookups = 0;
        for (int m = 0; m < kPromptM; ++m) {
            const int32_t tid = prompt_ids[static_cast<size_t>(m)];
            if (tid >= kPictureId0) continue;
            ++opt_lookups;
            for (size_t c = 0; c < kW; ++c) dx_opt[static_cast<size_t>(m) * kW + c] = embed_tok(tid, c);
        }
        std::memcpy(dx_opt.data() + 10u * kW, vis_rows.data(), vis_rows.size() * sizeof(float));

        CHECK(naive_lookups == kPromptM);
        CHECK(opt_lookups == kTextRows);  // 0 visual lookups!
        CHECK(std::memcmp(dx_naive.data(), dx_opt.data(), dx_naive.size() * sizeof(float)) == 0);

        // TTS hidden-state D2H skip proof: prefill 597 (578 vis + 19 text) + 32 text decode
        std::vector<int32_t> full_seq = prompt_ids;
        for (int i = 0; i < kDecodeRows; ++i) full_seq.push_back(500 + i);
        std::vector<float> dev_hidden(full_seq.size() * kW);
        for (size_t i = 0; i < dev_hidden.size(); ++i) dev_hidden[i] = static_cast<float>(i) * 0.005f;

        // Baseline b70_engine.cpp: copies ALL rows D2H, then discards >= kTtsTextVocab on host
        std::vector<float> tts_ref_host;
        size_t baseline_d2h_rows = 0;
        for (size_t i = 0; i < full_seq.size(); ++i) {
            ++baseline_d2h_rows;
            if (full_seq[i] >= 0 && full_seq[i] < kTtsTextVocab) {
                tts_ref_host.insert(tts_ref_host.end(),
                                    dev_hidden.begin() + static_cast<std::ptrdiff_t>(i * kW),
                                    dev_hidden.begin() + static_cast<std::ptrdiff_t>((i + 1u) * kW));
            }
        }

        // Optimized Wave 6: skip D2H completely for visual/audio rows >= kTtsTextVocab
        std::vector<float> tts_opt_host;
        size_t opt_d2h_rows = 0;
        for (size_t i = 0; i < full_seq.size(); ++i) {
            if (full_seq[i] < 0 || full_seq[i] >= kTtsTextVocab) continue;
            ++opt_d2h_rows;
            tts_opt_host.insert(tts_opt_host.end(),
                                dev_hidden.begin() + static_cast<std::ptrdiff_t>(i * kW),
                                dev_hidden.begin() + static_cast<std::ptrdiff_t>((i + 1u) * kW));
        }

        CHECK(baseline_d2h_rows == static_cast<size_t>(kPromptM + kDecodeRows));
        CHECK(opt_d2h_rows == static_cast<size_t>(kTextRows + kDecodeRows));  // 51 rows, 0 visual rows copied!
        CHECK(tts_ref_host.size() == tts_opt_host.size());
        CHECK(std::memcmp(tts_ref_host.data(), tts_opt_host.data(), tts_ref_host.size() * sizeof(float)) == 0);
    }

    std::printf("  -> 128 MiB slab = %zu rows (28x 1080p or 256x 448p), 4-slot SNAP = %.2f MiB, total = %.2f MiB\n",
                kSlabRows128MiB, static_cast<double>(kVramSnapRingBytes) / (1024.0 * 1024.0),
                static_cast<double>(wave6_total) / (1024.0 * 1024.0));
    std::printf("  -> Slab LRU evictions=%zu, cache_hits=%zu, d2d_copies=%zu, scratch_alias=0, drain_order=OK, skip_parity=0-diff\n\n",
                slab.slab_evictions(), slab.cache_hits(), slab.d2d_copies());
}

void test_vram_duplex_snap_ring_and_tsan() {
    std::printf("=== [2] 4-Slot VRAM Duplex SNAP/REWIND Ring & Concurrent TSan Stress ===\n");

    constexpr size_t kConvN = 128;
    constexpr size_t kSsmN = 512;
    VramDuplexSnapRing ring(kConvN, kSsmN);

    // 2a. Push 16 snapshots across the 4-slot ring; verify stale evicted handles fail closed & live 4 restore 0-diff
    struct Saved {
        SnapHandle h;
        int pos;
        std::vector<float> conv;
        std::vector<float> ssm;
    };
    std::vector<Saved> saved;
    for (int step = 0; step < 16; ++step) {
        const int pos = 50 + step * 10;
        ring.mutate_live(pos, static_cast<float>(step + 1) * 0.75f);
        const SnapHandle h = ring.snap_ring_next();
        auto [c, s] = ring.copy_live_state_for_check();
        saved.push_back({h, pos, std::move(c), std::move(s)});
    }

    // Mutate forward past all snapshots
    ring.mutate_live(999, -42.0f);

    // First 12 handles were overwritten by wraparound -> MUST fail closed with STALE_GENERATION!
    for (size_t i = 0; i < 12; ++i) {
        CHECK(ring.rewind(saved[i].h) == RewindStatus::STALE_GENERATION);
    }
    CHECK(ring.current_pos() == 999);  // failed rewind did NOT corrupt live pos!

    // Restore from newest -> oldest across the 4 live slots (15, 14, 13, 12) so later-pos invalidation is tested cleanly
    for (int idx = 15; idx >= 12; --idx) {
        ring.mutate_live(800 + idx, -11.0f);
        int restored_pos = -1;
        CHECK(ring.rewind(saved[static_cast<size_t>(idx)].h, &restored_pos) == RewindStatus::OK);
        CHECK(restored_pos == saved[static_cast<size_t>(idx)].pos);
        auto [c, s] = ring.copy_live_state_for_check();
        CHECK(std::memcmp(c.data(), saved[static_cast<size_t>(idx)].conv.data(), kConvN * sizeof(float)) == 0);
        CHECK(std::memcmp(s.data(), saved[static_cast<size_t>(idx)].ssm.data(), kSsmN * sizeof(float)) == 0);
        // Any snapshot with pos > restored_pos (idx + 1) must now be invalidated!
        if (idx < 15) {
            CHECK(ring.rewind(saved[static_cast<size_t>(idx + 1)].h) == RewindStatus::EMPTY_SLOT);
        }
    }

    // Invalid slot bounds fail closed
    CHECK(ring.rewind({-1, 1}) == RewindStatus::INVALID_SLOT);
    CHECK(ring.rewind({4, 1}) == RewindStatus::INVALID_SLOT);

    // 2b. Concurrent TSan stress: 1 writer + 3 readers across 2,000 iterations (0 data races)
    std::atomic<bool> done{false};
    std::atomic<int> reader_ops{0};
    std::thread writer([&] {
        for (int iter = 0; iter < 500; ++iter) {
            ring.mutate_live(10 + (iter % 64), static_cast<float>(iter) * 0.25f);
            const SnapHandle h = ring.snap_slot(iter % static_cast<int>(kVramSnapSlots));
            ring.mutate_live(500 + (iter % 64), -1.0f);
            int p = -1;
            const RewindStatus st = ring.rewind(h, &p);
            CHECK(st == RewindStatus::OK && p == 10 + (iter % 64));
        }
        done.store(true, std::memory_order_release);
    });

    std::array<std::thread, 3> readers;
    for (int r = 0; r < 3; ++r) {
        readers[static_cast<size_t>(r)] = std::thread([&] {
            while (!done.load(std::memory_order_acquire)) {
                const int cnt = ring.live_valid_slot_count();
                const int pos = ring.current_pos();
                CHECK(cnt >= 0 && cnt <= static_cast<int>(kVramSnapSlots));
                CHECK(pos >= 0);
                reader_ops.fetch_add(1, std::memory_order_relaxed);
            }
        });
    }
    writer.join();
    for (auto& t : readers) t.join();

    std::printf("  -> 16-snap 4-slot wraparound: 12 stale fail-closed, 4 live 0-diff restore, later-pos invalidation OK\n");
    std::printf("  -> Concurrent TSan stress: 500 writer snap/rewind cycles + %d reader inspections: PASS\n\n",
                reader_ops.load());
}

void test_multiframe_and_audio_packing() {
    std::printf("=== [3] Multi-Frame (2..4 SD/Overview) & Frame+Audio Single-Forward Packing ===\n");

    struct MediaSpan {
        int row = 0;
        int count = 0;
        int32_t first_id = 0;
        bool is_audio = false;
    };

    auto verify_packed_prompt = [](const char* label, const std::vector<MediaSpan>& media, int framing_between,
                                   int max_chunk_budget) {
        std::vector<int32_t> prompt;
        std::vector<MediaSpan> expected_spans;
        int32_t next_text = 1000;
        int32_t next_media_id = kPictureId0;

        auto push_text = [&](int n) {
            for (int i = 0; i < n; ++i) prompt.push_back(next_text++);
        };

        push_text(4);  // header framing
        for (const auto& m : media) {
            MediaSpan sp = m;
            sp.row = static_cast<int>(prompt.size());
            sp.first_id = next_media_id;
            expected_spans.push_back(sp);
            for (int i = 0; i < m.count; ++i) prompt.push_back(next_media_id++);
            push_text(framing_between);
        }

        const int M = static_cast<int>(prompt.size());
        CHECK(M <= max_chunk_budget);

        // Re-extract spans from prompt tokens and verify exact non-overlapping monotonic IDs & positions
        int vis_toks = 0, aud_toks = 0, txt_toks = 0;
        int32_t prev_media_id = kPictureId0 - 1;
        size_t span_idx = 0;
        for (int pos = 0; pos < M; ++pos) {
            const int32_t tid = prompt[static_cast<size_t>(pos)];
            if (tid >= kPictureId0) {
                CHECK(tid > prev_media_id);  // strictly monotonic, zero overlap
                prev_media_id = tid;
                while (span_idx < expected_spans.size() &&
                       pos >= expected_spans[span_idx].row + expected_spans[span_idx].count) {
                    ++span_idx;
                }
                CHECK(span_idx < expected_spans.size());
                const auto& sp = expected_spans[span_idx];
                CHECK(pos >= sp.row && pos < sp.row + sp.count);
                CHECK(tid == sp.first_id + (pos - sp.row));
                if (sp.is_audio) ++aud_toks;
                else             ++vis_toks;
            } else {
                ++txt_toks;
            }
        }
        CHECK(vis_toks + aud_toks + txt_toks == M);
        std::printf("  %-26s | M=%3d <= %3d | vis=%3d aud=%2d txt=%2d | spans=%zu | monotonic=OK\n",
                    label, M, max_chunk_budget, vis_toks, aud_toks, txt_toks, expected_spans.size());
    };

    verify_packed_prompt("2x overview (64+64)", {{0, 64, 0, false}, {0, 64, 0, false}}, 6, 256);
    verify_packed_prompt("3x overview (64+64+64)", {{0, 64, 0, false}, {0, 64, 0, false}, {0, 64, 0, false}}, 6, 256);
    verify_packed_prompt("4x overview (4x64)", {{0, 64, 0, false}, {0, 64, 0, false}, {0, 64, 0, false}, {0, 64, 0, false}}, 6, 512);
    verify_packed_prompt("1x overview + 2x audio", {{0, 64, 0, false}, {0, 20, 0, true}, {0, 20, 0, true}}, 6, 256);
    verify_packed_prompt("2x SD(85) + 2x audio(20)", {{0, 85, 0, false}, {0, 20, 0, true}, {0, 85, 0, false}, {0, 20, 0, true}}, 6, 256);
    std::printf("\n");
}

}  // namespace

int main() {
    test_vram_budget_and_slab_lifetime();
    test_vram_duplex_snap_ring_and_tsan();
    test_multiframe_and_audio_packing();

    const int checks = g_checks.load();
    const int failures = g_failures.load();
    if (failures == 0) {
        std::printf("PASS checks=%d failures=0\n", checks);
        return 0;
    }
    std::fprintf(stderr, "FAIL checks=%d failures=%d\n", checks, failures);
    return 1;
}
