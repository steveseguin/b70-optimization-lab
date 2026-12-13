// Wave-17X Track B. Card-5 gates for #379 (two-phase transactional Inkling paged-KV growth with batched clears)
// and #374 (symmetric multi-tier full-attention workspace admission). The production code in
// arcane/src/models/inkling2_graph.hpp is exercised directly through Inkling2Rank's test friend: InkVmmClearKernel,
// grow_vmm_kv_planes (the body of Inkling2Rank::ensure_vmm_kv_rank) and the tier helpers behind the graph's
// admission. Nothing here re-implements them; the mirrors below model the documented results independently.
//
//   (0) InkVmmClearKernel zeroes exactly [dst, dst + bytes) for unaligned heads/tails, never a byte outside it.
//   (a) NaN canary (0x7FC00000) on every page of all 16 planes -> release -> re-grow with batch_clear=1: every
//       committed byte is 0x00 and every page is recycled (no fresh physical page).
//   (b) capacity 6000 (pitch ladder 1488 -> 2992 -> 6000, V re-spaced twice): batch_clear=1 and batch_clear=0 are
//       byte-identical to an independent mirror over every committed byte, the live prefix [0, old_pos) reads back
//       unchanged at the published pitch after every step, and the growth statistics agree.
//   (c) failure mid-transaction after live V rows exist at the old pitch: injected at plane 0, 7 and 15, a physical
//       cap at plane 15, plane 7 with batch_clear=0, and before the single wait (phase 2). Each must throw and
//       restore all 8 strides, the committed position, the free pool, the physical count and every slot's
//       committed bytes; the live K/V bytes must be identical (V excepted, by design, after a phase-2 failure). A
//       retry then matches a run that never failed.
//   (d) #374 tier admission {request, 1024, 512, 256} -> 128 across tight multi-rank headroom, plus equality of the tier
//       part with the earlier full_attn_want_part formula.
//
// Build like the engine TU (arcane/scripts/build.sh flags and include list), from the repository root:
//   icpx -fsycl -O2 -std=c++20 -Wall -Wextra -Wno-overriding-option -fp-model=precise -ffp-contract=off \
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -fsycl-targets=intel_gpu_bmg_g31 \
//     -D__SYCL_DISABLE_FALLBACK_ASSERT=1 -DB70_HAS_L0_BCS_INTEROP=1 -Iarcane/include -Iarcane/include/runtime \
//     -Iarcane/include/loaders -Iarcane/include/kernels/{dpas,moe,attention,ssm,norm_hc,quant,sampling} \
//     -Iarcane/src/models arcane/tests/test_inkling2_vmm_379_374_gpu.cpp -o "$TMPDIR/test_inkling2_vmm_379_374_gpu"
// The header brings every Inkling kernel into the device image, so build AOT like the engine.
// Run on the six-card host with ZES_ENABLE_SYSMAN=1 ZE_ENABLE_PCI_ID_DEVICE_ORDER=1
// ONEAPI_DEVICE_SELECTOR='level_zero:*' SYCL_CACHE_PERSISTENT=0 ZE_AFFINITY_MASK=5.
// `--tiers-only` runs (d) alone, without a device.
#include "../src/models/inkling2_graph.hpp"

#if !defined(B70_HAS_L0_BCS_INTEROP)
#error "build with -DB70_HAS_L0_BCS_INTEROP=1: Inkling paged KV exists only with Level Zero interop"
#endif

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace b70 {
// Named a friend by Inkling2Rank: forwards to the production helpers only.
struct Inkling2VmmTestAccess {
    using Rank = Inkling2Rank;
    using History = Rank::AttentionHistory;
    using Visits = Rank::VmmVisits;
    using Stats = Rank::VmmGrowStats;
    static constexpr int visits = Rank::vmm_visits, planes = Rank::full_buffers;
    static constexpr int kv_channels = Rank::kv_heads * Rank::head_width;
    static constexpr int query_heads = Rank::query_heads, head_width = Rank::head_width;

    static int grow(VmmKvPool& pool, sycl::queue& q, const Visits& v, int end_pos, int capacity, size_t kd,
                    bool batch_clear, Stats* stats = nullptr, const std::function<void(int)>* fault = nullptr) {
        return Rank::grow_vmm_kv_planes(pool, q, v, end_pos, capacity, kd, batch_clear, stats, fault);
    }
    static void clear(sycl::queue& q, uint8_t* dst, size_t bytes) { Rank::InkVmmClearKernel::enqueue(q, dst, bytes); }
    static size_t base_part(int ctx, int max_step) { return Rank::full_attn_base_part(ctx, max_step); }
    static size_t tier_part(int ctx, int max_step, size_t heads, int blocks) {
        return Rank::full_attn_tier_part(ctx, max_step, heads, blocks);
    }
    static size_t part_bytes(size_t part) { return Rank::full_attn_part_bytes(part); }
    template <class F> static int admit(int req, F&& fits) {
        return Rank::admit_full_attn_tier(req, std::forward<F>(fits));
    }
};
} // namespace b70

namespace {

using A = b70::Inkling2VmmTestAccess;
using Props = b70::inkling_ops::dense_detail::KernelProperties;

constexpr size_t MiB = size_t(1) << 20;
constexpr int capacity = 6000;                        // not a power of two
constexpr size_t kd = size_t(A::kv_channels);         // one card: 8 KV heads x 128 channels
constexpr size_t row_bytes = kd * sizeof(uint16_t);
constexpr uint32_t canary = 0x7FC00000u;               // FP32 quiet NaN; its high FP16 half is NaN too
constexpr std::array<int, 5> steps{1000, 2000, 2500, 5000, 6000};
static_assert(A::visits == 8 && A::planes == 16, "eight paged visits, sixteen planes");

void check(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error(what);
}

bool env_is(const char* key, std::string_view value) {
    const char* current = std::getenv(key);
    return current && value == current;
}

sycl::nd_range<1> items(size_t n) { return {(n + 63) / 64 * 64, 64}; }

struct WordCopy : Props {
    const uint32_t* src;
    uint32_t* dst;
    size_t words;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < words) dst[i] = src[i];
    }
};
struct WordFill : Props {
    uint32_t* dst;
    size_t words;
    uint32_t value;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < words) dst[i] = value;
    }
};
struct ByteFill : Props {
    uint8_t* dst;
    size_t bytes;
    uint8_t value;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i < bytes) dst[i] = value;
    }
};
// V[channel][stride]: write positions [p0, p0 + n) of every channel from src[channel][n].
struct WriteV : Props {
    const uint16_t* src;
    uint16_t* v;
    size_t stride, p0, n, channels;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= channels * n) return;
        const size_t c = i / n, j = i % n;
        v[c * stride + p0 + j] = src[i];
    }
};

// Native VMM VA is read and written by compute kernels only, staged through device USM (as test_vmm_kv_gpu).
class Lab {
    sycl::queue& q_;
    uint32_t* scratch_ = nullptr;
    size_t cap_ = 0;

public:
    Lab(sycl::queue& q, size_t bytes) : q_(q), scratch_(sycl::malloc_device<uint32_t>(bytes / 4, q)), cap_(bytes) {
        if (!scratch_) throw std::bad_alloc();
    }
    ~Lab() {
        q_.wait();
        sycl::free(scratch_, q_);
    }
    Lab(const Lab&) = delete;
    Lab& operator=(const Lab&) = delete;
    sycl::queue& q() { return q_; }
    uint32_t* scratch() { return scratch_; }

    std::vector<uint8_t> read(const void* va, size_t bytes) {
        check(bytes % 4 == 0 && bytes <= cap_, "read size");
        std::vector<uint8_t> host(bytes);
        if (!bytes) return host;
        q_.parallel_for(items(bytes / 4), WordCopy{{}, static_cast<const uint32_t*>(va), scratch_, bytes / 4});
        q_.memcpy(host.data(), scratch_, bytes);
        q_.wait_and_throw();
        return host;
    }
    void write(void* va, const void* host, size_t bytes) {
        check(bytes % 4 == 0 && bytes <= cap_, "write size");
        if (!bytes) return;
        q_.memcpy(scratch_, host, bytes);
        q_.wait_and_throw();
        q_.parallel_for(items(bytes / 4), WordCopy{{}, scratch_, static_cast<uint32_t*>(va), bytes / 4});
        q_.wait_and_throw();
    }
    void write_v(uint16_t* v, const std::vector<uint16_t>& src, size_t stride, size_t p0, size_t n) {
        check(src.size() == kd * n && src.size() * 2 <= cap_, "V write size");
        if (!n) return;
        q_.memcpy(scratch_, src.data(), src.size() * 2);
        q_.wait_and_throw();
        q_.parallel_for(items(src.size()),
                        WriteV{{}, reinterpret_cast<const uint16_t*>(scratch_), v, stride, p0, n, kd});
        q_.wait_and_throw();
    }
    void fill(void* va, size_t bytes, uint32_t word) {
        check(bytes % 4 == 0, "fill size");
        if (!bytes) return;
        q_.parallel_for(items(bytes / 4), WordFill{{}, static_cast<uint32_t*>(va), bytes / 4, word});
        q_.wait_and_throw();
    }
};

// Finite, never-zero FP16 bits for live row (p, c) of a visit's K or V.
uint16_t live_value(int idx, bool is_v, size_t p, size_t c) {
    uint32_t h = uint32_t(p) * 0x9E3779B1u ^ uint32_t(c) * 0x85EBCA77u ^ uint32_t(2 * idx + is_v) * 0xC2B2AE3Du;
    h ^= h >> 15;
    h *= 0x2C1B3C6Du;
    h ^= h >> 12;
    const uint32_t sign = (h >> 16) & 0x8000u, exponent = 1u + (h >> 20) % 30u, mantissa = h & 0x3FFu;
    return uint16_t(sign | exponent << 10 | mantissa);
}

size_t pages_for(size_t bytes, size_t page) { return (bytes + page - 1) / page; }

// The documented pitch series: SG16-aligned halvings of the padded capacity; the smallest one that holds
// max(end_pos, one page of rows).
size_t ladder_pitch(int end_pos, size_t page) {
    std::vector<size_t> ladder;
    for (size_t p = (size_t(capacity) + 15) / 16 * 16; p >= 16; p = p / 32 * 16) ladder.push_back(p);
    const size_t need = std::max(size_t(end_pos), page / row_bytes);
    size_t best = ladder.front();
    for (size_t p : ladder)
        if (p >= need) best = std::min(best, p);
    return best;
}

// Inkling2Rank's paged state: one pool, eight visit histories, the committed position.
struct PagedRank {
    std::unique_ptr<b70::VmmKvPool> pool;
    std::array<A::History, 8> hist{};
    A::Visits visits{};
    int committed = 0;
    bool batch_clear = true;

    PagedRank(sycl::queue& q, bool batch, size_t cap_bytes) : batch_clear(batch) {
        const size_t linear = (size_t(capacity) + 15) / 16 * 16;
        pool = std::make_unique<b70::VmmKvPool>(q, A::planes, linear * row_bytes, cap_bytes);
        for (int idx = 0; idx < A::visits; ++idx) {
            auto& h = hist[size_t(idx)];
            h.key = static_cast<sycl::half*>(pool->slot_ptr(2 * idx));
            h.value = static_cast<sycl::half*>(pool->slot_ptr(2 * idx + 1));
            h.stride = 0;
            visits[size_t(idx)] = &h;
        }
    }
    // Inkling2Rank::ensure_vmm_kv_rank, with the knob passed in instead of read from the environment.
    void ensure(sycl::queue& q, int end_pos, A::Stats* stats = nullptr, const std::function<void(int)>* fault = nullptr) {
        if (end_pos <= committed) return;
        committed = A::grow(*pool, q, visits, end_pos, capacity, kd, batch_clear, stats, fault);
    }
    // Inkling2Rank::release_vmm_kv.
    void release() {
        committed = 0;
        for (auto& h : hist) h.stride = 0;
        for (int s = 0; s < A::planes; ++s) pool->release_slot(s);
    }
    std::array<size_t, 8> strides() const {
        std::array<size_t, 8> out{};
        for (int idx = 0; idx < A::visits; ++idx) out[size_t(idx)] = size_t(hist[size_t(idx)].stride);
        return out;
    }
    std::array<size_t, 16> committed_bytes() const {
        std::array<size_t, 16> out{};
        for (int s = 0; s < A::planes; ++s) out[size_t(s)] = pool->committed_bytes(s);
        return out;
    }
};

// Expected bytes of every committed plane: new bytes are zero, then V channels are re-spaced high bands first.
struct Mirror {
    std::array<std::vector<uint16_t>, 16> plane;

    void sync(const PagedRank& r, const std::array<size_t, 8>& old_strides) {
        for (int s = 0; s < A::planes; ++s) plane[size_t(s)].resize(r.pool->committed_bytes(s) / 2, 0);
        for (int idx = 0; idx < A::visits; ++idx) {
            const size_t old = old_strides[size_t(idx)], pitch = size_t(r.hist[size_t(idx)].stride);
            if (pitch <= old || !old) continue;
            auto& v = plane[size_t(2 * idx + 1)];
            for (size_t hi = kd; hi > 1;) {
                const size_t lo = (hi + 1) / 2;
                for (size_t c = lo; c < hi; ++c) std::memmove(&v[c * pitch], &v[c * old], old * sizeof(uint16_t));
                hi = lo;
            }
        }
    }
};

// Write live rows [p0, p1) of every visit at the published V pitch, on the device and in the mirror.
void write_rows(Lab& lab, PagedRank& r, Mirror* m, size_t p0, size_t p1) {
    const size_t n = p1 - p0;
    std::vector<uint16_t> k(n * kd), v(n * kd);
    for (int idx = 0; idx < A::visits; ++idx) {
        const size_t stride = size_t(r.hist[size_t(idx)].stride);
        check(p1 <= stride && size_t(r.committed) >= p1, "rows beyond the committed prefix");
        for (size_t j = 0; j < n; ++j)
            for (size_t c = 0; c < kd; ++c) {
                k[j * kd + c] = live_value(idx, false, p0 + j, c);
                v[c * n + j] = live_value(idx, true, p0 + j, c);
            }
        lab.write(reinterpret_cast<uint8_t*>(r.hist[size_t(idx)].key) + p0 * row_bytes, k.data(), n * row_bytes);
        lab.write_v(reinterpret_cast<uint16_t*>(r.hist[size_t(idx)].value), v, stride, p0, n);
        if (!m) continue;
        auto& mk = m->plane[size_t(2 * idx)];
        auto& mv = m->plane[size_t(2 * idx + 1)];
        std::copy(k.begin(), k.end(), mk.begin() + std::ptrdiff_t(p0 * kd));
        for (size_t c = 0; c < kd; ++c)
            for (size_t j = 0; j < n; ++j) mv[c * stride + p0 + j] = v[c * n + j];
    }
}

std::vector<uint8_t> read_plane(Lab& lab, const PagedRank& r, int slot) {
    return lab.read(r.pool->slot_ptr(slot), r.pool->committed_bytes(slot));
}

// Every committed byte of every plane equals the mirror.
void compare_mirror(Lab& lab, const PagedRank& r, const Mirror& m, const std::string& what, bool v_planes = true) {
    for (int s = 0; s < A::planes; ++s) {
        if (!v_planes && s % 2) continue;
        const auto got = read_plane(lab, r, s);
        const auto& want = m.plane[size_t(s)];
        check(got.size() == want.size() * 2, what + ": plane " + std::to_string(s) + " size");
        size_t diff = 0;
        for (size_t i = 0; i < want.size(); ++i) {
            uint16_t g;
            std::memcpy(&g, got.data() + 2 * i, 2);
            diff += g != want[i];
        }
        check(diff == 0, what + ": plane " + std::to_string(s) + " differs in " + std::to_string(diff) + " halves");
    }
}

// The live prefix [0, written) reads back at the published pitch.
void check_live(Lab& lab, const PagedRank& r, size_t written, const std::string& what) {
    for (int idx = 0; idx < A::visits; ++idx) {
        const size_t stride = size_t(r.hist[size_t(idx)].stride);
        const auto k = read_plane(lab, r, 2 * idx), v = read_plane(lab, r, 2 * idx + 1);
        check(k.size() >= written * row_bytes && (written == 0 || v.size() >= ((kd - 1) * stride + written) * 2),
              what + ": live prefix beyond the committed planes");
        size_t bad = 0;
        for (size_t p = 0; p < written; ++p)
            for (size_t c = 0; c < kd; ++c) {
                uint16_t kb, vb;
                std::memcpy(&kb, k.data() + (p * kd + c) * 2, 2);
                std::memcpy(&vb, v.data() + (c * stride + p) * 2, 2);
                bad += kb != live_value(idx, false, p, c);
                bad += vb != live_value(idx, true, p, c);
            }
        check(bad == 0, what + ": visit " + std::to_string(idx) + " live rows changed (" + std::to_string(bad) + ")");
    }
}

// Commit every plane in full, write the canary over all of it and release: the free list then holds NaN pages.
void poison_free_list(Lab& lab, PagedRank& r, sycl::queue& q) {
    r.ensure(q, capacity);
    for (int s = 0; s < A::planes; ++s) lab.fill(r.pool->slot_ptr(s), r.pool->committed_bytes(s), canary);
    const auto sample = read_plane(lab, r, A::planes - 1);
    uint32_t word;
    std::memcpy(&word, sample.data() + sample.size() - 4, 4);
    check(word == canary, "canary did not reach the pages");
    r.release();
}

// ---- (0) the clear kernel's exact range -------------------------------------------------------------------------
void gate_clear_kernel(Lab& lab) {
    sycl::queue& q = lab.q();
    constexpr size_t span = 8192 + 64;
    auto* buf = reinterpret_cast<uint8_t*>(lab.scratch());
    const std::array<std::pair<size_t, size_t>, 14> cases{{{0, 0}, {0, 1}, {1, 1}, {3, 13}, {1, 15}, {0, 16},
        {5, 16}, {15, 17}, {16, 32}, {7, 4000}, {0, 8192}, {9, 8183}, {12, 8180}, {33, 8191}}};
    for (const auto& [off, len] : cases) {
        q.parallel_for(items(span), ByteFill{{}, buf, span, 0xA5});
        A::clear(q, buf + off, len);
        std::vector<uint8_t> host(span);
        q.memcpy(host.data(), buf, span);
        q.wait_and_throw();
        size_t bad = 0;
        for (size_t i = 0; i < span; ++i) bad += host[i] != ((i >= off && i < off + len) ? 0 : 0xA5);
        check(bad == 0, "InkVmmClearKernel off=" + std::to_string(off) + " len=" + std::to_string(len) +
                            " wrong bytes " + std::to_string(bad));
    }
    std::printf("[0] InkVmmClearKernel exact range: %zu head/tail cases PASS\n", cases.size());
}

// ---- (a) NaN canary -> release -> batched re-growth --------------------------------------------------------------
void gate_canary(Lab& lab, sycl::queue& q) {
    PagedRank r(q, /*batch=*/true, 1024 * MiB);
    const size_t page = r.pool->page_size();
    poison_free_list(lab, r, q);
    const size_t creates = r.pool->physical_create_count(), physical = r.pool->total_physical_allocated_bytes();
    check(r.pool->free_pool_bytes() == physical && r.pool->total_committed_bytes() == 0, "release did not free all");
    size_t k_pages = 0, v_pages = 0, pitch = 0;
    for (int end : steps) {
        A::Stats s;
        r.ensure(q, end, &s);
        const size_t want_pitch = ladder_pitch(end, page);
        const size_t want_k = pages_for(size_t(end) * row_bytes, page);
        const size_t want_v = std::max(v_pages, pages_for(want_pitch * row_bytes, page));
        const size_t mapped = A::visits * ((want_k - k_pages) + (want_v - v_pages));
        check(s.fresh_pages == 0 && s.recycled_pages == mapped && s.cleared_bytes == mapped * page,
              "canary step " + std::to_string(end) + ": page accounting");
        check(s.k_planes == (want_k > k_pages ? A::visits : 0) && s.v_planes == (want_v > v_pages ? A::visits : 0) &&
                  s.pitch_changes == (want_pitch > pitch ? A::visits : 0) && s.waited == (mapped > 0),
              "canary step " + std::to_string(end) + ": plane statistics");
        k_pages = want_k;
        v_pages = want_v;
        pitch = want_pitch;
        size_t nonzero = 0, nan_words = 0;
        for (int sl = 0; sl < A::planes; ++sl) {
            const auto bytes = read_plane(lab, r, sl);
            check(bytes.size() == (sl % 2 ? v_pages : k_pages) * page, "canary committed size");
            for (size_t i = 0; i < bytes.size(); i += 4) {
                uint32_t w;
                std::memcpy(&w, bytes.data() + i, 4);
                nonzero += w != 0;
                nan_words += w == canary;
            }
        }
        check(nonzero == 0, "canary step " + std::to_string(end) + ": " + std::to_string(nonzero) +
                                " nonzero words (" + std::to_string(nan_words) + " NaN canaries) survived");
        std::printf("[a] end_pos %d pitch %zu covered %d: %zu recycled pages, all 16 planes 0x00 (%.1f ms)\n", end,
                    pitch, r.committed, s.recycled_pages, s.ms);
    }
    check(r.pool->physical_create_count() == creates && r.pool->total_physical_allocated_bytes() == physical,
          "canary re-growth created physical pages");
    std::printf("[a] NaN canary -> release -> batch_clear=1 re-growth PASS\n");
}

// ---- (b) pitch-doubling relocation, batch_clear=1 vs batch_clear=0 ---------------------------------------------------
void gate_relocation(Lab& lab, sycl::queue& q) {
    PagedRank batched(q, true, 1024 * MiB), legacy(q, false, 1024 * MiB);
    poison_free_list(lab, batched, q);
    poison_free_list(lab, legacy, q);
    const size_t page = batched.pool->page_size();
    check(page == 2 * MiB, "unexpected B70 VMM page size");
    // The ladder this capacity must produce on 2 MiB pages: two V re-spacings, the last to the padded capacity.
    constexpr std::array<size_t, 5> want_pitch{1488, 2992, 2992, 6000, 6000};
    constexpr std::array<int, 5> want_cover{1024, 2048, 2992, 5120, 6000};
    Mirror m;
    size_t written = 0;
    for (size_t i = 0; i < steps.size(); ++i) {
        const int end = steps[i];
        const auto old_strides = batched.strides();
        check(old_strides == legacy.strides(), "strides diverged");
        A::Stats sb, sl;
        batched.ensure(q, end, &sb);
        legacy.ensure(q, end, &sl);
        const std::string tag = "relocation step " + std::to_string(end);
        check(ladder_pitch(end, page) == want_pitch[i], tag + ": ladder model");
        check(batched.committed == want_cover[i] && legacy.committed == want_cover[i], tag + ": committed position");
        for (int idx = 0; idx < A::visits; ++idx)
            check(size_t(batched.hist[size_t(idx)].stride) == want_pitch[i] &&
                      size_t(legacy.hist[size_t(idx)].stride) == want_pitch[i], tag + ": published pitch");
        const auto cb = batched.committed_bytes();
        check(cb == legacy.committed_bytes(), tag + ": committed bytes differ between clear modes");
        for (int s = 0; s < A::planes; ++s) {
            const size_t want = s % 2 ? pages_for(want_pitch[i] * row_bytes, page) * page
                                      : pages_for(size_t(end) * row_bytes, page) * page;
            check(cb[size_t(s)] == want, tag + ": plane " + std::to_string(s) + " committed bytes");
        }
        const bool moved = want_pitch[i] > old_strides[0] && old_strides[0] > 0;
        check(sb.k_planes == sl.k_planes && sb.v_planes == sl.v_planes && sb.pitch_changes == sl.pitch_changes &&
                  sb.cleared_bytes == sl.cleared_bytes &&
                  sb.fresh_pages + sb.recycled_pages == sl.fresh_pages + sl.recycled_pages,
              tag + ": statistics differ between clear modes");
        check(sb.waited == (sb.k_planes + sb.v_planes > 0 || moved) && sl.waited == moved, tag + ": single wait");
        m.sync(batched, old_strides);
        compare_mirror(lab, batched, m, tag + " batch_clear=1");
        compare_mirror(lab, legacy, m, tag + " batch_clear=0");
        check_live(lab, batched, written, tag + " batch_clear=1");
        check_live(lab, legacy, written, tag + " batch_clear=0");
        std::printf("[b] end_pos %d: pitch %zu->%zu%s, K +%d V +%d planes, batch %.2f ms / per-plane %.2f ms, "
                    "16 planes byte-identical, live [0, %zu) intact\n", end, old_strides[0], want_pitch[i],
                    moved ? " (V re-spaced)" : "", sb.k_planes, sb.v_planes, sb.ms, sl.ms, written);
        write_rows(lab, batched, &m, written, size_t(end));
        write_rows(lab, legacy, nullptr, written, size_t(end));
        written = size_t(end);
    }
    compare_mirror(lab, batched, m, "final batch_clear=1");
    compare_mirror(lab, legacy, m, "final batch_clear=0");
    check_live(lab, legacy, written, "final batch_clear=0");
    std::printf("[b] capacity 6000 V-pitch doubling: batch_clear=1 == batch_clear=0 == mirror PASS\n");
}

// ---- (c) failure mid-transaction --------------------------------------------------------------------------------
struct Injected : std::runtime_error {
    using std::runtime_error::runtime_error;
};

enum class Fail { inject, cap };

void fail_case(Lab& lab, sycl::queue& q, const char* name, bool batch, Fail how, int plane) {
    const std::string tag = std::string("failure ") + name;
    constexpr int old_pos = 1000, new_pos = 2000;
    // 1000 -> 2000 grows every plane by one page: K 1 -> 2, V 2 -> 3 (pitch 1488 -> 2992).
    size_t cap = 1024 * MiB;
    if (how == Fail::cap) cap = size_t(A::visits * (1 + 2) + plane) * 2 * MiB;   // the (plane+1)-th new page fails
    PagedRank r(q, batch, cap);
    Mirror m;
    r.ensure(q, old_pos);
    m.sync(r, {});
    write_rows(lab, r, &m, 0, old_pos);
    const auto strides = r.strides();
    const auto bytes = r.committed_bytes();
    const int committed = r.committed;
    const size_t free_pool = r.pool->free_pool_bytes(), physical = r.pool->total_physical_allocated_bytes();
    std::array<std::vector<uint8_t>, 16> before;
    for (int s = 0; s < A::planes; ++s) before[size_t(s)] = read_plane(lab, r, s);

    const std::function<void(int)> fault = [&](int p) {
        if (how == Fail::inject && p == plane) throw Injected("injected at plane " + std::to_string(p));
    };
    bool threw = false;
    std::string message;
    try {
        r.ensure(q, new_pos, nullptr, &fault);
    } catch (const Injected& e) {
        threw = how == Fail::inject;
        message = e.what();
    } catch (const std::length_error& e) {
        threw = how == Fail::cap;
        message = e.what();
    }
    check(threw, tag + ": the expected exception did not reach the caller");
    check(r.strides() == strides && r.committed == committed, tag + ": strides or committed position published");
    check(r.committed_bytes() == bytes, tag + ": committed bytes not restored");
    check(r.pool->free_pool_bytes() == free_pool && r.pool->total_physical_allocated_bytes() == physical,
          tag + ": free pool or physical count not restored");
    const bool phase2 = plane >= A::planes;
    for (int s = 0; s < A::planes; ++s) {
        if (phase2 && s % 2) continue;
        check(read_plane(lab, r, s) == before[size_t(s)], tag + ": plane " + std::to_string(s) + " bytes changed");
    }
    if (phase2)
        std::printf("[c] %s: SKIPPED V-plane byte compare: the in-place V move was submitted, so V rows are "
                    "undefined by design (the graph requires reset() after a failed step)\n", name);
    // A retry on the rolled-back pool matches a run that never failed (for Fail::cap, the cap intentionally stays too small for new_pos).
    if (how == Fail::cap) {
        std::printf("[c] %-28s threw \"%s\"; strides %zu, committed %d, free %zu MiB, physical %zu MiB restored; "
                    "live K/V intact PASS\n", name, message.c_str(), strides[0], committed, free_pool / MiB,
                    physical / MiB);
        return;
    }
    const auto old_strides = r.strides();
    r.ensure(q, new_pos);
    check(r.committed == 2048, tag + ": retry committed position");
    for (int idx = 0; idx < A::visits; ++idx) check(r.hist[size_t(idx)].stride == 2992, tag + ": retry pitch");
    m.sync(r, old_strides);
    compare_mirror(lab, r, m, tag + " retry", /*v_planes=*/!phase2);
    if (!phase2) check_live(lab, r, old_pos, tag + " retry");
    std::printf("[c] %-28s threw \"%s\"; strides %zu, committed %d, free %zu MiB, physical %zu MiB restored; "
                "live K%s intact; retry PASS\n", name, message.c_str(), strides[0], committed, free_pool / MiB,
                physical / MiB, phase2 ? "" : "/V");
}

void gate_failures(Lab& lab, sycl::queue& q) {
    fail_case(lab, q, "inject plane 0 (K0)", true, Fail::inject, 0);
    fail_case(lab, q, "inject plane 7 (V3)", true, Fail::inject, 7);
    fail_case(lab, q, "inject plane 15 (V7)", true, Fail::inject, 15);
    fail_case(lab, q, "physical cap at plane 15", true, Fail::cap, 15);
    fail_case(lab, q, "inject plane 7, per-plane", false, Fail::inject, 7);
    fail_case(lab, q, "inject before the wait", true, Fail::inject, A::planes);
    std::printf("[c] transactional rollback PASS\n");
}

// ---- (d) #374 tier admission ------------------------------------------------------------------------------------
struct FakeRank {
    size_t tier_heads, room, kv_headroom;
};

void gate_tiers() {
    constexpr size_t init_headroom = size_t(640) << 20, kv = size_t(4) << 30;
    constexpr size_t huge = std::numeric_limits<size_t>::max() / 2;
    // The graph's rule per rank: a strictly larger part than the base that fits room() beside both headrooms.
    auto fits = [&](const FakeRank& r, int ctx, int ms, int cand) {
        const size_t base = A::base_part(ctx, ms), want = A::tier_part(ctx, ms, r.tier_heads, cand);
        return want > base && A::part_bytes(want) + r.kv_headroom + init_headroom <= r.room;
    };
    auto need = [&](size_t heads, int ctx, int ms, int blocks) {
        return A::part_bytes(A::tier_part(ctx, ms, heads, blocks)) + kv + init_headroom;
    };
    int cases = 0;
    auto expect = [&](const char* name, int req, const std::vector<FakeRank>& ranks, int ctx, int ms, int want,
                      const std::vector<int>& want_tried) {
        std::vector<int> tried;
        const int got = A::admit(req, [&](int cand) {
            tried.push_back(cand);
            return std::all_of(ranks.begin(), ranks.end(), [&](const FakeRank& r) { return fits(r, ctx, ms, cand); });
        });
        std::string order;
        for (int t : tried) order += (order.empty() ? "" : ",") + std::to_string(t);
        check(got == want && tried == want_tried, std::string("tier ") + name + ": admitted " + std::to_string(got) +
                                                      " after [" + order + "]");
        std::printf("[d] %-44s request %4d -> tier %4d (tried [%s])\n", name, req, got, order.c_str());
        ++cases;
    };
    constexpr int ctx = 131072, ms = 512;
    const size_t full = 24, tp2 = 12, tp4 = 6;
    const FakeRank roomy{full, huge, kv};
    expect("two ranks, room for 1024", 1024, {{full, need(full, ctx, ms, 1024), kv}, roomy}, ctx, ms, 1024, {1024});
    expect("rank 1 one byte short of 1024", 1024, {roomy, {full, need(full, ctx, ms, 1024) - 1, kv}}, ctx, ms, 512,
           {1024, 512});
    expect("rank 1 one byte short of 512", 1024, {roomy, {full, need(full, ctx, ms, 512) - 1, kv}}, ctx, ms, 256,
           {1024, 512, 256});
    expect("rank 1 one byte short of 256", 1024, {roomy, {full, need(full, ctx, ms, 256) - 1, kv}}, ctx, ms, 128,
           {1024, 512, 256});
    expect("four ranks, rank 3 fits 256 only", 1024, {roomy, roomy, roomy, {full, need(full, ctx, ms, 256), kv}}, ctx,
           ms, 256, {1024, 512, 256});
    expect("request 512 (each candidate once)", 512, {roomy, {full, need(full, ctx, ms, 512) - 1, kv}}, ctx, ms, 256,
           {512, 256});
    expect("request 128 (group stream off / one card)", 128, {roomy, roomy}, ctx, ms, 128, {});
    expect("request 2048 over 1024 context blocks", 2048, {roomy, roomy}, ctx, ms, 2048, {2048});
    expect("128K: 2048 and 1024 have the same footprint", 2048,
           {roomy, {full, need(full, ctx, ms, 2048) - 1, kv}}, ctx, ms, 512, {2048, 1024, 512});
    constexpr int long_ctx = 147456;
    const size_t mid = need(tp2, long_ctx, ms, 1024);
    const FakeRank roomy_tp2{tp2, huge, kv};
    expect("144Ki: rank 1 fits 1024 but not 2048", 2048, {roomy_tp2, {tp2, mid, kv}}, long_ctx, ms, 1024,
           {2048, 1024});
    expect("144Ki: rank 1 one byte short of 1024", 2048, {roomy_tp2, {tp2, mid - 1, kv}}, long_ctx, ms, 512,
           {2048, 1024, 512});
    expect("144Ki: 2048 fits exactly", 2048, {roomy_tp2, {tp2, need(tp2, long_ctx, ms, 2048), kv}}, long_ctx, ms,
           2048, {2048});
    expect("request 300 (not a multiple of 128)", 300, {roomy, {full, need(full, ctx, ms, 300) - 1, kv}}, ctx, ms, 256,
           {300, 256});
    expect("8K context: no tier beats the base", 1024, {roomy, roomy}, 8192, ms, 128, {1024, 512, 256});
    expect("TP2 head split, room for 1024", 1024, {{tp2, huge, kv}, {tp2, huge, kv}}, ctx, ms, 1024, {1024});
    expect("TP2 head split, short of 1024", 1024, {{tp2, huge, kv}, {tp2, need(tp2, ctx, ms, 1024) - 1, kv}}, ctx, ms,
           512, {1024, 512});
    expect("TP2 head split, short of 512 (256 = base)", 1024, {{tp2, huge, kv}, {tp2, need(tp2, ctx, ms, 512) - 1, kv}},
           ctx, ms, 128, {1024, 512, 256});
    expect("TP4 head split, short of 1024 (512 = base)", 1024,
           {{tp4, huge, kv}, {tp4, huge, kv}, {tp4, huge, kv}, {tp4, need(tp4, ctx, ms, 1024) - 1, kv}}, ctx, ms, 128,
           {1024, 512, 256});
    expect("decode-only step (M=1), room for 1024", 1024, {roomy, roomy}, ctx, 1, 1024, {1024});

    // The tier part equals the earlier full_attn_want_part formula for every request, and the base below 129 blocks.
    size_t compared = 0;
    for (size_t heads : {full, tp2, tp4})
        for (int c : {1, 2048, 16384, 16385, 40000, 131072, 262144})
            for (int m : {1, 4, 8, 16, 512})
                for (int req : {128, 129, 256, 300, 512, 1024, 2048}) {
                    const size_t base = A::base_part(c, m), blocks = (size_t(c) + 127) / 128;
                    const size_t legacy = std::max(base, size_t(std::min(8, m)) * heads *
                                                             std::min<size_t>(blocks, size_t(req)));
                    check(A::tier_part(c, m, heads, req) == legacy, "tier part differs from the earlier want part");
                    check(A::tier_part(c, m, heads, 128) == base, "tier 128 is not the base");
                    check(A::part_bytes(legacy) == legacy * (size_t(A::head_width) + 2) * sizeof(float), "part bytes");
                    ++compared;
                }
    std::printf("[d] #374 tier admission: %d scenarios, %zu tier-part equalities PASS\n", cases, compared);
}

} // namespace

int main(int argc, char** argv) try {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    gate_tiers();
    if (argc > 1 && std::string_view(argv[1]) == "--tiers-only") {
        std::printf("SKIPPED GPU gates (0, a, b, c): --tiers-only\nPASS (tiers only)\n");
        return 0;
    }
    check(env_is("ZE_AFFINITY_MASK", "5") && env_is("ZES_ENABLE_SYSMAN", "1"),
          "requires ZE_AFFINITY_MASK=5 and ZES_ENABLE_SYSMAN=1");
    sycl::device dev([](const sycl::device& d) {
        return d.is_gpu() && d.get_backend() == sycl::backend::ext_oneapi_level_zero ? 1 : -1;
    });
    const std::string name = dev.get_info<sycl::info::device::name>();
    check(name.find("B70") != std::string::npos, "selected device is not a B70");
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    check(pci == "0000:e3:00.0", "unexpected Card 5 PCI address " + pci);
    auto errors = [](const sycl::exception_list& es) {
        for (const auto& e : es) std::rethrow_exception(e);
    };
    sycl::queue q(sycl::context(dev), dev, errors, sycl::property::queue::in_order{});
    check(q.is_in_order(), "expected an in-order queue");
    check(b70::vmm_supported(q), "Level Zero VMM unavailable");
    std::printf("card=5 pci=%s device=%s driver=%s\n", pci.c_str(), name.c_str(),
                dev.get_info<sycl::info::device::driver_version>().c_str());
    {
        Lab lab(q, 16 * MiB);
        gate_clear_kernel(lab);
        gate_canary(lab, q);
        gate_relocation(lab, q);
        gate_failures(lab, q);
    }
    q.wait_and_throw();
    std::printf("ALL WAVE-17X #379/#374 GATES PASSED\n");
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
