// Issue #657 CPU regression test (ASan+UBSan): caller-level forced refusal of
// Muse W1B INT8 activation scratch reuse.
//
// Exercises the exact ScratchUse contract in muse_glimmer_int8_fast.hpp through
// a host-side caller harness matching MuseGlimmerGraph (int8_launch / project)
// and MuseDFlashAssistant (int8_launch / mm / mm_shared):
//   1. Separate non-aliasing verify-BF16 `packed` and long-prefill/INT8
//      `prefill_packed` allocations with a shared `sums` buffer.
//   2. Unfused target INT8 projection succeeds -> same input -> next INT8
//      launcher refuses (via real i8fast::project_ok refusal or !int8_rows(M))
//      -> BF16 fallback MUST repack BOTH `prefill_packed` bytes AND `sums`
//      (zero stale INT8 bytes read) -> third valid BF16 reuse works -> next
//      INT8 projection repacks freshly -> subsequent identical INT8 reuses.
//   3. Changed source/M/K/Mode invalidation, Q/K/V/gate (project4_ok),
//      gate/up (gate_up_ok), SIMT/no-write fallback, verify-BF16 `packed`/sums
//      independence, and target -> assistant handoff without false aliasing.

#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif

#include "platform.hpp"
#include "muse_glimmer_int8_fast.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace i8 = b70::muse::i8fast;

namespace {

int g_checks = 0;
int g_failures = 0;

void check(bool ok, const std::string& msg) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        std::fprintf(stderr, "FAIL: %s\n", msg.c_str());
    }
}

struct AlignedBuf {
    void* ptr = nullptr;
    size_t bytes = 0;

    explicit AlignedBuf(size_t n) : bytes(((n + 63) / 64) * 64) {
        if (bytes == 0) bytes = 64;
        if (posix_memalign(&ptr, 64, bytes) != 0 || !ptr) {
            std::fprintf(stderr, "FATAL: posix_memalign(%zu) failed\n", bytes);
            std::abort();
        }
        std::memset(ptr, 0, bytes);
    }
    AlignedBuf(const AlignedBuf&) = delete;
    AlignedBuf& operator=(const AlignedBuf&) = delete;
    ~AlignedBuf() { std::free(ptr); }

    uint8_t* u8() const noexcept { return static_cast<uint8_t*>(ptr); }
    float* f32() const noexcept { return static_cast<float*>(ptr); }
    uint16_t* u16() const noexcept { return static_cast<uint16_t*>(ptr); }
};

// Sentinel headers written into scratch buffers so any stale read is caught
// immediately on the actual bytes and sums.
constexpr uint32_t kTagInt8 = 0x49385343u;       // "I8SC"
constexpr uint32_t kTagBf16Prefill = 0x42313650u; // "B16P"
constexpr uint32_t kTagBf16Verify = 0x42313656u;  // "B16V"
constexpr uint32_t kTagPoison = 0xDEADBEEFu;

struct ScratchStamp {
    uint32_t tag = 0;
    uintptr_t src_addr = 0;
    int M = 0;
    int K = 0;
    int mode = 0;
    float checksum = 0.0f;
};

float input_checksum(const float* x, int M, int K) {
    double s = 0.0;
    const size_t n = size_t(M) * size_t(K);
    for (size_t i = 0; i < n; i += 17) s += double(x[i]);
    return float(s);
}

float block_sum(const float* x, int row, int block256, int K) {
    double s = 0.0;
    const float* p = x + size_t(row) * size_t(K) + size_t(block256) * 256;
    for (int i = 0; i < 256; ++i) s += double(p[i]);
    return float(s);
}

// Mirrors MuseGlimmerGraph::Bf16x2Scratch (muse_glimmer_graph.hpp:4433-4440):
// `packed` (verify BF16) and `prefill_packed` (INT8 + long-prefill BF16) are
// SEPARATE allocations; `sums` is shared between BF16 verify & BF16 prefill.
struct SimulatedScratch {
    int max_k = 0;
    int verify_rows = 32;
    int prefill_bf16_rows = 256;
    AlignedBuf packed;          // verify BF16 only
    AlignedBuf prefill_packed;  // shared by INT8 and long-prefill BF16
    AlignedBuf sums;            // shared row-block sums [prefill_bf16_rows][max_k/256]
    i8::ScratchUse use;

    explicit SimulatedScratch(int max_k_)
        : max_k(max_k_),
          packed(size_t(2) * size_t(verify_rows) * size_t(max_k_) * sizeof(uint16_t)),
          prefill_packed(i8::prefill_packed_bytes(max_k_)),
          sums(size_t(prefill_bf16_rows) * size_t(max_k_ / 256) * sizeof(float)) {
        poison_all();
    }

    void poison_all() {
        std::memset(packed.u8(), 0xA5, packed.bytes);
        std::memset(prefill_packed.u8(), 0x5A, prefill_packed.bytes);
        const size_t nsums = sums.bytes / sizeof(float);
        for (size_t i = 0; i < nsums; ++i) {
            uint32_t v = kTagPoison;
            std::memcpy(sums.f32() + i, &v, sizeof(float));
        }
    }

    bool buffers_physically_disjoint() const noexcept {
        const uintptr_t p0 = uintptr_t(packed.ptr), p1 = p0 + packed.bytes;
        const uintptr_t q0 = uintptr_t(prefill_packed.ptr), q1 = q0 + prefill_packed.bytes;
        const uintptr_t s0 = uintptr_t(sums.ptr), s1 = s0 + sums.bytes;
        const auto apart = [](uintptr_t a0, uintptr_t a1, uintptr_t b0, uintptr_t b1) {
            return a1 <= b0 || b1 <= a0;
        };
        return apart(p0, p1, q0, q1) && apart(p0, p1, s0, s1) && apart(q0, q1, s0, s1);
    }

    void write_int8(const float* x, int M, int K, i8::Mode mode) {
        ScratchStamp st{kTagInt8, uintptr_t(x), M, K, int(mode), input_checksum(x, M, K)};
        std::memset(prefill_packed.u8(), 0x88, i8::scratch_bytes(M, K, mode));
        std::memcpy(prefill_packed.u8(), &st, sizeof(st));
        // INT8 never updates BF16 `sums`; leave `sums` stale/poisoned to prove
        // BF16 fallback MUST recompute sums as well as prefill_packed bytes.
    }

    bool verify_int8_present(const float* x, int M, int K, i8::Mode mode) const {
        ScratchStamp st{};
        std::memcpy(&st, prefill_packed.u8(), sizeof(st));
        return st.tag == kTagInt8 && st.src_addr == uintptr_t(x) && st.M == M && st.K == K &&
               st.mode == int(mode) && st.checksum == input_checksum(x, M, K);
    }

    void write_bf16_prefill(const float* x, int M, int K) {
        ScratchStamp st{kTagBf16Prefill, uintptr_t(x), M, K, 0, input_checksum(x, M, K)};
        std::memset(prefill_packed.u8(), 0xB1, size_t(2) * size_t(M) * size_t(K) * sizeof(uint16_t));
        std::memcpy(prefill_packed.u8(), &st, sizeof(st));
        const int blocks = K / 256;
        for (int r = 0; r < M; ++r)
            for (int b = 0; b < blocks; ++b)
                sums.f32()[size_t(r) * size_t(blocks) + size_t(b)] = block_sum(x, r, b, K);
    }

    bool verify_bf16_prefill_and_sums(const float* x, int M, int K) const {
        ScratchStamp st{};
        std::memcpy(&st, prefill_packed.u8(), sizeof(st));
        if (st.tag != kTagBf16Prefill || st.src_addr != uintptr_t(x) || st.M != M || st.K != K ||
            st.checksum != input_checksum(x, M, K))
            return false;
        const int blocks = K / 256;
        for (int r = 0; r < M; ++r)
            for (int b = 0; b < blocks; ++b) {
                const float got = sums.f32()[size_t(r) * size_t(blocks) + size_t(b)];
                const float want = block_sum(x, r, b, K);
                if (!std::isfinite(got) || std::fabs(got - want) > 1e-5f) return false;
            }
        return true;
    }

    void write_bf16_verify(const float* x, int M, int K) {
        ScratchStamp st{kTagBf16Verify, uintptr_t(x), M, K, 0, input_checksum(x, M, K)};
        std::memset(packed.u8(), 0xB2, size_t(2) * size_t(M) * size_t(K) * sizeof(uint16_t));
        std::memcpy(packed.u8(), &st, sizeof(st));
        const int blocks = K / 256;
        for (int r = 0; r < M; ++r)
            for (int b = 0; b < blocks; ++b)
                sums.f32()[size_t(r) * size_t(blocks) + size_t(b)] = block_sum(x, r, b, K);
    }

    bool verify_bf16_verify_and_sums(const float* x, int M, int K) const {
        ScratchStamp st{};
        std::memcpy(&st, packed.u8(), sizeof(st));
        if (st.tag != kTagBf16Verify || st.src_addr != uintptr_t(x) || st.M != M || st.K != K ||
            st.checksum != input_checksum(x, M, K))
            return false;
        const int blocks = K / 256;
        for (int r = 0; r < M; ++r)
            for (int b = 0; b < blocks; ++b) {
                const float got = sums.f32()[size_t(r) * size_t(blocks) + size_t(b)];
                const float want = block_sum(x, r, b, K);
                if (!std::isfinite(got) || std::fabs(got - want) > 1e-5f) return false;
            }
        return true;
    }
};

struct Counters {
    int int8_packs = 0;
    int int8_reuses = 0;
    int int8_refusals = 0;
    int bf16_prefill_packs = 0;
    int bf16_prefill_reuses = 0;
    int bf16_verify_packs = 0;
    int bf16_verify_reuses = 0;
    int simt_fallbacks = 0;
};

// Caller-level model matching MuseGlimmerGraph::int8_launch & project (Wave1D
// fix 266cffe7b70b: never clears s.use.int8 on !int8_rows(M) or refusal).
struct TargetCaller {
    SimulatedScratch& s;
    Counters& cnt;
    i8::Mode mode = i8::Mode::p32;
    bool verify_mode = false;
    bool uniform_prefill = true;
    bool int8_enabled = true;
    int min_m = 2;

    bool int8_rows(int M) const noexcept {
        if (!int8_enabled) return false;
        return verify_mode ? (M >= min_m && M <= 32) : (uniform_prefill && M >= 9);
    }

    template <class Launch>
    bool int8_launch(const float* src, int K, int M, bool same_input, Launch&& launch) {
        if (!int8_rows(M)) {
            ++cnt.int8_refusals;
            return false; // Must NOT clear s.use.int8.
        }
        const bool ok = s.use.run_int8({src, M, K, mode}, same_input, [&](bool same) {
            return launch(s.prefill_packed.ptr, s.prefill_packed.bytes, mode, same);
        });
        if (!ok) ++cnt.int8_refusals;
        return ok;
    }

    // Mirrors MuseGlimmerGraph::project for a vnni_packed weight.
    // Returns true if the executed path read valid, non-stale activations+sums.
    bool project_unfused(const uint8_t* w, const float* src, float* dst, int N, int K, int M,
                         bool same_input, bool force_int8_refusal = false, bool allow_bf16 = true) {
        bool valid_read = false;
        if (int8_launch(src, K, M, same_input, [&](void* act, size_t cap, i8::Mode m, bool same) {
                if (force_int8_refusal) return false;
                if (!i8::project_ok(w, src, act, cap, dst, N, K, M, m, same, 0)) return false;
                if (same) {
                    ++cnt.int8_reuses;
                    valid_read = s.verify_int8_present(src, M, K, m);
                } else {
                    ++cnt.int8_packs;
                    s.write_int8(src, M, K, m);
                    valid_read = s.verify_int8_present(src, M, K, m);
                }
                return true;
            })) {
            return valid_read;
        }

        if (allow_bf16 && verify_mode && M <= 32) {
            const bool same = s.use.reuse_bf16(same_input);
            if (same) {
                ++cnt.bf16_verify_reuses;
                return s.verify_bf16_verify_and_sums(src, M, K);
            }
            ++cnt.bf16_verify_packs;
            s.write_bf16_verify(src, M, K);
            return s.verify_bf16_verify_and_sums(src, M, K);
        }

        if (allow_bf16 && !verify_mode && M >= 9) {
            const bool reuse = s.use.reuse_bf16(same_input && uniform_prefill);
            if (reuse) {
                ++cnt.bf16_prefill_reuses;
                return s.verify_bf16_prefill_and_sums(src, M, K);
            }
            ++cnt.bf16_prefill_packs;
            s.write_bf16_prefill(src, M, K);
            return s.verify_bf16_prefill_and_sums(src, M, K);
        }

        // SIMT/no-write fallback (MuseGlimmerGraph::project:4950): reads src directly.
        s.use.int8 = {};
        ++cnt.simt_fallbacks;
        return src != nullptr;
    }
};

// Mirrors MuseDFlashAssistant::mm_shared / mm (muse_glimmer_dflash.hpp:1109-1215).
struct AssistantCaller {
    SimulatedScratch& s;
    Counters& cnt;
    i8::Mode mode = i8::Mode::p32;
    bool verify_mode = false;
    bool int8_enabled = true;

    enum class VnniPath { None, VerifyDpas, PrefillDpas };
    struct SharedInput {
        VnniPath path = VnniPath::None;
        bool int8 = false;
    };

    bool int8_rows(int n) const noexcept {
        if (!int8_enabled) return false;
        return n > 16 ? !verify_mode : (n >= 2);
    }

    bool int8_project(const uint8_t* w, const float* src, float* dst, int N, int K, int n,
                      bool same_input, bool force_refusal, bool& valid_read) {
        if (!int8_rows(n) || K > s.max_k) {
            ++cnt.int8_refusals;
            return false;
        }
        const bool ok = s.use.run_int8({src, n, K, mode}, same_input, [&](bool same) {
            if (force_refusal) return false;
            if (!i8::project_ok(w, src, s.prefill_packed.ptr, s.prefill_packed.bytes, dst, N, K, n, mode, same, 0))
                return false;
            if (same) {
                ++cnt.int8_reuses;
                valid_read = s.verify_int8_present(src, n, K, mode);
            } else {
                ++cnt.int8_packs;
                s.write_int8(src, n, K, mode);
                valid_read = s.verify_int8_present(src, n, K, mode);
            }
            return true;
        });
        if (!ok) ++cnt.int8_refusals;
        return ok;
    }

    bool mm_shared(const uint8_t* w, const float* src, float* dst, int N, int K, int n,
                   SharedInput& last, bool force_int8_refusal = false) {
        bool valid = false;
        if (int8_project(w, src, dst, N, K, n, last.int8, force_int8_refusal, valid)) {
            last = {VnniPath::None, true};
            return valid;
        }
        last.int8 = false;
        const VnniPath path = verify_mode ? VnniPath::VerifyDpas : VnniPath::PrefillDpas;
        const bool share = path == last.path;
        const bool same = s.use.reuse_bf16(share);
        if (path == VnniPath::VerifyDpas) {
            if (same) {
                ++cnt.bf16_verify_reuses;
                valid = s.verify_bf16_verify_and_sums(src, n, K);
            } else {
                ++cnt.bf16_verify_packs;
                s.write_bf16_verify(src, n, K);
                valid = s.verify_bf16_verify_and_sums(src, n, K);
            }
        } else {
            if (same) {
                ++cnt.bf16_prefill_reuses;
                valid = s.verify_bf16_prefill_and_sums(src, n, K);
            } else {
                ++cnt.bf16_prefill_packs;
                s.write_bf16_prefill(src, n, K);
                valid = s.verify_bf16_prefill_and_sums(src, n, K);
            }
        }
        if (last.path == VnniPath::None) last.path = path;
        return valid;
    }
};

void fill_pattern(float* p, size_t n, float scale, float bias) {
    for (size_t i = 0; i < n; ++i) p[i] = scale * float((int(i % 29) - 14)) + bias;
}

void test_caller_forced_refusal_sequence() {
    constexpr int K = 512, N = 64, M = 32;
    SimulatedScratch s(K);
    Counters cnt;
    TargetCaller target{s, cnt, i8::Mode::p32, /*verify_mode=*/false, /*uniform_prefill=*/true, /*int8_enabled=*/true};

    check(s.buffers_physically_disjoint(), "packed, prefill_packed, and sums are physically disjoint");

    AlignedBuf w1(b70::q4k_muse_vnni::packed_bytes(N, K));
    AlignedBuf w2(b70::q4k_muse_vnni::packed_bytes(N, K));
    AlignedBuf w3(b70::q4k_muse_vnni::packed_bytes(N, K));
    AlignedBuf x(size_t(M) * size_t(K) * sizeof(float));
    AlignedBuf y1(size_t(M) * size_t(N) * sizeof(float));
    AlignedBuf y2(size_t(M) * size_t(N) * sizeof(float));
    AlignedBuf y3(size_t(M) * size_t(N) * sizeof(float));
    fill_pattern(x.f32(), size_t(M) * size_t(K), 0.125f, 0.5f);

    // Step 1: First unfused target projection runs INT8 and packs prefill_packed (leaving sums poisoned).
    check(target.project_unfused(w1.u8(), x.f32(), y1.f32(), N, K, M, /*same_input=*/false),
          "step1: initial unfused target INT8 projection succeeds");
    check(cnt.int8_packs == 1 && cnt.int8_reuses == 0 && s.use.int8.x == x.f32(),
          "step1: INT8 packed once and recorded s.use.int8");

    // Step 2: Same input, forced INT8 refusal -> MUST NOT clear s.use.int8 prematurely ->
    // BF16 fallback sees reuse_bf16(true)==false and repacks BOTH prefill_packed bytes AND sums.
    check(target.project_unfused(w2.u8(), x.f32(), y2.f32(), N, K, M, /*same_input=*/true, /*force_int8_refusal=*/true),
          "step2: BF16 fallback after forced INT8 refusal repacks both prefill bytes and sums");
    check(cnt.int8_refusals == 1 && cnt.bf16_prefill_packs == 1 && cnt.bf16_prefill_reuses == 0,
          "step2: refused INT8 once and repacked BF16 prefill once");
    check(s.use.int8.x == nullptr, "step2: BF16 now owns scratch marker");

    // Step 3: Same input, third projection also refuses INT8 (e.g. non-16-aligned N or forced refusal) ->
    // valid third BF16 reuse works with 0 additional repacks.
    check(target.project_unfused(w3.u8(), x.f32(), y3.f32(), N, K, M, /*same_input=*/true, /*force_int8_refusal=*/true),
          "step3: third projection validly reuses BF16 prefill_packed and sums");
    check(cnt.bf16_prefill_packs == 1 && cnt.bf16_prefill_reuses == 1,
          "step3: BF16 prefill reused without redundant repack");

    // Step 4: Same input, next INT8 projection succeeds -> MUST repack INT8 (not reuse BF16 bytes).
    check(target.project_unfused(w1.u8(), x.f32(), y1.f32(), N, K, M, /*same_input=*/true, /*force_int8_refusal=*/false),
          "step4: next INT8 projection after BF16 repacks INT8 freshly");
    check(cnt.int8_packs == 2 && cnt.int8_reuses == 0 && s.use.int8.x == x.f32(),
          "step4: INT8 repacked (not falsely reused)");

    // Step 5: Identical hot-path INT8 projection -> reuses INT8 without unconditional repacking.
    check(target.project_unfused(w2.u8(), x.f32(), y2.f32(), N, K, M, /*same_input=*/true, /*force_int8_refusal=*/false),
          "step5: valid identical INT8 reuse succeeds on accepted hot path");
    check(cnt.int8_packs == 2 && cnt.int8_reuses == 1,
          "step5: hot-path INT8 reused without unconditional repack");

    // Step 6: Real project_ok refusal (unaligned weight pointer +32) also preserves INT8 marker so BF16 repacks.
    check(target.project_unfused(w3.u8() + 32, x.f32(), y3.f32(), N, K, M, /*same_input=*/true, /*force_int8_refusal=*/false),
          "step6: real project_ok alignment refusal forces BF16 repack of prefill bytes and sums");
    check(cnt.bf16_prefill_packs == 2 && cnt.bf16_prefill_reuses == 1,
          "step6: real project_ok refusal triggered BF16 repack");

    // Step 7: !int8_rows(M) refusal after an INT8 success also preserves s.use.int8 so BF16 repacks.
    check(target.project_unfused(w1.u8(), x.f32(), y1.f32(), N, K, M, /*same_input=*/false),
          "step7a: INT8 packs prefill_packed again");
    target.int8_enabled = false; // forces !int8_rows(M) without touching s.use.int8
    check(target.project_unfused(w2.u8(), x.f32(), y2.f32(), N, K, M, /*same_input=*/true),
          "step7b: !int8_rows(M) refusal preserves s.use.int8 and forces BF16 repack");
    check(cnt.bf16_prefill_packs == 3, "step7b: BF16 repacked after !int8_rows refusal");
}

void test_invalidation_and_fused_shapes() {
    constexpr int K = 512, N = 64, M = 32;
    SimulatedScratch s(K);
    Counters cnt;
    TargetCaller target{s, cnt, i8::Mode::p32, false, true, true};

    AlignedBuf w(b70::q4k_muse_vnni::packed_bytes(N, K));
    AlignedBuf w_u(b70::q4k_muse_vnni::packed_bytes(N, K));
    AlignedBuf x1(size_t(M) * size_t(K) * sizeof(float));
    AlignedBuf x2(size_t(M) * size_t(K) * sizeof(float));
    AlignedBuf y(size_t(M) * size_t(N) * sizeof(float));
    AlignedBuf yq(size_t(M) * size_t(N) * sizeof(float));
    AlignedBuf yk(size_t(M) * size_t(N) * sizeof(float));
    AlignedBuf yv(size_t(M) * size_t(N) * sizeof(float));
    AlignedBuf yg(size_t(M) * size_t(N) * sizeof(float));
    fill_pattern(x1.f32(), size_t(M) * size_t(K), 0.25f, 0.1f);
    fill_pattern(x2.f32(), size_t(M) * size_t(K), -0.25f, 0.3f);

    // Pack x1, M=32, K=512, p32.
    check(target.project_unfused(w.u8(), x1.f32(), y.f32(), N, K, M, false), "inv: initial pack");
    // Changed src -> must NOT reuse even with same_input=true.
    check(target.project_unfused(w.u8(), x2.f32(), y.f32(), N, K, M, true), "inv: changed src repacks");
    check(cnt.int8_packs == 2 && cnt.int8_reuses == 0, "inv: changed src did not reuse");
    // Changed M -> must NOT reuse.
    check(target.project_unfused(w.u8(), x2.f32(), y.f32(), N, K, 16, true), "inv: changed M repacks");
    check(cnt.int8_packs == 3 && cnt.int8_reuses == 0, "inv: changed M did not reuse");
    // Changed K -> must NOT reuse.
    check(target.project_unfused(w.u8(), x2.f32(), y.f32(), N, 256, 16, true), "inv: changed K repacks");
    check(cnt.int8_packs == 4 && cnt.int8_reuses == 0, "inv: changed K did not reuse");
    // Changed Mode (p32 -> p256) -> must NOT reuse.
    target.mode = i8::Mode::p256;
    check(target.project_unfused(w.u8(), x2.f32(), y.f32(), N, 256, 16, true), "inv: changed mode repacks");
    check(cnt.int8_packs == 5 && cnt.int8_reuses == 0, "inv: changed mode did not reuse");

    // Q/K/V/gate (project4_ok) + gate/up (gate_up_ok) with refusal preserving INT8 marker.
    const uint8_t* const w4[4] = {w.u8(), w.u8(), w.u8(), w.u8()};
    float* const y4[4] = {yq.f32(), yk.f32(), yv.f32(), yg.f32()};
    const int n4[4] = {N, N, N, N};
    check(i8::project4_ok(w4, x1.f32(), s.prefill_packed.ptr, s.prefill_packed.bytes, y4, n4, K, M, i8::Mode::p32, false, 0),
          "project4_ok accepts valid Q/K/V/gate");
    // Refusal via overlapping y4[0]==y4[1] leaves s.use.int8 intact.
    float* const y4_bad[4] = {yq.f32(), yq.f32(), yv.f32(), yg.f32()};
    bool ran4 = target.int8_launch(x1.f32(), K, M, true, [&](void* act, size_t cap, i8::Mode m, bool same) {
        return i8::project4_ok(w4, x1.f32(), act, cap, y4_bad, n4, K, M, m, same, 0);
    });
    check(!ran4 && s.use.int8.x == x2.f32(), "project4_ok refusal leaves prior s.use.int8 intact");

    check(i8::gate_up_ok(w.u8(), w_u.u8(), x1.f32(), s.prefill_packed.ptr, s.prefill_packed.bytes, y.f32(),
                         N, K, M, i8::Mode::p32, false, 0),
          "gate_up_ok accepts valid gate/up");
    bool ran_gu = target.int8_launch(x1.f32(), K, M, true, [&](void* act, size_t cap, i8::Mode m, bool same) {
        return i8::gate_up_ok(w.u8(), w_u.u8() + 32, x1.f32(), act, cap, y.f32(), N, K, M, m, same, 0);
    });
    check(!ran_gu && s.use.int8.x == x2.f32(), "gate_up_ok refusal leaves prior s.use.int8 intact");

    // SIMT/no-write fallback clears s.use.int8 after refusal when BF16 is unavailable.
    check(target.project_unfused(w.u8(), x1.f32(), y.f32(), N, K, M, false, /*force_int8_refusal=*/true, /*allow_bf16=*/false),
          "SIMT fallback succeeds without corrupting input");
    check(cnt.simt_fallbacks == 1 && s.use.int8.x == nullptr, "SIMT fallback recorded and cleared stale INT8 marker");
}

void test_verify_bf16_packed_and_target_to_assistant_handoff() {
    constexpr int K = 512, N = 64, M_verify = 16, M_prefill = 32;
    SimulatedScratch s(K);
    Counters cnt;
    TargetCaller target{s, cnt, i8::Mode::p32, /*verify_mode=*/true, true, true};
    AssistantCaller assistant{s, cnt, i8::Mode::p32, /*verify_mode=*/false, true};

    AlignedBuf w(b70::q4k_muse_vnni::packed_bytes(N, K));
    AlignedBuf x_t(size_t(M_prefill) * size_t(K) * sizeof(float));
    AlignedBuf x_a(size_t(M_prefill) * size_t(K) * sizeof(float));
    AlignedBuf y(size_t(M_prefill) * size_t(N) * sizeof(float));
    fill_pattern(x_t.f32(), size_t(M_prefill) * size_t(K), 0.2f, -0.1f);
    fill_pattern(x_a.f32(), size_t(M_prefill) * size_t(K), 0.3f, 0.7f);

    // 1. Verify-BF16 uses `packed` (separate from `prefill_packed`) + shared `sums`.
    //    Target runs INT8 verify -> writes prefill_packed (sums still poisoned).
    check(target.project_unfused(w.u8(), x_t.f32(), y.f32(), N, K, M_verify, false),
          "verify: initial INT8 packs prefill_packed");
    // Forced refusal -> verify-BF16 fallback MUST repack both `packed` AND `sums` (reuse_bf16(true)==false).
    check(target.project_unfused(w.u8(), x_t.f32(), y.f32(), N, K, M_verify, true, /*force_int8_refusal=*/true),
          "verify: BF16 fallback after INT8 repacks separate packed + shared sums");
    check(cnt.bf16_verify_packs == 1 && cnt.bf16_verify_reuses == 0,
          "verify: packed and sums freshly written");
    // Prove prefill_packed still holds INT8 bytes (buffers do NOT physically alias).
    check(s.verify_int8_present(x_t.f32(), M_verify, K, i8::Mode::p32),
          "verify: writing verify `packed` did not alias or overwrite `prefill_packed`");
    // Second verify-BF16 call reuses `packed` and `sums`.
    check(target.project_unfused(w.u8(), x_t.f32(), y.f32(), N, K, M_verify, true, /*force_int8_refusal=*/true),
          "verify: subsequent verify-BF16 reuses packed and sums");
    check(cnt.bf16_verify_packs == 1 && cnt.bf16_verify_reuses == 1,
          "verify: valid second verify-BF16 reuse");

    // 2. Target -> Assistant handoff on shared Bf16x2Scratch.
    //    Target switches to prefill INT8 and leaves INT8 bytes in prefill_packed + s.use.int8 set.
    target.verify_mode = false;
    s.poison_all();
    check(target.project_unfused(w.u8(), x_t.f32(), y.f32(), N, K, M_prefill, false),
          "handoff: target leaves INT8 in prefill_packed");
    check(s.use.int8.x == x_t.f32(), "handoff: target marker active");

    // Assistant starts a fresh layer/commit (SharedInput{}) and hits a forced INT8 refusal on x_a.
    // Even if an assistant caller passed same_input=true, reuse_bf16 must still return false
    // because target left s.use.int8 non-null; assistant repacks both prefill_packed and sums!
    AssistantCaller::SharedInput last{};
    check(assistant.mm_shared(w.u8(), x_a.f32(), y.f32(), N, K, M_prefill, last, /*force_int8_refusal=*/true),
          "handoff: assistant BF16 fallback after target INT8 repacks prefill_packed and sums");
    check(cnt.bf16_prefill_packs == 1 && cnt.bf16_prefill_reuses == 0 && last.path == AssistantCaller::VnniPath::PrefillDpas,
          "handoff: assistant repacked BF16 prefill + sums on first projection");
    // Second assistant projection on same x_a with forced INT8 refusal validly reuses assistant's BF16 pack.
    check(assistant.mm_shared(w.u8(), x_a.f32(), y.f32(), N, K, M_prefill, last, /*force_int8_refusal=*/true),
          "handoff: assistant reuses its own BF16 prefill + sums");
    check(cnt.bf16_prefill_packs == 1 && cnt.bf16_prefill_reuses == 1,
          "handoff: assistant BF16 reuse counted");
    // Third assistant projection succeeds on INT8 -> repacks INT8 cleanly; fourth reuses INT8.
    check(assistant.mm_shared(w.u8(), x_a.f32(), y.f32(), N, K, M_prefill, last, /*force_int8_refusal=*/false),
          "handoff: assistant transitions BF16 -> INT8 with fresh quant");
    check(assistant.mm_shared(w.u8(), x_a.f32(), y.f32(), N, K, M_prefill, last, /*force_int8_refusal=*/false),
          "handoff: assistant reuses its own INT8 pack");
    check(s.use.int8.x == x_a.f32(), "handoff: assistant owns INT8 marker");

    // Hand back to target with target's x_t and forced INT8 refusal -> target MUST repack BF16 + sums.
    check(target.project_unfused(w.u8(), x_t.f32(), y.f32(), N, K, M_prefill, true, /*force_int8_refusal=*/true),
          "handoff back: target BF16 fallback after assistant INT8 repacks prefill_packed and sums");
    check(cnt.bf16_prefill_packs == 2, "handoff back: target repacked BF16 prefill + sums");
}

} // namespace

int main() {
    test_caller_forced_refusal_sequence();
    test_invalidation_and_fused_shapes();
    test_verify_bf16_packed_and_target_to_assistant_handoff();
    std::printf("CPU_MUSE_1B_SCRATCH_REFUSAL %s checks=%d failures=%d\n",
                g_failures ? "FAIL" : "PASS", g_checks, g_failures);
    return g_failures ? 1 : 0;
}
