// Standalone SYCL GPU parity test for Gemma4 wide MTP attention
// (launch_gemma4_mtp_wide_attn / Gemma4MtpWideAttnKernel) against single-slot
// Gemma4Mtp::draft()'s exact attention route:
//   - wrapped SWA ring rows: launch_gqa_attn_ring_auto<Q8, false> (pos0 = P - 1)
//   - unwrapped linear cells: launch_gqa_attn_impl<Q8> (M = 1, pos0 = kv_pos0),
//     which takes split-K from 128 active keys and striped GQA below 128 keys.
//
// Decoupled include style (as in /tmp/wide_attn/t.cpp): includes "gemma4_mtp.hpp"
// only, never the gemma4_graph.hpp umbrella header. Build this one TU with
// per_kernel device split so ocloc links only the kernels this test references:
//
//   cd arcane
//   icpx -fsycl -O2 -std=c++20 -fp-model=precise -ffp-contract=off \
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option \
//     -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel \
//     -Isrc/models -Iinclude -Iinclude/runtime -Iinclude/loaders \
//     $(for d in dpas moe attention ssm norm_hc quant sampling; do \
//         printf -- "-Iinclude/kernels/%s " "$d"; done) \
//     tests/test_gemma4_wide_mtp_gpu.cpp -o /tmp/test_gemma4_wide_mtp_gpu
//   ZE_AFFINITY_MASK=0 /tmp/test_gemma4_wide_mtp_gpu
//
// Success prints "GEMMA4_WIDE_MTP_GPU_PASS cases=<N>" and exits 0; any non-finite
// output, non-zero bit diff, reference non-finite value, or guard-band overwrite
// exits 1 with bit_diffs / max_abs / nan_count diagnostics.

#include "gemma4_mtp.hpp"

#ifndef SYCL_LANGUAGE_VERSION

#include <cstdio>
int main() {
    std::printf("SKIPPED: test_gemma4_wide_mtp_gpu.cpp requires a SYCL compiler (-fsycl)\n");
    return 0;
}

#else

#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace b70;  // kernel_plan::, gemma4_ring::native::, launch_gqa_attn_impl, etc.

// Locked kernel geometry (WG 128, SG 16, default HD 256).
static_assert(b70::Gemma4MtpWideAttnKernel<false, false>::SG == 16);
static_assert(b70::Gemma4MtpWideAttnKernel<false, true>::WG == 128);
static_assert(b70::Gemma4MtpWideAttnKernel<true, true, 512>::WG == 128);
static_assert(sizeof(b70::Gemma4MtpWideAttnKernel<true, false>) ==
              sizeof(b70::Gemma4MtpWideAttnKernel<true, false, 256>));  // default HD == 256

constexpr int kSwaRingCap = 1280;        // swa_ring_cap (W + 256)
constexpr int kSwaWindow = 1024;         // target config swa_window
constexpr int kSwaWin = kSwaWindow - 1;  // draft()/draft_wide() pass win = swa_window - 1
constexpr int kLinearCap = 4096;         // linear slot context rows (>= max P = 4095)
constexpr int kBaseSlots = 16;           // physical slots allocated by ordinary run_group fixtures
constexpr int kMaxSlots = 64;            // max slot ID space (B = 64 fixtures use all 64 slots)
constexpr int kMaxBatch = 64;            // max B supported by run_batch and its trailing guard band
constexpr float kScale = 1.0f;           // draft()/draft_wide() attention scale
constexpr uint32_t kGuardWord = 0xffffffffu;  // pre-fill byte pattern 0xff in d_out (NaN)

const std::array<int, 9> kRequiredP = {1, 32, 127, 128, 1023, 1024, 1279, 1280, 4095};
const std::array<int, 5> kBValues = {1, 2, 4, 8, 12};
// Non-contiguous slot IDs; first 16 are a permutation of 0..15 (B = 4 rotation 0 is {3, 0, 7, 11}),
// all 64 form a non-contiguous permutation of 0..63 ((b * 17 + 13) % 64 tail).
const std::array<int, kMaxSlots> kNonContigSlots = {
    3, 0, 7, 11, 5, 13, 2, 9,
    1, 14, 6, 12, 4, 15, 8, 10,
    23, 36, 49, 62, 27, 40, 53, 18,
    31, 44, 57, 22, 35, 48, 61, 26,
    39, 52, 17, 30, 43, 56, 21, 34,
    47, 60, 25, 38, 51, 16, 29, 42,
    55, 20, 33, 46, 59, 24, 37, 50,
    63, 28, 41, 54, 19, 32, 45, 58
};

enum class Poison { Clean = 0, Nan = 1, Inf = 2 };

const char* poison_name(Poison p) {
    switch (p) {
        case Poison::Clean: return "clean";
        case Poison::Nan: return "nan";
        default: return "inf";
    }
}

sycl::half half_bits(uint16_t u) {
    sycl::half h{};
    std::memcpy(&h, &u, sizeof(h));
    return h;
}

template <class T>
struct DevAlloc {
    T* p = nullptr;
    sycl::queue* q = nullptr;

    DevAlloc(sycl::queue& queue, size_t count) : q(&queue) {
        p = sycl::malloc_device<T>(count, queue);
        if (!p) throw std::runtime_error("sycl::malloc_device failed");
    }
    DevAlloc(const DevAlloc&) = delete;
    DevAlloc& operator=(const DevAlloc&) = delete;
    ~DevAlloc() {
        if (p) {
            try {
                q->wait();
                sycl::free(p, q->get_context());
            } catch (...) {
            }
        }
    }
    T* get() const { return p; }
};

struct Stats {
    long cases = 0;          // wide batch launches verified
    long row_checks = 0;     // per-row draft() comparisons
    long splitk_rows = 0;    // rows on split-K route
    long striped_rows = 0;   // rows on striped linear route
    long ring_rows = 0;      // rows on wrapped ring_auto route
    long bit_diffs = 0;
    double max_abs = 0.0;
    long nan_count = 0;
    long inf_count = 0;
    long ref_nonfinite = 0;
    long guard_diffs = 0;
    long bad_cases = 0;
    long target_wrap_splitk_rows = 0;  // wrapped rows verified via wide split-K vs linearized serial split-K
    long target_serial_cases = 0;      // target serial parity batches
    long b64_cases = 0;                // B = 64 batches verified
    long active_nan_rows = 0;          // active-NaN target rows compared
    long active_nan_elems = 0;         // matching NaN elements in active-NaN rows
};

Stats g_stats;

// KV planes for one (Q8, HD, ring) configuration, with clean PRNG master data on
// host and poison overlays outside each slot's live logical window. Clean master
// rows outside every batch's staged prefix [0, P + 64) are never overwritten on
// device, so device KV state is deterministic regardless of batch order.
template <bool Q8>
struct KvFixture {
    sycl::queue& q;
    int hd, kvh, kvd, kv_blk, cap;
    bool ring;

    DevAlloc<int8_t> k8, v8;
    DevAlloc<sycl::half> ksc, vsc, k16, v16;

    std::shared_ptr<std::vector<int8_t>> clean_k8, clean_v8;
    std::shared_ptr<std::vector<sycl::half>> clean_ks, clean_vs;
    std::shared_ptr<std::vector<sycl::half>> clean_k16, clean_v16;
    std::vector<int> dirty_rows;
    int num_slots;

    KvFixture(sycl::queue& queue, int head_dim, int kv_heads, int slot_cap, bool is_ring, uint32_t seed,
              int slots_alloc = kBaseSlots)
        : q(queue),
          hd(head_dim),
          kvh(kv_heads),
          kvd(kv_heads * head_dim),
          kv_blk(kv_heads * head_dim / 32),
          cap(slot_cap),
          ring(is_ring),
          k8(queue, Q8 ? size_t(slots_alloc) * size_t(cap) * size_t(kvd) : size_t{1}),
          v8(queue, Q8 ? size_t(slots_alloc) * size_t(cap) * size_t(kvd) : size_t{1}),
          ksc(queue, Q8 ? size_t(slots_alloc) * size_t(cap) * size_t(kv_blk) : size_t{1}),
          vsc(queue, Q8 ? size_t(slots_alloc) * size_t(cap) * size_t(kv_blk) : size_t{1}),
          k16(queue, Q8 ? size_t{1} : size_t(slots_alloc) * size_t(cap) * size_t(kvd)),
          v16(queue, Q8 ? size_t{1} : size_t(slots_alloc) * size_t(cap) * size_t(kvd)),
          dirty_rows(static_cast<size_t>(slots_alloc), 0),
          num_slots(slots_alloc) {
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.55f);
        std::uniform_int_distribution<int> qi(-100, 100);
        std::uniform_real_distribution<float> su(0.003f, 0.011f);
        const size_t total_elems = size_t(slots_alloc) * size_t(cap) * size_t(kvd);
        if constexpr (Q8) {
            clean_k8 = std::make_shared<std::vector<int8_t>>(total_elems);
            clean_v8 = std::make_shared<std::vector<int8_t>>(total_elems);
            clean_ks = std::make_shared<std::vector<sycl::half>>(total_elems / 32);
            clean_vs = std::make_shared<std::vector<sycl::half>>(total_elems / 32);
            for (size_t i = 0; i < total_elems; ++i) {
                (*clean_k8)[i] = static_cast<int8_t>(qi(rng));
                (*clean_v8)[i] = static_cast<int8_t>(qi(rng));
            }
            for (size_t i = 0; i < total_elems / 32; ++i) {
                (*clean_ks)[i] = sycl::half(su(rng));
                (*clean_vs)[i] = sycl::half(su(rng));
            }
            WideHostDmaGuard<std::vector<int8_t>> gk8(q, clean_k8, b70::dma::kAnyHostContextId),
                gv8(q, clean_v8, b70::dma::kAnyHostContextId);
            WideHostDmaGuard<std::vector<sycl::half>> gks(q, clean_ks, b70::dma::kAnyHostContextId),
                gvs(q, clean_vs, b70::dma::kAnyHostContextId);
            q.memcpy(k8.get(), clean_k8->data(), clean_k8->size() * sizeof(int8_t));
            q.memcpy(v8.get(), clean_v8->data(), clean_v8->size() * sizeof(int8_t));
            q.memcpy(ksc.get(), clean_ks->data(), clean_ks->size() * sizeof(sycl::half));
            q.memcpy(vsc.get(), clean_vs->data(), clean_vs->size() * sizeof(sycl::half));
            q.wait_and_throw();
            gk8.done(); gv8.done(); gks.done(); gvs.done();
        } else {
            clean_k16 = std::make_shared<std::vector<sycl::half>>(total_elems);
            clean_v16 = std::make_shared<std::vector<sycl::half>>(total_elems);
            for (size_t i = 0; i < total_elems; ++i) {
                (*clean_k16)[i] = sycl::half(nd(rng));
                (*clean_v16)[i] = sycl::half(nd(rng));
            }
            WideHostDmaGuard<std::vector<sycl::half>> gk16(q, clean_k16, b70::dma::kAnyHostContextId),
                gv16(q, clean_v16, b70::dma::kAnyHostContextId);
            q.memcpy(k16.get(), clean_k16->data(), clean_k16->size() * sizeof(sycl::half));
            q.memcpy(v16.get(), clean_v16->data(), clean_v16->size() * sizeof(sycl::half));
            q.wait_and_throw();
            gk16.done(); gv16.done();
        }
    }

    Gemma4MtpWideKvView view() const {
        Gemma4MtpWideKvView v{};
        v.kv.n_kv_heads = kvh;
        v.kv.head_dim = hd;
        v.kv.is_swa = ring;
        v.slot_kv_cap = cap;
        if constexpr (Q8) {
            v.kv.k_q8 = k8.get();
            v.kv.v_q8 = v8.get();
            v.kv.k_sc = ksc.get();
            v.kv.v_sc = vsc.get();
        } else {
            v.kv.k_f16 = k16.get();
            v.kv.v_f16 = v16.get();
        }
        return v;
    }

    // Upload physical rows [0, min(cap, P + 64)) of slot s rebuilt from clean master,
    // with poison in every row whose logical cell is outside [lo, P). Live logical
    // cell t sits at physical row (ring ? t % cap : t).
    void stage_slot(int s, int P, int window, Poison mode) {
        if (mode == Poison::Clean && dirty_rows[static_cast<size_t>(s)] == 0) return;
        const int prefix_rows = (mode == Poison::Clean) ? dirty_rows[static_cast<size_t>(s)]
                                                        : std::min(cap, P + 64);
        const int lo = window > 0 ? std::max(0, P - window) : 0;
        std::vector<uint8_t> live(static_cast<size_t>(cap), 0);
        if (mode == Poison::Clean) {
            std::fill(live.begin(), live.begin() + prefix_rows, uint8_t{1});
        } else {
            for (int t = lo; t < P; ++t) live[static_cast<size_t>(ring ? (t % cap) : t)] = 1;
        }

        const size_t slot_row0 = size_t(s) * size_t(cap);
        if constexpr (Q8) {
            auto wk = std::make_shared<std::vector<int8_t>>(size_t(prefix_rows) * size_t(kvd));
            auto wv = std::make_shared<std::vector<int8_t>>(size_t(prefix_rows) * size_t(kvd));
            auto wks = std::make_shared<std::vector<sycl::half>>(size_t(prefix_rows) * size_t(kv_blk));
            auto wvs = std::make_shared<std::vector<sycl::half>>(size_t(prefix_rows) * size_t(kv_blk));
            std::memcpy(wk->data(), clean_k8->data() + slot_row0 * kvd, wk->size() * sizeof(int8_t));
            std::memcpy(wv->data(), clean_v8->data() + slot_row0 * kvd, wv->size() * sizeof(int8_t));
            std::memcpy(wks->data(), clean_ks->data() + slot_row0 * kv_blk, wks->size() * sizeof(sycl::half));
            std::memcpy(wvs->data(), clean_vs->data() + slot_row0 * kv_blk, wvs->size() * sizeof(sycl::half));
            if (mode != Poison::Clean) {
                const sycl::half nan_sc = half_bits(uint16_t{0x7e00});
                const sycl::half pos_inf_sc = half_bits(uint16_t{0x7c00});
                const sycl::half neg_inf_sc = half_bits(uint16_t{0xfc00});
                for (int r = 0; r < prefix_rows; ++r) {
                    if (live[static_cast<size_t>(r)]) continue;
                    std::fill(wk->begin() + size_t(r) * kvd, wk->begin() + size_t(r + 1) * kvd, int8_t{85});
                    std::fill(wv->begin() + size_t(r) * kvd, wv->begin() + size_t(r + 1) * kvd, int8_t{-85});
                    for (int b = 0; b < kv_blk; ++b) {
                        const size_t si = size_t(r) * size_t(kv_blk) + size_t(b);
                        (*wks)[si] = (mode == Poison::Nan) ? nan_sc : ((r & 1) ? pos_inf_sc : neg_inf_sc);
                        (*wvs)[si] = (mode == Poison::Nan) ? nan_sc : ((r & 1) ? neg_inf_sc : pos_inf_sc);
                    }
                }
            }
            WideHostDmaGuard<std::vector<int8_t>> gwk(q, wk, b70::dma::kAnyHostContextId),
                gwv(q, wv, b70::dma::kAnyHostContextId);
            WideHostDmaGuard<std::vector<sycl::half>> gwks(q, wks, b70::dma::kAnyHostContextId),
                gwvs(q, wvs, b70::dma::kAnyHostContextId);
            q.memcpy(k8.get() + slot_row0 * kvd, wk->data(), wk->size() * sizeof(int8_t));
            q.memcpy(v8.get() + slot_row0 * kvd, wv->data(), wv->size() * sizeof(int8_t));
            q.memcpy(ksc.get() + slot_row0 * kv_blk, wks->data(), wks->size() * sizeof(sycl::half));
            q.memcpy(vsc.get() + slot_row0 * kv_blk, wvs->data(), wvs->size() * sizeof(sycl::half));
            q.wait_and_throw();
            gwk.done(); gwv.done(); gwks.done(); gwvs.done();
        } else {
            const size_t row_elems = size_t(kvd);
            auto wk = std::make_shared<std::vector<sycl::half>>(size_t(prefix_rows) * row_elems);
            auto wv = std::make_shared<std::vector<sycl::half>>(size_t(prefix_rows) * row_elems);
            std::memcpy(wk->data(), clean_k16->data() + slot_row0 * kvd, wk->size() * sizeof(sycl::half));
            std::memcpy(wv->data(), clean_v16->data() + slot_row0 * kvd, wv->size() * sizeof(sycl::half));
            if (mode != Poison::Clean) {
                const sycl::half nan_h = half_bits(uint16_t{0x7e00});
                const sycl::half pos_inf = half_bits(uint16_t{0x7c00});
                const sycl::half neg_inf = half_bits(uint16_t{0xfc00});
                for (int r = 0; r < prefix_rows; ++r) {
                    if (live[static_cast<size_t>(r)]) continue;
                    const size_t b0 = size_t(r) * row_elems, b1 = size_t(r + 1) * row_elems;
                    if (mode == Poison::Nan) {
                        std::fill(wk->begin() + b0, wk->begin() + b1, nan_h);
                        std::fill(wv->begin() + b0, wv->begin() + b1, nan_h);
                    } else {
                        for (size_t j = b0; j < b1; ++j) {
                            (*wk)[j] = ((j & 7) < 4) ? pos_inf : neg_inf;
                            (*wv)[j] = ((j & 3) < 2) ? neg_inf : pos_inf;
                        }
                    }
                }
            }
            WideHostDmaGuard<std::vector<sycl::half>> gwk(q, wk, b70::dma::kAnyHostContextId),
                gwv(q, wv, b70::dma::kAnyHostContextId);
            q.memcpy(k16.get() + slot_row0 * kvd, wk->data(), wk->size() * sizeof(sycl::half));
            q.memcpy(v16.get() + slot_row0 * kvd, wv->data(), wv->size() * sizeof(sycl::half));
            q.wait_and_throw();
            gwk.done(); gwv.done();
        }
        if (mode == Poison::Clean) dirty_rows[static_cast<size_t>(s)] = 0;
        else dirty_rows[static_cast<size_t>(s)] = std::max(dirty_rows[static_cast<size_t>(s)], prefix_rows);
    }

    // Overwrite (nan_active == true) or restore (false) ONE physical KV row from clean master.
    // dirty_rows is untouched: restoring writes back the exact clean master bytes.
    void write_live_row_override(int s, int phys_row, bool nan_active) {
        if (phys_row < 0 || phys_row >= cap) throw std::runtime_error("bad override row");
        const size_t slot_row0 = size_t(s) * size_t(cap);
        if constexpr (Q8) {
            auto wk = std::make_shared<std::vector<int8_t>>(clean_k8->begin() + (slot_row0 + size_t(phys_row)) * kvd,
                                                           clean_k8->begin() + (slot_row0 + size_t(phys_row) + 1) * kvd);
            auto wv = std::make_shared<std::vector<int8_t>>(clean_v8->begin() + (slot_row0 + size_t(phys_row)) * kvd,
                                                           clean_v8->begin() + (slot_row0 + size_t(phys_row) + 1) * kvd);
            auto wks = std::make_shared<std::vector<sycl::half>>(clean_ks->begin() + (slot_row0 + size_t(phys_row)) * kv_blk,
                                                                clean_ks->begin() + (slot_row0 + size_t(phys_row) + 1) * kv_blk);
            auto wvs = std::make_shared<std::vector<sycl::half>>(clean_vs->begin() + (slot_row0 + size_t(phys_row)) * kv_blk,
                                                                clean_vs->begin() + (slot_row0 + size_t(phys_row) + 1) * kv_blk);
            if (nan_active) {
                const sycl::half nan_h = half_bits(uint16_t{0x7e00});
                std::fill(wk->begin(), wk->end(), int8_t{64});
                std::fill(wv->begin(), wv->end(), int8_t{32});
                std::fill(wks->begin(), wks->end(), nan_h);
                std::fill(wvs->begin(), wvs->end(), nan_h);
            }
            WideHostDmaGuard<std::vector<int8_t>> gwk(q, wk, b70::dma::kAnyHostContextId),
                gwv(q, wv, b70::dma::kAnyHostContextId);
            WideHostDmaGuard<std::vector<sycl::half>> gwks(q, wks, b70::dma::kAnyHostContextId),
                gwvs(q, wvs, b70::dma::kAnyHostContextId);
            q.memcpy(k8.get() + (slot_row0 + size_t(phys_row)) * kvd, wk->data(), wk->size() * sizeof(int8_t));
            q.memcpy(v8.get() + (slot_row0 + size_t(phys_row)) * kvd, wv->data(), wv->size() * sizeof(int8_t));
            q.memcpy(ksc.get() + (slot_row0 + size_t(phys_row)) * kv_blk, wks->data(), wks->size() * sizeof(sycl::half));
            q.memcpy(vsc.get() + (slot_row0 + size_t(phys_row)) * kv_blk, wvs->data(), wvs->size() * sizeof(sycl::half));
            q.wait_and_throw();
            gwk.done(); gwv.done(); gwks.done(); gwvs.done();
        } else {
            auto wk = std::make_shared<std::vector<sycl::half>>(clean_k16->begin() + (slot_row0 + size_t(phys_row)) * kvd,
                                                               clean_k16->begin() + (slot_row0 + size_t(phys_row) + 1) * kvd);
            auto wv = std::make_shared<std::vector<sycl::half>>(clean_v16->begin() + (slot_row0 + size_t(phys_row)) * kvd,
                                                               clean_v16->begin() + (slot_row0 + size_t(phys_row) + 1) * kvd);
            if (nan_active) {
                const sycl::half nan_h = half_bits(uint16_t{0x7e00});
                std::fill(wk->begin(), wk->end(), nan_h);
                std::fill(wv->begin(), wv->end(), nan_h);
            }
            WideHostDmaGuard<std::vector<sycl::half>> gwk(q, wk, b70::dma::kAnyHostContextId),
                gwv(q, wv, b70::dma::kAnyHostContextId);
            q.memcpy(k16.get() + (slot_row0 + size_t(phys_row)) * kvd, wk->data(), wk->size() * sizeof(sycl::half));
            q.memcpy(v16.get() + (slot_row0 + size_t(phys_row)) * kvd, wv->data(), wv->size() * sizeof(sycl::half));
            q.wait_and_throw();
            gwk.done(); gwv.done();
        }
    }
};

template <bool Q8>
class Runner {
public:
    sycl::queue& q;
    int hd, h, kvh, qd;
    bool splitk_default;
    GqaSplitKWorkspace ws;
    DevAlloc<sycl::half> lk16, lv16, lksc, lvsc;
    DevAlloc<int8_t> lk8, lv8;

    Runner(sycl::queue& queue, int head_dim, int heads, int kv_heads)
        : q(queue),
          hd(head_dim),
          h(heads),
          kvh(kv_heads),
          qd(heads * head_dim),
          splitk_default(kernel_plan::ops_dispatch_plan<Q8>().splitk),
          lk16(queue, Q8 ? size_t{1} : size_t(kSwaRingCap) * size_t(kvh) * size_t(hd)),
          lv16(queue, Q8 ? size_t{1} : size_t(kSwaRingCap) * size_t(kvh) * size_t(hd)),
          lksc(queue, Q8 ? size_t(kSwaRingCap) * size_t(kvh) * size_t(hd / 32) : size_t{1}),
          lvsc(queue, Q8 ? size_t(kSwaRingCap) * size_t(kvh) * size_t(hd / 32) : size_t{1}),
          lk8(queue, Q8 ? size_t(kSwaRingCap) * size_t(kvh) * size_t(hd) : size_t{1}),
          lv8(queue, Q8 ? size_t(kSwaRingCap) * size_t(kvh) * size_t(hd) : size_t{1}) {
        const size_t split_floats = b70::gqa_splitk_workspace_floats(1, 8192, h, hd, 0);
        if (!ws.reserve(q, split_floats) || ws.capacity_floats() < split_floats)
            throw std::runtime_error("GqaSplitKWorkspace reserve failed");
    }

    // Target serial decode M = 1 attention on wrapped (or unwrapped) SWA ring rows:
    // linearize live [lo, lo + len) into linear K/V and call launch_gqa_attn_impl<Q8>
    // at kv_pos0 = P - 1 - lo, exactly as Gemma4Graph serial run_layers does.
    void target_attention_row(const KvFixture<Q8>& f, const float* d_q, float* d_ref, int row,
                              int slot, int P, int window, const OpsDispatchPlan& plan) {
        const size_t o = size_t(slot) * size_t(f.cap);
        const size_t row_floats = size_t(row) * size_t(qd);
        const auto live = gemma4_ring::native::read_span(P - 1, 1, window, f.cap);
        if (!live.ok || live.len < 1 || live.len > f.cap)
            throw std::runtime_error("target serial: live span does not fit cap");
        const int kv_pos0 = P - 1 - live.lo;  // == live.len - 1
        if (live.len != P - live.lo ||
            live.lo + std::max(0, kv_pos0 + 1 - window) != std::max(0, P - window))
            throw std::runtime_error("target serial: linearized window mismatch");
        if constexpr (Q8) {
            gemma4_ring::native::launch_linearize_ring_q8(
                q, f.k8.get() + o * f.kvd, f.ksc.get() + o * f.kv_blk,
                f.v8.get() + o * f.kvd, f.vsc.get() + o * f.kv_blk,
                lk8.get(), lksc.get(), lv8.get(), lvsc.get(), live.lo, live.len, f.cap, f.kvd);
            launch_gqa_attn_impl<Q8>(q, d_q + row_floats, nullptr, nullptr, lk8.get(), lksc.get(),
                                     lv8.get(), lvsc.get(), d_ref + row_floats, 1, kv_pos0, h, kvh, hd,
                                     kScale, window, nullptr, 0, &ws, plan);
        } else {
            gemma4_ring::native::launch_linearize_ring_f16(
                q, f.k16.get() + o * f.kvd, f.v16.get() + o * f.kvd, lk16.get(), lv16.get(),
                live.lo, live.len, f.cap, f.kvd);
            launch_gqa_attn_impl<Q8>(q, d_q + row_floats, lk16.get(), lv16.get(), nullptr, nullptr,
                                     nullptr, nullptr, d_ref + row_floats, 1, kv_pos0, h, kvh, hd,
                                     kScale, window, nullptr, 0, &ws, plan);
        }
    }

    // Exact draft() attention call for one slot's KV slice and position P.
    void draft_attention_row(const KvFixture<Q8>& f, const float* d_q, float* d_ref, int row,
                             int slot, int P, int window, const OpsDispatchPlan& plan,
                             bool& on_ring_out) {
        const size_t o = size_t(slot) * size_t(f.cap);
        const sycl::half *kf = nullptr, *vf = nullptr, *ks = nullptr, *vs = nullptr;
        const int8_t *kq = nullptr, *vq = nullptr;
        if constexpr (Q8) {
            kq = f.k8.get() + o * f.kvd;
            vq = f.v8.get() + o * f.kvd;
            ks = f.ksc.get() + o * f.kv_blk;
            vs = f.vsc.get() + o * f.kv_blk;
        } else {
            kf = f.k16.get() + o * f.kvd;
            vf = f.v16.get() + o * f.kvd;
        }
        const size_t row_floats = size_t(row) * size_t(qd);
        const int pos0 = P - 1;
        int kv_pos0 = pos0;
        bool on_ring = false;
        if (f.ring) {
            const auto live = gemma4_ring::native::read_span(pos0, 1, window, f.cap);
            if (!live.ok) throw std::runtime_error("test fixture: SWA ring span does not fit cap");
            on_ring = live.wraps;
            kv_pos0 = live.direct_pos0;
        }
        on_ring_out = on_ring;
        if (on_ring) {
            gemma4_ring::native::launch_gqa_attn_ring_auto<Q8, false>(
                q, d_q + row_floats, kf, vf, kq, ks, vq, vs, d_ref + row_floats, 1, pos0, nullptr, nullptr,
                f.cap, h, kvh, hd, kScale, window);
        } else {
            launch_gqa_attn_impl<Q8>(q, d_q + row_floats, kf, vf, kq, ks, vq, vs, d_ref + row_floats,
                                     1, kv_pos0, h, kvh, hd, kScale, window, nullptr, 0, &ws, plan);
        }
    }

    void run_batch(KvFixture<Q8>& f, const std::string& tag, bool ring, int window,
                   const std::vector<int>& slots, const std::vector<int>& Pvec,
                   Poison poison, bool splitk_on, bool active_nan = false, bool target_serial = false) {
        const int B = static_cast<int>(slots.size());
        if (B < 1 || B > kMaxBatch || static_cast<int>(Pvec.size()) != B)
            throw std::runtime_error("bad batch fixture");
        const size_t elems = size_t(B) * size_t(qd);
        // Unconditional trailing guard band [B*qd, (B+1)*qd) even at B == kMaxBatch.
        const size_t cap_elems = size_t(kMaxBatch + 1) * size_t(qd);

        DevAlloc<float> d_Q(q, cap_elems), d_out(q, cap_elems), d_ref(q, elems);
        DevAlloc<int32_t> d_slot(q, kMaxBatch), d_P(q, kMaxBatch), d_qpos(q, kMaxBatch);

        auto hQ = std::make_shared<std::vector<float>>(elems);
        const uint32_t seed = 0x9e3779b9u ^ (uint32_t(g_stats.cases + 1) * 0x85ebca6bu) ^
                              (Q8 ? 0x01234567u : 0u) ^ (ring ? 0x55aa55aau : 0u) ^ (uint32_t(window) << 3);
        std::mt19937 rng(seed);
        std::normal_distribution<float> nd(0.0f, 0.35f);
        for (float& v : *hQ) v = nd(rng);

        auto hP = std::make_shared<std::vector<int32_t>>(static_cast<size_t>(B));
        auto hqpos = std::make_shared<std::vector<int32_t>>(static_cast<size_t>(B));
        auto hslot = std::make_shared<std::vector<int32_t>>(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            (*hP)[static_cast<size_t>(b)] = Pvec[static_cast<size_t>(b)];
            (*hqpos)[static_cast<size_t>(b)] = Pvec[static_cast<size_t>(b)] - 1;
            (*hslot)[static_cast<size_t>(b)] = slots[static_cast<size_t>(b)];
            if ((*hslot)[static_cast<size_t>(b)] < 0 || (*hslot)[static_cast<size_t>(b)] >= f.num_slots ||
                (*hP)[static_cast<size_t>(b)] < 1)
                throw std::runtime_error("bad slot or P in fixture");
            f.stage_slot((*hslot)[static_cast<size_t>(b)], (*hP)[static_cast<size_t>(b)], window, poison);
        }
        if (target_serial && !ring)
            throw std::runtime_error("target_serial reference requires ring KV fixture");

        // One active live KV row of one slot poisoned with NaN (clean master restored after compare).
        const int victim_b = active_nan ? (B / 2) : -1;
        int victim_slot = -1, victim_row = -1;
        if (active_nan) {
            victim_slot = (*hslot)[static_cast<size_t>(victim_b)];
            const int vp = (*hP)[static_cast<size_t>(victim_b)];
            const int lo = window > 0 ? std::max(0, vp - window) : 0;
            const int lp = (lo + vp - 1) / 2;
            victim_row = ring ? (lp % f.cap) : lp;
            f.write_live_row_override(victim_slot, victim_row, true);
        }

        WideHostDmaGuard<std::vector<float>> g_hQ(q, hQ, b70::dma::kAnyHostContextId);
        WideHostDmaGuard<std::vector<int32_t>> g_hP(q, hP, b70::dma::kAnyHostContextId),
            g_hqpos(q, hqpos, b70::dma::kAnyHostContextId), g_hslot(q, hslot, b70::dma::kAnyHostContextId);

        q.memcpy(d_Q.get(), hQ->data(), elems * sizeof(float));
        q.memset(d_out.get(), 0xff, cap_elems * sizeof(float));  // trailing guard band [B*qd, (B+1)*qd) stays kGuardWord
        if (active_nan) {
            // Finite sentinels in active regions so an unwritten output never matches a NaN reference
            // (or a NaN-initialized reference slot); trailing guard band above is untouched.
            q.fill<float>(d_out.get(), 1.25f, elems);
            q.fill<float>(d_ref.get(), -2.5f, elems);
        }
        q.memcpy(d_slot.get(), hslot->data(), size_t(B) * sizeof(int32_t));
        q.memcpy(d_P.get(), hP->data(), size_t(B) * sizeof(int32_t));
        q.memcpy(d_qpos.get(), hqpos->data(), size_t(B) * sizeof(int32_t));
        q.wait_and_throw();
        g_hQ.done(); g_hP.done(); g_hqpos.done(); g_hslot.done();

        const Gemma4MtpWideKvView view = f.view();
        // Wide call under test (host P array + device d_slot/d_P/d_qpos, as draft_wide passes them).
        launch_gemma4_mtp_wide_attn<Q8>(q, d_Q.get(), view, ring, d_out.get(), B, hP->data(),
                                       d_slot.get(), d_P.get(), d_qpos.get(), h, window, kScale, splitk_on,
                                       /*splitk_wrapped_ring=*/target_serial);

        // Single-slot reference per row on disjoint out rows of an in-order queue.
        OpsDispatchPlan plan = kernel_plan::ops_dispatch_plan<Q8>();
        if (!splitk_on) plan.splitk = false;
        for (int i = 0; i < B; ++i) {
            if (target_serial) {
                target_attention_row(f, d_Q.get(), d_ref.get(), i, (*hslot)[static_cast<size_t>(i)],
                                     (*hP)[static_cast<size_t>(i)], window, plan);
            } else {
                bool on_ring = false;
                draft_attention_row(f, d_Q.get(), d_ref.get(), i, (*hslot)[static_cast<size_t>(i)],
                                    (*hP)[static_cast<size_t>(i)], window, plan, on_ring);
            }
        }
        q.wait_and_throw();

        if (active_nan)
            f.write_live_row_override(victim_slot, victim_row, false);  // restore clean row first

        auto got = std::make_shared<std::vector<float>>(cap_elems);
        auto ref = std::make_shared<std::vector<float>>(elems);
        WideHostDmaGuard<std::vector<float>> g_got(q, got, b70::dma::kAnyHostContextId),
            g_ref(q, ref, b70::dma::kAnyHostContextId);
        q.memcpy(got->data(), d_out.get(), cap_elems * sizeof(float));
        q.memcpy(ref->data(), d_ref.get(), elems * sizeof(float));
        q.wait_and_throw();
        g_got.done(); g_ref.done();

        long case_bits_diff = 0, case_nan = 0, case_inf = 0, ref_nonfinite = 0, guard_diff = 0;
        long clean_nan = 0, clean_ref_nf = 0, victim_nan_mismatch = 0, victim_nonnan_diff = 0, victim_nan_total = 0;
        double case_max_abs = 0.0;
        int first_bad_b = -1, first_bad_j = -1;

        for (size_t g = size_t(B) * size_t(qd); g < cap_elems; ++g) {
            if (std::bit_cast<uint32_t>((*got)[g]) != kGuardWord) ++guard_diff;
        }

        for (int b = 0; b < B; ++b) {
            ++g_stats.row_checks;
            const int P = (*hP)[static_cast<size_t>(b)];
            const int len = window > 0 ? std::min(P, window) : P;
            const bool wraps = ring && gemma4_ring::native::read_span(P - 1, 1, window, f.cap).wraps;
            if (splitk_on && len >= 128 && (target_serial || !ring || !wraps)) {
                ++g_stats.splitk_rows;
                if (target_serial && wraps) ++g_stats.target_wrap_splitk_rows;
            } else if (wraps) {
                ++g_stats.ring_rows;
            } else {
                ++g_stats.striped_rows;
            }

            const size_t base = size_t(b) * size_t(qd);
            for (int j = 0; j < qd; ++j) {
                const float gv = (*got)[base + size_t(j)], rv = (*ref)[base + size_t(j)];
                if (!active_nan) {
                    if (!std::isfinite(rv)) ++ref_nonfinite;
                    if (std::isnan(gv)) ++case_nan;
                    else if (!std::isfinite(gv)) ++case_inf;
                    if (std::memcmp(&gv, &rv, sizeof(float)) != 0) {
                        ++case_bits_diff;
                        if (first_bad_b < 0) { first_bad_b = b; first_bad_j = j; }
                        if (std::isfinite(gv) && std::isfinite(rv)) {
                            const double d = std::fabs(double(gv) - double(rv));
                            if (d > case_max_abs) case_max_abs = d;
                        } else {
                            case_max_abs = std::numeric_limits<double>::infinity();
                        }
                    }
                } else if (b == victim_b) {
                    const bool gn = std::isnan(gv), rn = std::isnan(rv);
                    if (gn && rn) ++victim_nan_total;
                    else if (gn != rn) { ++victim_nan_mismatch; if (first_bad_b < 0) { first_bad_b = b; first_bad_j = j; } }
                    else if (std::memcmp(&gv, &rv, sizeof(float)) != 0) {
                        ++victim_nonnan_diff;
                        if (first_bad_b < 0) { first_bad_b = b; first_bad_j = j; }
                        if (std::isfinite(gv) && std::isfinite(rv))
                            case_max_abs = std::max(case_max_abs, double(std::fabs(gv - rv)));
                    }
                    if (std::isinf(gv) || std::isinf(rv)) ++case_inf;
                } else {
                    if (std::isnan(gv)) ++clean_nan;
                    else if (!std::isfinite(gv)) ++case_inf;
                    if (!std::isfinite(rv)) ++clean_ref_nf;
                    if (std::memcmp(&gv, &rv, sizeof(float)) != 0) {
                        ++case_bits_diff;
                        if (first_bad_b < 0) { first_bad_b = b; first_bad_j = j; }
                    }
                }
            }
        }

        g_stats.bit_diffs += case_bits_diff;
        if (active_nan) {
            g_stats.nan_count += clean_nan;
            g_stats.ref_nonfinite += clean_ref_nf;
            g_stats.active_nan_rows += (victim_nan_total > 0 && victim_nan_mismatch == 0) ? 1 : 0;
            g_stats.active_nan_elems += victim_nan_total;
        } else {
            g_stats.nan_count += case_nan;
            g_stats.ref_nonfinite += ref_nonfinite;
        }
        g_stats.inf_count += case_inf;
        g_stats.guard_diffs += guard_diff;
        if (case_max_abs > g_stats.max_abs) g_stats.max_abs = case_max_abs;
        const bool ok = active_nan
            ? (guard_diff == 0 && case_inf == 0 && clean_nan == 0 && clean_ref_nf == 0 && case_bits_diff == 0 &&
               victim_nan_mismatch == 0 && victim_nonnan_diff == 0 && victim_nan_total > 0)
            : (case_bits_diff == 0 && case_nan == 0 && case_inf == 0 && ref_nonfinite == 0 && guard_diff == 0);
        ++g_stats.cases;
        if (target_serial) ++g_stats.target_serial_cases;
        if (B == 64) ++g_stats.b64_cases;
        if (!ok) {
            ++g_stats.bad_cases;
            if (g_stats.bad_cases <= 25) {
                const size_t fi = (first_bad_b >= 0 ? size_t(first_bad_b) : 0) * size_t(qd) +
                                  (first_bad_j >= 0 ? size_t(first_bad_j) : 0);
                std::printf("FAIL tag=%s q8=%d hd=%d ring=%d win=%d poison=%s splitk=%d active_nan=%d target_serial=%d B=%d "
                            "bit_diffs=%ld max_abs=%.9g nan_count=%ld clean_nan=%ld victim_nan=%ld victim_nan_mm=%ld "
                            "victim_diff=%ld inf_count=%ld ref_nonfinite=%ld guard_diff=%ld first_bad(b=%d,j=%d) "
                            "got=0x%08x ref=0x%08x P0=%d slot0=%d\n",
                            tag.c_str(), Q8 ? 1 : 0, hd, ring ? 1 : 0, window, poison_name(poison),
                            splitk_on ? 1 : 0, active_nan ? 1 : 0, target_serial ? 1 : 0, B, case_bits_diff, case_max_abs,
                            case_nan, clean_nan, victim_nan_total, victim_nan_mismatch, victim_nonnan_diff,
                            case_inf, active_nan ? clean_ref_nf : ref_nonfinite, guard_diff, first_bad_b, first_bad_j,
                            first_bad_j >= 0 ? std::bit_cast<uint32_t>((*got)[fi]) : 0u,
                            first_bad_j >= 0 ? std::bit_cast<uint32_t>((*ref)[fi]) : 0u, (*hP)[0], (*hslot)[0]);
            }
        }
    }
};

// Route-aware mixed position pools: interleave short (<128 striped), unwrapped
// split-K (>=128 linear or rebased ring), and wrapped ring positions so runs of
// consecutive is_splitk() flip frequently and exercise interior batch offsets.
const std::array<std::array<int, 12>, 6> kMixedP = {{
    {1, 1024, 127, 1280, 128, 4095, 32, 1023, 1024, 128, 1279, 128},
    {4095, 1, 1280, 32, 1023, 127, 1024, 4095, 128, 1, 1280, 127},
    {127, 128, 1023, 1024, 1279, 1280, 4095, 1, 32, 1281, 32, 4095},
    {1280, 1280, 32, 4095, 1, 1024, 127, 1023, 4095, 128, 1024, 1},
    {32, 4095, 127, 1, 128, 1023, 1024, 1280, 1023, 1279, 4095, 127},
    {1023, 1279, 128, 1280, 32, 4095, 1281, 1, 1024, 127, 128, 4095},
}};

template <bool Q8>
void run_group(sycl::queue& q, int hd, int h, int kvh, bool ring, int window, const char* label) {
    const int cap = ring ? kSwaRingCap : kLinearCap;
    KvFixture<Q8> f(q, hd, kvh, cap, ring,
                    12345u + uint32_t(hd) * 17u + (Q8 ? 99u : 7u) + (ring ? 1000u : 0u) + uint32_t(window));
    Runner<Q8> r(q, hd, h, kvh);
    const Stats before = g_stats;

    // 1. Uniform P at every required P and B in {1,2,4,8,12}, with non-contiguous
    //    rotated slot IDs and Clean / NaN / Inf stale garbage outside live rows.
    for (const int P : kRequiredP) {
        for (const int B : kBValues) {
            std::vector<int> slots(static_cast<size_t>(B)), Pv(static_cast<size_t>(B), P);
            for (int b = 0; b < B; ++b)
                slots[static_cast<size_t>(b)] = kNonContigSlots[size_t(b + P + B) % kBaseSlots];
            for (const Poison pm : {Poison::Clean, Poison::Nan, Poison::Inf})
                r.run_batch(f, label, ring, window, slots, Pv, pm, r.splitk_default);
        }
    }

    // 2. Mixed multi-slot batches mixing short linear, near-wrap, and wrapped P
    //    simultaneously, including the exact non-contiguous slot list {3,0,7,11}.
    for (int mi = 0; mi < static_cast<int>(kMixedP.size()); ++mi) {
        for (const int B : kBValues) {
            std::vector<int> Pv(static_cast<size_t>(B)), slots(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                Pv[static_cast<size_t>(b)] = kMixedP[static_cast<size_t>(mi)][static_cast<size_t>(b)];
                slots[static_cast<size_t>(b)] = kNonContigSlots[size_t(b + mi) % kBaseSlots];
            }
            if (B == 4 && mi == 0) slots = {3, 0, 7, 11};
            if (mi % 2 == 1) std::reverse(slots.begin(), slots.end());
            for (const Poison pm : {Poison::Clean, Poison::Nan, Poison::Inf})
                r.run_batch(f, label, ring, window, slots, Pv, pm, r.splitk_default);
        }
    }

    // 3. splitk_on = false path (both wide and draft() reference use plan.splitk=false).
    for (const int B : kBValues) {
        std::vector<int> Pv(static_cast<size_t>(B)), slots(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            Pv[static_cast<size_t>(b)] = kMixedP[1][static_cast<size_t>(b)];
            slots[static_cast<size_t>(b)] = kNonContigSlots[size_t(b * 3 + 2) % kBaseSlots];
        }
        r.run_batch(f, std::string(label) + "-nosplitk", ring, window, slots, Pv, Poison::Clean, false);
        r.run_batch(f, std::string(label) + "-nosplitk", ring, window, slots, Pv, Poison::Inf, false);
    }

    // 4. Active-row non-finite parity: NaN inside ONE live KV row of one slot; that slot's
    //    output must match serial NaN-for-NaN and bit-exact on finite values while every
    //    other slot's output stays finite and bit-identical.
    for (const int B : {4, 12}) {
        for (int k = 0; k < 2; ++k) {
            std::vector<int> slots(static_cast<size_t>(B)), Pv(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                slots[static_cast<size_t>(b)] = kNonContigSlots[size_t(b * 5 + k * 3) % kBaseSlots];
                Pv[static_cast<size_t>(b)] = kMixedP[static_cast<size_t>(k)][static_cast<size_t>(b)];
            }
            for (const Poison pm : {Poison::Clean, Poison::Nan})
                r.run_batch(f, std::string(label) + "-active-nan", ring, window, slots, Pv, pm,
                            r.splitk_default, /*active_nan=*/true);
        }
    }

    std::printf("GROUP %-24s q8=%d hd=%d ring=%d win=%d cases=%ld bit_diffs=%ld max_abs=%.9g "
                "nan_count=%ld bad_cases=%ld\n",
                label, Q8 ? 1 : 0, hd, ring ? 1 : 0, window, g_stats.cases - before.cases,
                g_stats.bit_diffs - before.bit_diffs, g_stats.max_abs, g_stats.nan_count - before.nan_count,
                g_stats.bad_cases - before.bad_cases);
    std::fflush(stdout);
}

// P1-1 target parity: wide target attention with splitk_wrapped_ring=true on wrapped SWA
// ring rows vs target serial M=1 (linearize live [lo, lo+len), launch_gqa_attn_impl at
// kv_pos0 = P - 1 - lo). Production target window cfg.swa_window = kSwaWindow (1024, not draft's
// swa_window - 1 = 1023): at n_heads = 16, row_len 1024 saturates 16 split-K splits (1024 / 64).
// cap=1280, win=1024, P in {1280, 1400, 4095} (+1281 wrap neighbor).
template <bool Q8>
void run_target_wrapped_ring_group(sycl::queue& q, int hd, int h, int kvh) {
    const int window = kSwaWindow;  // 1024 (production cfg.swa_window, gemma4_graph.hpp run_layers)
    if (gemma4_ring::native::read_span(1279, 1, window, kSwaRingCap).len != 1024 ||
        b70::detail::gqa_splitk_row_splits(window, h, hd) != 16)
        throw std::runtime_error("target wrap group must use window=1024 and 16 splits at 16 heads");
    KvFixture<Q8> f(q, hd, kvh, kSwaRingCap, true, 77777u + uint32_t(hd) + (Q8 ? 31u : 0u));
    Runner<Q8> r(q, hd, h, kvh);
    const Stats before = g_stats;
    const char* label = "target_wrap_ring1280";

    for (const int P : {1280, 1400, 4095, 1281}) {
        for (const int B : kBValues) {
            std::vector<int> slots(static_cast<size_t>(B)), Pv(static_cast<size_t>(B), P);
            for (int b = 0; b < B; ++b)
                slots[static_cast<size_t>(b)] = kNonContigSlots[size_t(b + P + B) % kBaseSlots];
            for (const Poison pm : {Poison::Clean, Poison::Nan})
                r.run_batch(f, label, true, window, slots, Pv, pm, /*splitk_on=*/true,
                            /*active_nan=*/false, /*target_serial=*/true);
        }
    }

    // Mixed wrapped / boundary / short rows so runs cross the 128-key split-K threshold
    // while splitk_wrapped_ring=true keeps wrapped rows on split-K.
    const std::array<std::array<int, 12>, 3> mixed = {{
        {1280, 1400, 4095, 64, 1281, 3000, 127, 128, 4095, 1280, 33, 1400},
        {4095, 4095, 1280, 128, 1400, 127, 1281, 4095, 1, 1400, 1024, 1280},
        {1400, 127, 4095, 1280, 1400, 1281, 4095, 128, 64, 1400, 1280, 4095},
    }};
    for (size_t mi = 0; mi < mixed.size(); ++mi) {
        for (const int B : {4, 8, 12}) {
            std::vector<int> slots(static_cast<size_t>(B)), Pv(static_cast<size_t>(B));
            for (int b = 0; b < B; ++b) {
                slots[static_cast<size_t>(b)] = kNonContigSlots[size_t(b * 3 + mi) % kBaseSlots];
                Pv[static_cast<size_t>(b)] = mixed[mi][static_cast<size_t>(b)];
            }
            for (const Poison pm : {Poison::Clean, Poison::Inf})
                r.run_batch(f, label, true, window, slots, Pv, pm, /*splitk_on=*/true,
                            /*active_nan=*/false, /*target_serial=*/true);
        }
    }

    std::printf("TARGET_WRAP_GROUP q8=%d hd=%d cases=%ld wrap_splitk_rows=%ld bit_diffs=%ld bad_cases=%ld\n",
                Q8 ? 1 : 0, hd, g_stats.cases - before.cases, g_stats.target_wrap_splitk_rows - before.target_wrap_splitk_rows,
                g_stats.bit_diffs - before.bit_diffs, g_stats.bad_cases - before.bad_cases);
    std::fflush(stdout);
}

// B = 64 saturation groups on dedicated 64-slot fixtures (ring cap=1280, or linear cap=2048).
template <bool Q8>
void run_b64_group(sycl::queue& q, int hd, int h, int kvh, bool ring) {
    const int window = ring ? kSwaWin : 0;
    const int cap = ring ? kSwaRingCap : 2048;
    const int max_p = ring ? 4095 : 1950;
    KvFixture<Q8> f(q, hd, kvh, cap, ring, 424242u + uint32_t(hd) * 7u + (ring ? 3u : 900u), /*slots_alloc=*/64);
    Runner<Q8> r(q, hd, h, kvh);
    const Stats before = g_stats;
    const char* label = ring ? "b64_ring1280" : "b64_linear2048";

    const std::array<int, 12> pool = ring ? std::array<int, 12>{1, 32, 127, 128, 511, 1023, 1279, 1280, 1281, 1400, 2047, 4095}
                                         : std::array<int, 12>{1, 32, 127, 128, 511, 1023, 1279, 1280, 1500, 1700, 1900, 64};
    for (const int B : {32, 63, 64}) {
        std::vector<int> slots(static_cast<size_t>(B)), Pv(static_cast<size_t>(B));
        for (int b = 0; b < B; ++b) {
            slots[static_cast<size_t>(b)] = kNonContigSlots[static_cast<size_t>((b * 7 + B) % 64)];
            Pv[static_cast<size_t>(b)] = pool[static_cast<size_t>((b * 5 + B) % 12)];
        }
        for (const Poison pm : {Poison::Clean, Poison::Nan, Poison::Inf})
            r.run_batch(f, label, ring, window, slots, Pv, pm, r.splitk_default);
        r.run_batch(f, std::string(label) + "-nosplitk", ring, window, slots, Pv, Poison::Clean, false);
        r.run_batch(f, std::string(label) + "-active-nan", ring, window, slots, Pv, Poison::Nan,
                    r.splitk_default, /*active_nan=*/true);
    }

    // Uniform B = 64 all drafting at deep positions (and near context end).
    for (const int P : {128, 1024, max_p}) {
        std::vector<int> slots(64), Pv(64, P);
        for (int b = 0; b < 64; ++b) slots[static_cast<size_t>(b)] = kNonContigSlots[static_cast<size_t>(b)];
        r.run_batch(f, label, ring, window, slots, Pv, Poison::Clean, r.splitk_default);
    }

    std::printf("B64_GROUP %-20s q8=%d hd=%d ring=%d cases=%ld b64_cases=%ld bit_diffs=%ld bad_cases=%ld\n",
                label, Q8 ? 1 : 0, hd, ring ? 1 : 0, g_stats.cases - before.cases, g_stats.b64_cases - before.b64_cases,
                g_stats.bit_diffs - before.bit_diffs, g_stats.bad_cases - before.bad_cases);
    std::fflush(stdout);
}

}  // namespace

int main() {
    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order());
        if (!q.is_in_order()) {
            std::printf("GEMMA4_WIDE_MTP_GPU_FAIL non-in-order queue\n");
            return 1;
        }
        const size_t slm = size_t(q.get_device().get_info<sycl::info::device::local_mem_size>());
        std::printf("device: %s local_mem=%zu\n",
                    q.get_device().get_info<sycl::info::device::name>().c_str(), slm);
        std::fflush(stdout);
        if (slm < b70::gemma4_mtp_wide_attn_slm_bytes(16, 512)) {
            std::printf("GEMMA4_WIDE_MTP_GPU_FAIL insufficient local memory (%zu)\n", slm);
            return 1;
        }

        // HD in {256, 512}, Q8 in {FP16, Q8_0}, linear KV and SWA ring (cap=1280,
        // swa_window=1024 -> attention win=1023). Full-attention (window 0) and
        // windowed linear KV both run; ring uses the exact draft() window.
        run_group<false>(q, 256, 16, 8, false, 0, "linear_full_hd256");
        run_group<true>(q, 256, 16, 8, false, 0, "linear_full_hd256");
        run_group<false>(q, 512, 16, 2, false, 0, "linear_full_hd512");
        run_group<true>(q, 512, 16, 2, false, 0, "linear_full_hd512");

        run_group<false>(q, 256, 16, 8, false, kSwaWin, "linear_swa1023_hd256");
        run_group<true>(q, 256, 16, 8, false, kSwaWin, "linear_swa1023_hd256");
        run_group<false>(q, 512, 16, 2, false, kSwaWin, "linear_swa1023_hd512");
        run_group<true>(q, 512, 16, 2, false, kSwaWin, "linear_swa1023_hd512");

        run_group<false>(q, 256, 16, 8, true, kSwaWin, "ring1280_hd256");
        run_group<true>(q, 256, 16, 8, true, kSwaWin, "ring1280_hd256");
        run_group<false>(q, 512, 16, 2, true, kSwaWin, "ring1280_hd512");
        run_group<true>(q, 512, 16, 2, true, kSwaWin, "ring1280_hd512");

        // P1-1 target wrapped-ring split-K parity (HD in {256, 512}, Q8 in {0, 1}).
        run_target_wrapped_ring_group<false>(q, 256, 16, 8);
        run_target_wrapped_ring_group<true>(q, 256, 16, 8);
        run_target_wrapped_ring_group<false>(q, 512, 16, 2);
        run_target_wrapped_ring_group<true>(q, 512, 16, 2);

        // P2-4 B = 64 saturation groups (ring cap=1280 and linear cap=2048).
        run_b64_group<false>(q, 256, 16, 8, true);
        run_b64_group<true>(q, 256, 16, 8, true);
        run_b64_group<false>(q, 512, 16, 2, true);
        run_b64_group<true>(q, 512, 16, 2, true);
        run_b64_group<false>(q, 256, 16, 8, false);
        run_b64_group<true>(q, 512, 16, 2, false);

        q.wait_and_throw();
        std::printf("TOTAL cases=%ld row_checks=%ld splitk_rows=%ld striped_rows=%ld ring_rows=%ld "
                    "bit_diffs=%ld max_abs=%.9g nan_count=%ld inf_count=%ld ref_nonfinite=%ld "
                    "guard_diffs=%ld bad_cases=%ld target_wrap_splitk_rows=%ld target_serial_cases=%ld "
                    "b64_cases=%ld active_nan_rows=%ld active_nan_elems=%ld\n",
                    g_stats.cases, g_stats.row_checks, g_stats.splitk_rows, g_stats.striped_rows,
                    g_stats.ring_rows, g_stats.bit_diffs, g_stats.max_abs, g_stats.nan_count,
                    g_stats.inf_count, g_stats.ref_nonfinite, g_stats.guard_diffs, g_stats.bad_cases,
                    g_stats.target_wrap_splitk_rows, g_stats.target_serial_cases, g_stats.b64_cases,
                    g_stats.active_nan_rows, g_stats.active_nan_elems);
        if (g_stats.cases > 0 && g_stats.bad_cases == 0 && g_stats.bit_diffs == 0 &&
            g_stats.nan_count == 0 && g_stats.inf_count == 0 && g_stats.ref_nonfinite == 0 &&
            g_stats.guard_diffs == 0 && g_stats.max_abs == 0.0 &&
            g_stats.splitk_rows > 0 && g_stats.striped_rows > 0 && g_stats.ring_rows > 0 &&
            g_stats.target_wrap_splitk_rows > 0 && g_stats.target_serial_cases > 0 &&
            g_stats.b64_cases > 0 && g_stats.active_nan_rows > 0 && g_stats.active_nan_elems > 0) {
            std::printf("GEMMA4_WIDE_MTP_GPU_PASS cases=%ld\n", g_stats.cases);
            return 0;
        }
        std::printf("GEMMA4_WIDE_MTP_GPU_FAIL cases=%ld bit_diffs=%ld max_abs=%.9g nan_count=%ld\n",
                    g_stats.cases, g_stats.bit_diffs, g_stats.max_abs, g_stats.nan_count);
        return 1;
    } catch (const std::exception& e) {
        std::printf("GEMMA4_WIDE_MTP_GPU_FAIL exception=%s\n", e.what());
        return 1;
    }
}

#endif
