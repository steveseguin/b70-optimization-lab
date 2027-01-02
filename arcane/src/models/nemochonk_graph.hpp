#pragma once
// nemochonk_graph.hpp — NemoChonk-Nano-95B-A7B-Preview on one card (Wave-NC1, NC2, NC4 .. NC10), or on two or four (EP2, EP4).
//
// 40 blocks on three hyper-connection streams. The mixer is a GDP layer (r = 3, 24 heads of 128 x 64 recurrent state) or,
// every 4th-5th block, NoPE multi-query attention whose keys DSA narrows to the best 2048 once the sequence is longer. The
// feed-forward part is absent, dense, or a latent MoE (512 experts, 10 used) whose shortcut input is read from the streams
// BEFORE the mixer writes them.
//
// Memory: every F32 / Q8_0 tensor (5.07 GiB) is on the card. The MXFP4 expert banks (44.6 GiB) stay in this graph's own
// file mapping. The rest of the card is an expert cache in the xetile16 layout (ExpertSlru, about half of the 14,336
// experts); a missing expert is copied into one half of a device staging buffer and repacked into its slot. No pinned or USM
// host memory (include/README.md).
//
// A MoE step routes on the shortcut, so its experts are known before the mixer has run: the host queues mixer and shared
// expert first, reads the ids on the copy queue and copies the missing experts while the card is busy. Every expert kernel
// gives the bits of the scalar definition, whether its weights come from the cache or from staging.
//
// Two or four cards (nemochonk_ep_policy.hpp): cards[0], the master, does all of the above but the experts of the target. Each card holds
// its share of the 512 experts of every layer for good, so there is no cache, no staging and no expert in host memory. In a MoE step the
// master routes and projects; every card runs the jobs of its own experts; a peer reads the latent rows from the master's memory and
// writes its output rows straight back into it (Level Zero IPC). With B70_TP_P2P=0, or when the cards cannot reach each other, both go
// through pageable host memory. A peer's rows are the bits the master would compute, and the master sums them in rank order as on one card.
// The levers below that are about the cache, staging, prewarm, host copies or lookahead do nothing there.
//
// Environment, read once by the constructor (0 is the Wave-NC1 behaviour). Any other value is an error:
//   B70_NEMOCHONK_VRAM_EXPERTS_MIB  auto | 0 | MiB   size of the expert cache (auto leaves 2,560 MiB of the card free)
//   B70_NEMOCHONK_XETILE16          1 | 0            cached experts in the tile layout, or in the file layout
//   B70_NEMOCHONK_PREFETCH          1 | 0            route before the mixer, copy on a second queue
//   B70_NEMOCHONK_DIRECT_DMA        1 | 0            copy straight from the memory of prewarm=ram, or through host staging.
//                                                    Unset: 1 with prewarm=ram, else 0. 1 never falls back to a mapping
//   B70_NEMOCHONK_ADVISE            1 | 0            ask for an expert's pages the first time it is needed, or never
//   B70_NEMOCHONK_PREWARM           0 | mmap | ram   read the banks ahead in the background, or into memory while loading
//   B70_NEMOCHONK_STAGE_MB          192 (8..4096)    device staging, both halves
//   B70_NEMOCHONK_MTP               1 | 0            0 ignores the drafter file: one token per step, as without it
//   B70_NEMOCHONK_MTP_HNORM_POST    1 | 0            hidden state the drafter reads: after (default) or before output_norm
//   B70_NEMOCHONK_Q8_FAST           1 | 0            Q8_0 projections of more than 512 rows in planar order (nemochonk_q8_fast.hpp);
//                                                    not output.weight, which gains nothing from it
//   B70_NEMOCHONK_MTP_SHADOW_HEAD   2 | 1 | 0        drafts from a 1-bit (2, 102 MiB) or 2-bit (1, 204 MiB) copy of the head that picks
//                                                    the rows to compute exactly, or from the whole head
//   B70_NEMOCHONK_GDP_FUSE          1 | 0            GDP mixer in two launches, or in five
//   B70_NEMOCHONK_RAM_INTERLEAVE    0 | 1            1: prewarm=ram keeps the two halves of an expert side by side, one copy and not
//                                                    two. Off since NC7: decode, prefill and load were all slower with it
//   B70_NEMOCHONK_ASYNC_H2D         1 | 0            a thread of its own reads the ids and copies the missing experts. Needs PREFETCH
//   B70_NEMOCHONK_L0_H2D            1 | 0            those copies through Level Zero, without a SYCL event each. Needs PREFETCH
//   B70_NEMOCHONK_Q8_FUSE           1 | 0            one launch for the GDP projections, one for alpha and beta, relu2 inside up. Needs
//                                                    Q8_FAST and weights that are in planar order
//   B70_NEMOCHONK_BATCHED_ARGMAX    1 | 0            the argmax of all verified rows in one launch, or one launch a row
//   B70_NEMOCHONK_DOWN_RETILE       0 | 1            cached experts, down: four sub-groups a work-group, or two (1). Off since NC7:
//                                                    two were slower in the engine
//   B70_NEMOCHONK_HC_FUSE           1 | 0            stream reads and writes that meet in one launch, or one launch each
//   B70_NEMOCHONK_FAST_ROUTE        1 | 0            the router's top 10 in FastRouteKernel, or in the kernel of Wave-NC1
//   B70_NEMOCHONK_Q8_V2             1 | 0            planar projections with the leaner loop of Wave-NC7, or the kernels of NC6. Needs
//                                                    weights that are in planar order, with or without Q8_FUSE
//   B70_NEMOCHONK_GDP_V2            1 | 0            the second version of the fused GDP mixer. Needs GDP_FUSE
//   B70_NEMOCHONK_HC_V2             1 | 0            the second version of the fused stream reads and writes. Needs HC_FUSE
//   B70_NEMOCHONK_RAM_INTEGRITY     1 | 0            checksums of the experts once prewarm=ram has read them, and one full check of the
//                                                    memory against them; a difference is an error. Needs PREWARM=ram
//   B70_NEMOCHONK_RAM_VERIFY_H2D    0 | 1            1: also checks every missing expert right before its copy. Slows decode. Needs
//                                                    RAM_INTEGRITY
//   B70_NEMOCHONK_LOOKAHEAD         1 | 0            a guess of the experts the next MoE block will miss is copied while this block still
//                                                    computes. Steps of up to 4 rows. Needs ASYNC_H2D and an expert cache
//   B70_NEMOCHONK_LOOKAHEAD_K       4 (0..16)        most experts a guess may copy; 0 turns LOOKAHEAD off
//   B70_NEMOCHONK_MTP_CONF_TAU      0 (>= 0)         a step stops drafting after a draft whose best logit leads the second by less than this.
//                                                    0 never stops and reads nothing back. Needs MTP_SHADOW_HEAD. The value of
//                                                    MTP_TAU_CONT for all drafts when that is unset, else ignored
//   B70_NEMOCHONK_MTP_TAU_CONT      0[,..] (>= 0)    the same per draft of the step: 1 to 5 numbers, the last one also for the drafts after
//                                                    it. The draft itself is still verified
//   B70_NEMOCHONK_MTP_TAU_VERIFY    0[,..] (>= 0)    a draft whose lead is less than this is not even verified, and the step stops drafting;
//                                                    goes before MTP_TAU_CONT. Same form, same needs
//   B70_NEMOCHONK_MQA_V2            1 | 0            attention that reads a key or value once for several heads, or once for each
// The banner prints what is in effect: a lever whose precondition is missing shows 0.
//
// Drafter (block 40 of the MTP file, one stream). Its slot i holds the pair (token i + 1, hidden state of token i), so with
// n tokens in the target it has n - 1 slots and the last hidden state waits for the next token. A step drafts k tokens,
// runs [token | drafts] through the target once and keeps the target's own choices up to the first draft it disagrees
// with; the recurrent state then returns to the snapshot taken after the last token kept. K/V rows past the new end are
// simply overwritten. Drafts change how many tokens a step yields, never which. All 512 of its experts stay on the card.
//
// Lossless runs every projection in VerifyScope, so a row's arithmetic does not depend on the chunk it arrives in.
//
// Host prefix cache (B70_HOST_CACHE, B70_HOST_CACHE_MB, B70_HOST_CACHE_MIN; on by default in --serve). The state after a prompt and
// after a request goes to pageable host memory: the K/V and indexer rows, the whole GDP and conv state, and the drafter's rows with
// its waiting hidden state. Only a snapshot whose tokens are all a prefix of the new prompt is restored, so no recurrent state is ever
// restored half-way. All of it lives on the master card, whatever the number of cards. Layout: nemochonk_hc_policy.hpp.

#include "model_sampling.hpp"
#include "device.hpp"
#include "gemv_plan_runtime.hpp"
#include "xe2_gemv.hpp"
// hc_glue::copy_slice() launches two kernels for VMM-backed memory, and a TU that includes it gets both in its device image, used or
// not. Nothing here is VMM-backed, so this TU compiles the memcpy-only body, under a name of its own: other TUs of the binary have
// the full copy_slice(), and the linker keeps one body per name. Whatever hc_glue.hpp includes comes first, with the macro as it is.
#include "dispatch_m.hpp"
#include "xe2_host_cache.hpp"
#include "xe2_xebit4.hpp"
#include "xebit4_int8_mode.hpp"
#pragma push_macro("B70_HAS_L0_BCS_INTEROP")
#undef B70_HAS_L0_BCS_INTEROP
#define copy_slice copy_slice_memcpy
#include "hc_glue.hpp"
#undef copy_slice
#pragma pop_macro("B70_HAS_L0_BCS_INTEROP")
#include "nemochonk_ep_policy.hpp"
#include "nemochonk_hc_policy.hpp"
#include "nemochonk_ops.hpp"
#include "nemochonk_q8_fast.hpp"
#include "ram_integrity.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace b70 {

namespace nemochonk {

// B70_NEMOCHONK_L0_H2D. Copies on the card's copy engine through a Level Zero command list of its own, without a SYCL event for each.
// One thread at a time. sync() returns once everything appended is done, so whatever the caller launches afterwards needs no event of
// this list and no handle crosses into SYCL. That costs nothing: an append from pageable memory already holds its caller until the copy is
// over (172 experts: 25.30 ms in the appends, 25.38 ms with the sync).
class L0CopyList {
public:
    L0CopyList() = default;
    ~L0CopyList() { (void)close(); }
    L0CopyList(const L0CopyList&) = delete;
    L0CopyList& operator=(const L0CopyList&) = delete;
#if defined(B70_HAS_L0_BCS_INTEROP)
    // False: use a SYCL queue. The sync of the empty list tells whether the driver can wait for one at all, while nothing depends on it.
    bool open(const DeviceContext& dc) noexcept {
        const L0FastApi& api = L0FastApi::get();
        if (!close() || !api.ok || !api.cl_sync) return false;
        ze_command_list_handle_t l = create_l0_bcs_imm_cl(dc);
        if (!l) return false;
        if (api.cl_sync(l, UINT64_MAX) != ZE_RESULT_SUCCESS) {
            (void)api.destroy_cl(l);
            return false;
        }
        list_ = l;
        return true;
    }
    bool ready() const noexcept { return list_ != nullptr; }
    void copy(void* dst, const void* src, size_t bytes) {
        L0FastApi::check(L0FastApi::get().append_copy(list_, dst, src, bytes, nullptr, 0, nullptr), "NemoChonk: expert copy");
    }
    void sync() {
        if (list_) L0FastApi::check(L0FastApi::get().cl_sync(list_, UINT64_MAX), "NemoChonk: expert copy sync");
    }
    // Ends the list. False: the driver does not confirm that every copy is done, so the memory they read and write must stay allocated. The
    // list is then left alone too, since destroying one that is still running is not allowed.
    [[nodiscard]] bool close() noexcept {
        ze_command_list_handle_t l = std::exchange(list_, nullptr);
        if (!l) return true;
        if (const auto rc = L0FastApi::get().cl_sync(l, UINT64_MAX); rc != ZE_RESULT_SUCCESS) {
            std::fprintf(stderr, "[nemochonk] expert copies: the final sync failed (Level Zero 0x%x)\n", unsigned(rc));
            return false;
        }
        if (const auto rc = L0FastApi::get().destroy_cl(l); rc != ZE_RESULT_SUCCESS)   // every copy is done: only the handle is lost
            std::fprintf(stderr, "[nemochonk] expert copies: the command list was not destroyed (Level Zero 0x%x)\n", unsigned(rc));
        return true;
    }

private:
    ze_command_list_handle_t list_ = nullptr;
#else
    bool open(const DeviceContext&) noexcept { return false; }
    bool ready() const noexcept { return false; }
    void copy(void*, const void*, size_t) { throw std::logic_error("NemoChonk: no Level Zero interop in this build"); }
    void sync() {}
    [[nodiscard]] bool close() noexcept { return true; }
#endif
};

// The planner of nemochonk_ep_policy.hpp writes the tables the expert kernels read.
static_assert(ep::kMoeLayers == kMoeLayers && ep::kExperts == kExperts && ep::kExpertsUsed == kExpertsUsed && ep::kGroupMax == kGroupMax);
static_assert(sizeof(ep::EpExpertJob) == sizeof(ExpertJob) && offsetof(ep::EpExpertJob, row) == offsetof(ExpertJob, row) &&
              offsetof(ep::EpExpertJob, slot) == offsetof(ExpertJob, slot) && offsetof(ep::EpExpertJob, out) == offsetof(ExpertJob, out));
static_assert(sizeof(ep::EpExpertGroup) == sizeof(ExpertGroup) && offsetof(ep::EpExpertGroup, slot) == offsetof(ExpertGroup, slot) &&
              offsetof(ep::EpExpertGroup, job_start) == offsetof(ExpertGroup, job_start) &&
              offsetof(ep::EpExpertGroup, count) == offsetof(ExpertGroup, count));

}  // namespace nemochonk

class NemoChonkGraph final : public ModelGraph {
public:
    static constexpr int kMaxChunk = 64;
    static constexpr int kMaxCtx = 2097152;

    static constexpr int kDefaultSpec = 3, kMaxSpec = 5;

    // mtp_path: the drafter's GGUF, or empty. spec_k: drafts per step.
    NemoChonkGraph(const GGUFFile& gguf, int card, int ctx_limit, const std::string& mtp_path = {}, int spec_k = kDefaultSpec)
        : NemoChonkGraph(gguf, std::vector<int>{card}, ctx_limit, mtp_path, spec_k) {}
    // One card, or two or four with every expert on some card. cards[0] is the master.
    NemoChonkGraph(const GGUFFile& gguf, const std::vector<int>& cards, int ctx_limit, const std::string& mtp_path = {},
                   int spec_k = kDefaultSpec)
        : cfg(gguf.cfg), opt(Options::from_env()) {
        if (cards.size() != 1 && cards.size() != 2 && cards.size() != 4)
            throw std::invalid_argument("NemoChonk: 1, 2 or 4 cards are supported (got " + std::to_string(cards.size()) + ")");
        const int card = cards.front();
        ep_world = static_cast<int>(cards.size());
        hc.cache.configure(false, 0);   // until set_serve_mode()
        hc.on_reset();
        validate_metadata(gguf);
        load(gguf, /*upload=*/false);   // names, shapes and types of every tensor, before a device is opened
        max_ctx = std::min(ctx_limit > 0 ? ctx_limit : 8192, cfg.max_ctx_train);
        if (max_ctx <= 0 || max_ctx > kMaxCtx)
            throw std::invalid_argument("NemoChonk: context length must be 1.." + std::to_string(kMaxCtx) + " (got " +
                                        std::to_string(max_ctx) + ")");
        if (!mtp_path.empty()) attach_mtp(gguf, mtp_path, spec_k);   // checks the file; upload_mtp() places it
        think_tail_tokens_ = nemochonk_hc::scan_nemochonk_think_tokens(gguf.file.data, gguf.file.size, cfg.vocab_size);

        const auto gpus = enumerate_intel_gpus();
        if (card < 0 || card >= static_cast<int>(gpus.size()))
            throw std::runtime_error("Invalid NemoChonk GPU card index " + std::to_string(card));
        if (ep_active()) check_ep_cards(cards, gpus.size());
        dev = std::make_unique<DeviceContext>(gpus[card], card);
        apply_vram_cap_from_env(*dev, 0, cards.size());   // B70_VRAM_CAP_MIB. Before any sizing or allocation.
        EpLoadGuard ep_guard(*this);   // no destructor runs when a constructor throws
        if (ep_active()) open_ep_peers(cards, gpus);
        else if (opt.prefetch) copy_q.emplace(make_bcs_copy_queue(*dev, dev->prof_enabled));
        dev->allocs.reserve(gguf.tensors.size() + 64);
        load(gguf, /*upload=*/true);
        alloc_state();
        alloc_scratch();
        if (mtp) upload_mtp();   // first: the shadow head is built from the file layout of output.weight
        pack_q8_weights();       // leaves output.weight alone, but the order above does not rely on that
        if (ep_active()) {
            finish_ep_load();
            ep_guard.armed = false;
            return;
        }
        alloc_expert_cache();   // takes what is left, so everything else comes first
        if (!opt.direct_dma) pool.emplace(kCopyWorkers);
        if (opt.prefetch && opt.l0_h2d && !l0_copy.open(*dev))
            std::fprintf(stderr, "[nemochonk] l0_h2d off: no usable Level Zero command list on a copy engine; copies stay on the SYCL queue\n");
        reset();
        prewarm();
        check_ram_experts();
        if (opt.prefetch && opt.async_h2d) h2d = std::make_unique<nemochonk::OneJobThread>();   // the last member: it ends first
        const char* prewarm_name[] = {"0", "mmap", "ram"};
        std::fprintf(stderr,
                     "[nemochonk] card %d: %.2f GiB on the card, %.2f GiB of MXFP4 experts in host RAM, staging 2 x %d "
                     "experts (%.0f MiB), kv=f16 xetile16=%d prefetch=%d direct_dma=%d cache_slots=%d mtp=%d "
                     "hnorm_post=%d q8_fast=%d shadow=%d gdp_fuse=%d "
                     "ram_interleave=%d async_h2d=%d l0_h2d=%d q8_fuse=%d batched_argmax=%d down_retile=%d hc_fuse=%d "
                     "fast_route=%d q8_v2=%d gdp_v2=%d hc_v2=%d h2d_pipelined=%d ram_integrity=%d ram_verify_h2d=%d "
                     "lookahead=%d lookahead_k=%d mtp_conf_tau=%.4g mqa_v2=%d mtp_tau_cont=%s mtp_tau_verify=%s\n",
                     card, double(dev->total_vram_bytes) / double(1u << 30), double(host_expert_bytes) / double(1u << 30),
                     half_slots, 2.0 * half_slots * double(nemochonk::kExpertBytes) / double(1u << 20), int(opt.xetile16),
                     int(opt.prefetch), int(opt.direct_dma), cache.slots(), mtp_draft_count(),
                     int(mtp && opt.mtp_hnorm_post), int(!q8_planar.empty()), int(mtp ? mtp->shadow_mode : nemochonk::q8fast::Shadow::off),
                     int(opt.gdp_fuse), int(ram_interleaved), int(h2d != nullptr), int(l0_copy.ready()),
                     int(q8_fused()), int(opt.batched_argmax), int(opt.down_retile), int(opt.hc_fuse),
                     int(opt.fast_route), int(q8_v2_active()), int(gdp_v2_active()), int(hc_v2_active()),
                     int(h2d_pipe_active()), int(!ram_digests.empty()), int(ram_verify_h2d_active()), int(lookahead_active()),
                     lookahead_cap(), double(conf_tau()), int(opt.mqa_v2), tau_text(tau_cont()).c_str(), tau_text(tau_verify()).c_str());
        std::fprintf(stderr,
                     "[nemochonk] expert cache: %.0f MiB, %.1f%% of the experts, advise=%d prewarm=%s\n",
                     double(cache.slots()) * double(nemochonk::kExpertBytes) / double(1u << 20),
                     100.0 * cache.slots() / double(nemochonk::ExpertSlru::kMaxSlots), int(opt.advise),
                     prewarm_name[int(opt.prewarm)]);
    }

    ~NemoChonkGraph() override {
        prewarm_thread = {};   // stops and joins
        if (!dev) return;
        (void)drain_both();   // an error has nowhere to go from here
        h2d.reset();
        // Before any buffer goes: is every copy and kernel over? Each check runs, whatever the others say.
        const bool copies_done = l0_copy.close(), copy_q_idle = !copy_q || queue_idle(*copy_q), q_idle = queue_idle(dev->q);
        const bool peers_idle = ep_peers_idle();
        if (!copies_done || !copy_q_idle || !q_idle || !peers_idle || !close_ep_p2p()) quarantine();   // the peers' mappings stay open as well
        try {
            release_sampler_scratch();
            report_spec();
            prof_pf.report(stderr);
            prof_dec.report(stderr);
        } catch (...) {}
        const auto& st = cache.stats();
        const uint64_t lookups = st.hits + st.misses;
        char ahead[96] = "";   // misses counts la_hits too: the cache does not know of a guess
        if (lookahead_active() || la_prefetched > 0)
            std::snprintf(ahead, sizeof ahead, " la_prefetched=%llu la_hits=%llu la_wasted=%llu", (unsigned long long)la_prefetched,
                          (unsigned long long)la_hits, (unsigned long long)la_wasted);
        if (lookups > 0 && (cache.slots() > 0 || prof_dec.on))
            std::fprintf(stderr,
                         "[nemochonk] expert cache: slots=%d resident=%d hits=%llu misses=%llu evictions=%llu overflow=%llu "
                         "hit_rate=%.2f%% pcie_h2d_MiB=%.1f%s\n",
                         cache.slots(), cache.resident(), (unsigned long long)st.hits, (unsigned long long)st.misses,
                         (unsigned long long)st.evictions, (unsigned long long)st.overflow,
                         100.0 * double(st.hits) / double(lookups), double(h2d_bytes) / double(1u << 20), ahead);
        if (ep_active() && ep_lookups > 0)   // the line of one card, for the same readers
            std::fprintf(stderr,
                         "[nemochonk] expert cache: slots=%d resident=%d hits=%llu misses=0 evictions=0 overflow=0 "
                         "hit_rate=100.00%% pcie_h2d_MiB=0.0\n",
                         kEpExperts, kEpExperts, (unsigned long long)ep_lookups);
    }

    bool supports_sampling() const override { return true; }
    bool supports_json_schema() const override { return true; }
    int current_pos() const override { return cur_pos; }
    size_t total_vram_bytes() const override {
        size_t bytes = dev->total_vram_bytes;
        for (const EpPeer& p : ep_peers) bytes += p.dev->total_vram_bytes;
        return bytes;
    }
    int max_prefill_chunk() const override { return kMaxChunk; }
    // False: the mode is unchanged. No exception comes out of here; after a failure half-way through the weights the graph is unusable
    // (weights_lost), and every later call says so.
    bool set_quality_mode(int mode, int, float) override {
        if (mode != 0 && mode != 1) return false;
        if (weights_lost) return false;
        // Balanced reads chunks of 8 rows and more on the matrix engine, which wants the file layout. Between requests the staging buffer
        // is free. Lossless gives the same bits in either layout, so going back succeeds even when there is no room to pack.
        if (mode == 1 && !q8_planar.empty() && !relayout_q8_weights(/*planar=*/false)) return false;
        if (mode == 0 && opt.q8_fast && q8_planar.empty()) {
            const bool was_broken = broken;
            if (!relayout_q8_weights(/*planar=*/true) && (weights_lost || broken != was_broken)) return false;   // more than a refusal
        }
        lossless = mode == 0;
        hc.last_prompt_snapshot_len = 0;   // snapshots of the other mode have another key
        last_cut_len_ = 0;
        return true;
    }

    // ---- Host prefix cache -----------------------------------------------------------------------------------------
    hc_glue::GraphHostCache hc;
    void set_serve_mode(bool serve) override {
        hc.serve_mode = serve;
        hc.init("NemoChonk", 1);
        last_cut_len_ = 0;
    }
    bool supports_host_prefill() const override { return hc.active(1); }
    PrefillCacheStats last_prefill_stats() const override { return hc.last; }
    int32_t prefill_tokens(const int32_t* tokens, size_t n, int max_chunk) override { return nemochonk_prefill(tokens, n, max_chunk); }

    bool supports_mtp() const override { return mtp != nullptr; }
    int mtp_draft_count() const override { return mtp ? mtp->k : 0; }
    const char* spec_kind() const override { return mtp ? "nemochonk-mtp" : "none"; }
    void set_spec_stats(bool on) override { spec_stats = on; }
    void finish_request() override {
        if (!broken && !last_req_cancelled() && hc.active(1)) {
            const size_t prot = last_cut_len_ ? last_cut_len_ : hc.last_prompt_snapshot_len;   // issue #811
            double finish_keep_ms = 0.0;
            const double t0 = now_s();
            if (nemochonk_save_snapshot(/*next_tok=*/-1, prot)) finish_keep_ms = (now_s() - t0) * 1e3;
            hc.report_finish(current_pos(), finish_keep_ms, prot);
        }
        report_spec();
    }

    void reset() override {
        broken = true;   // until the state is known to be zero
        if (weights_lost) throw std::runtime_error("NemoChonk: a failed change of layout left the weights undefined; load the model again");
        hc.on_reset();   // the snapshots stay
        last_cut_len_ = 0;
        if (mtp) clear_spec();   // an aborted request never got to report_spec()
        drain();         // a failed step may have left copies behind
        half_copied = {};   // and no later copy may depend on its events
        half_read = {};
        ids_ready = sycl::event{};
        ep_latent_ready = sycl::event{};
        next_half = 0;
        next_la = 0;
        if (cache_unsure) {   // slots assigned by a failed step were perhaps never filled. Otherwise the weights stay
            cache.clear();
            cache_unsure = false;
        }
        if (state_elems > 0) dev->q.memset(d_state, 0, state_elems * sizeof(float));
        if (conv_elems > 0) dev->q.memset(d_conv_state, 0, conv_elems * sizeof(float));
        if (mtp) {
            dev->q.memset(mtp->h, 0, nemochonk::kEmbd * sizeof(float));
            mtp->pos = 0;
        }
        dev->q.wait_and_throw();
        cur_pos = 0;
        broken = false;
    }

    int32_t forward_chunk(const int32_t* tokens, int M, bool compute_logits) override {
        if (!tokens || M < 1 || M > kMaxChunk) throw std::invalid_argument("NemoChonk: chunk must hold 1..64 tokens");
        if (M > max_ctx - cur_pos)
            throw std::runtime_error("NemoChonk: context limit " + std::to_string(max_ctx) + " exceeded");
        for (int m = 0; m < M; ++m)
            if (tokens[m] < 0 || tokens[m] >= cfg.vocab_size) throw std::invalid_argument("NemoChonk: token id out of range");
        if (json_engine_ && json_engine_->stopped()) return -1;
        // The recurrent state advances block by block, so a step that failed half-way cannot be repeated.
        if (broken) throw std::runtime_error("NemoChonk: the last step failed; reset the sequence first");
        broken = true;
        int32_t next = -1;   // outlives the guard: a copy into it may be pending when a step fails
        DrainOnError guard(*this);
        VerifyScope scope(lossless);
        sycl::queue& q = dev->q;
        const ProfStep step(*this, M);

        q.memcpy(d_tokens, tokens, sizeof(int32_t) * size_t(M)).wait_and_throw();   // the caller may reuse its buffer
        run_trunk(M, /*snap=*/false);

        if (compute_logits) {
            const float* last = d_streams + size_t(M - 1) * nemochonk::kStreams * nemochonk::kEmbd;
            ScopedProfSink sink(prof, "head");
            prof_emit(nemochonk::launch_hc_read_norm(q, last, hc_head_read, output_norm, d_cur, 1, nemochonk::kEmbd,
                                                     nemochonk::kRmsEps, hc_v2_active()));
            gemm(output, d_cur, d_logits, 1);
            if (logits_selection_active()) {
                next = sample_last_row_1rank(q, d_logits, cfg.vocab_size, cur_pos + M);
            } else {
                launch_argmax(q, d_logits, cfg.vocab_size, d_argmax);
                q.memcpy(&next, d_argmax, sizeof(next)).wait_and_throw();
            }
        }
        if (mtp) mtp_follow(M);
        drain();
        guard.armed = false;
        cur_pos += M;
        cache_unsure = false;
        broken = false;
        hc.on_tokens(1, tokens, M);
        return next;
    }

    // One speculative step. out_tokens gets the target's own greedy tokens, the ones a chain of one-token steps would give.
    void decode_step_mtp(int32_t cur_tok, int max_new, std::vector<int32_t>& out_tokens, int* out_drafted = nullptr,
                         int* out_accepted = nullptr, const std::vector<int32_t>* stop_ids = nullptr) override {
        if (out_drafted) *out_drafted = 0;
        if (out_accepted) *out_accepted = 0;
        out_tokens.clear();
        out_tokens.reserve(size_t(kMaxSpec) + 1);   // now: once the sequence has advanced nothing may throw
        if (max_new <= 0 || (json_engine_ && json_engine_->stopped())) return;
        const int P = cur_pos, k = mtp ? std::min({mtp->k, max_new - 1, max_ctx - P - 1}) : 0;
        // Without a predecessor's hidden state, or behind the target (after sampled tokens), the drafter has no input.
        if (k < 1 || P == 0 || logits_selection_active() || mtp->pos != P - 1) {
            out_tokens.assign(1, forward_chunk(&cur_tok, 1, true));
            if (mtp) ++mtp->steps, ++mtp->emitted;
            return;
        }
        if (cur_tok < 0 || cur_tok >= cfg.vocab_size) throw std::invalid_argument("NemoChonk: token id out of range");
        if (broken) throw std::runtime_error("NemoChonk: the last step failed; reset the sequence first");
        broken = true;
        std::array<int32_t, kMaxSpec + 1> toks{}, pred{};   // these outlive the guard, like `next` in forward_chunk
        float margin = 0.0f;                                // and so does this
        const Taus cont = tau_cont(), verify = tau_verify();
        int drafts = k;   // those the target sees: fewer when the drafter is not sure, perhaps none
        toks[0] = cur_tok;
        DrainOnError guard(*this);
        VerifyScope scope(true);   // every row must take the arithmetic of a one-token step
        sycl::queue& q = dev->q;
        ProfStep step(*this, prof_dec, 1);

        q.memcpy(d_tokens, toks.data(), sizeof(int32_t)).wait_and_throw();
        {
            Phase phase(*this, "mtp_draft");
            for (int i = 0; i < k; ++i) {
                const float tv = verify[size_t(i)], tc = i + 1 < k ? cont[size_t(i)] : 0.0f;   // no draft left to save after the last one
                const bool ask = tv > 0.0f || tc > 0.0f;
                mtp_draft(i, i + 1 == k, ask ? mtp->margin : nullptr);
                if (!ask) continue;
                q.memcpy(&margin, mtp->margin, sizeof margin).wait_and_throw();
                if (tv > 0.0f && margin < tv) {   // dropped. The slot it wrote does not depend on it: see mtp_resync below
                    drafts = i;
                    break;
                }
                if (tc > 0.0f && margin < tc) {   // this draft is still verified
                    drafts = i + 1;
                    break;
                }
            }
            if (drafts > 0) q.memcpy(toks.data() + 1, d_tokens + 1, sizeof(int32_t) * size_t(drafts)).wait_and_throw();
        }
        // A drafted stop token is never fed: the row before it already tells whether the target stops there.
        const auto is_stop = [&](int32_t id) {
            if (!stop_ids) return id == cfg.eos_id || id == cfg.eot_id;
            return std::find(stop_ids->begin(), stop_ids->end(), id) != stop_ids->end();
        };
        int M = 1;
        while (M <= drafts && !is_stop(toks[size_t(M)])) ++M;
        {
            HostTimer t(prof, "verify_target");
            run_trunk(M, /*snap=*/M > 1);   // d_tokens already holds [cur_tok | drafts]
            ScopedProfSink sink(prof, "head");
            prof_emit(nemochonk::launch_hc_read_norm(q, d_streams, hc_head_read, output_norm, d_cur, M, nemochonk::kEmbd,
                                                     nemochonk::kRmsEps, hc_v2_active()));
            gemm(output, d_cur, d_logits, M);
            if (opt.batched_argmax) {
                launch_argmax_batched(q, d_logits, M, cfg.vocab_size, d_argmax);   // a work-group per row, each as launch_argmax()
            } else {
                for (int m = 0; m < M; ++m) launch_argmax(q, d_logits + size_t(m) * size_t(cfg.vocab_size), cfg.vocab_size, d_argmax + m);
            }
            q.memcpy(pred.data(), d_argmax, sizeof(int32_t) * size_t(M)).wait_and_throw();
        }
        int a = 0;   // accepted drafts: the target keeps rows 0 .. a
        while (a + 1 < M && toks[size_t(a) + 1] == pred[size_t(a)]) ++a;
        if (a < M - 1) {
            Phase phase(*this, "gdp_rollback");
            prof_emit(q.memcpy(d_state, mtp->snap_state + size_t(a) * state_elems, state_elems * sizeof(float)));
            prof_emit(q.memcpy(d_conv_state, mtp->snap_conv + size_t(a) * conv_elems, conv_elems * sizeof(float)));
        }
        {
            // The first draft always runs, verified or not, and wrote slot P - 1 from (cur_tok, hidden state of P - 1). Slots
            // P .. P + a - 1 came from the drafter's own hidden states: write them again from the target's.
            // Later ones are not in use: the drafts of the next steps write them first.
            Phase phase(*this, "mtp_resync");
            mtp_capture(a + 1);
            if (a > 0) mtp_append(d_tokens + 1, mtp->h + nemochonk::kEmbd, a, P);
            mtp_keep_last(a + 1);
            mtp->pos = P + a;
        }
        drain();
        guard.armed = false;
        cur_pos = P + a + 1;
        cache_unsure = false;
        broken = false;
        hc.on_tokens(1, toks.data(), a + 1);   // the rows kept: cur_tok and the accepted drafts. Does not throw
        step.tokens = a + 1;
        ++mtp->steps;
        mtp->drafted += drafts;
        mtp->accepted += a;
        mtp->emitted += a + 1;
        out_tokens.assign(pred.begin(), pred.begin() + a + 1);
        if (out_drafted) *out_drafted = drafts;
        if (out_accepted) *out_accepted = a;
    }

private:
    size_t last_cut_len_ = 0;   // the cut of the current request, protected from its own later saves; 0: none
    nemochonk_hc::ThinkTailTokens think_tail_tokens_{};

    HostCacheKey hc_key() const noexcept {
        HostCacheKey key = hc_glue::make_key(/*q8_kv=*/false);
        key.quality_mode = lossless ? 0 : 1;
        key.has_mtp = mtp != nullptr;
        // This graph has no decode wire. What else can change the state or how it was computed; the other levers are read once, and the
        // cache does not outlive the graph.
        key.decode_wire_req = (!q8_planar.empty() ? 1 : 0) | (opt.mtp_hnorm_post ? 2 : 0) | (ep_active() ? 4 : 0);
        return key;
    }
    // One blob, on the master: the peers hold experts only.
    static constexpr int hc_ranks() noexcept { return 1; }
    sycl::queue& hc_queue(int /*r*/) { return dev->q; }
    void hc_copy(bool to_dev, void* dev_ptr, uint8_t* host_ptr, size_t bytes) {
        hc_glue::copy_slice_memcpy(hc_queue(0), to_dev, dev_ptr, host_ptr, bytes, /*vmm=*/false, nullptr, 0);
    }
    nemochonk_hc::Layout hc_layout(int pos, bool include_mtp) const noexcept {
        using namespace nemochonk;
        const auto attn = std::count_if(layers.begin(), layers.end(), [](const Layer& L) { return !L.recurrent; });
        return nemochonk_hc::compute_nemochonk_hc_layout(pos, static_cast<int>(attn), size_t(kHeadDim), size_t(kDsaDim), state_elems, conv_elems,
                                                         include_mtp, size_t(kEmbd));
    }
    // fn(card memory, offset in the blob, bytes) for every slice of hc_layout(pos, include_mtp).
    template <class Fn> void hc_visit(const nemochonk_hc::Layout& l, bool include_mtp, Fn&& fn) const {
        size_t base = 0;
        const auto emit = [&](void* p, const nemochonk_hc::Section& s) {
            if (s.bytes > 0) fn(p, base + s.offset, s.bytes);
        };
        for (const Layer& L : layers) {
            if (L.recurrent) continue;
            emit(L.kv_k, l.kv_k);
            emit(L.kv_v, l.kv_v);
            emit(L.kv_ix, l.kv_ix);
            base += l.layer_stride;
        }
        base = 0;   // the other offsets count from the start of the blob
        emit(d_state, l.state);
        emit(d_conv_state, l.conv_state);
        if (!include_mtp) return;
        emit(mtp->blk.kv_k, l.mtp_k);
        emit(mtp->blk.kv_v, l.mtp_v);
        emit(mtp->blk.kv_ix, l.mtp_ix);
        emit(mtp->h, l.mtp_h);
    }

    // hc_glue::save_snapshot for this graph. The entry holding the first protected_prefix_len tokens is never evicted to make room: the
    // new snapshot is skipped when the budget cannot hold both. HostCacheEntry::df2_valid_from, which only Qwen4 uses otherwise, says
    // whether the drafter's state is in the blob: it is not after sampled tokens, when the drafter has stopped following the target.
    bool nemochonk_save_snapshot(int32_t next_tok, size_t protected_prefix_len = 0, bool* already_present = nullptr) {
        if (already_present) *already_present = false;
        if (broken || weights_lost || last_req_cancelled() || !hc.active(1) || !hc.hist_ok) return false;
        const int pos = cur_pos;
        if (pos <= 0 || pos > max_ctx || size_t(pos) < hc.cache.min_tokens() || hc.hist.size() != size_t(pos)) return false;
        const bool mtp_saved = mtp && mtp->pos == pos - 1;
        const nemochonk_hc::Layout l = hc_layout(pos, mtp_saved);
        if (!l.ok || l.total_bytes == 0) return false;
        const HostCacheKey key = hc_key();
        HostCacheEntry entry;
        try {
            const size_t oversize = hc.cache.skips_oversize(), protect = hc.cache.skips_protected();
            if (!hc.cache.prepare_slot(key, hc.hist.data(), hc.hist.size(), l.total_bytes, next_tok, protected_prefix_len)) {
                if (already_present) *already_present = hc.cache.skips_oversize() == oversize && hc.cache.skips_protected() == protect;
                return false;
            }
            entry.key = key;
            entry.tokens = hc.hist;
            entry.next_tok = next_tok;
            entry.df2_valid_from = mtp_saved ? 1 : 0;
            entry.rank_blobs.resize(size_t(hc_ranks()));
            entry.rank_blobs[0].resize(l.total_bytes);
        } catch (const std::bad_alloc&) {
            return false;
        }
        with_host_cache_copy_batch(hc_queue(0), [&] {
            uint8_t* const blob = entry.rank_blobs[0].data();
            hc_visit(l, mtp_saved, [&](void* p, size_t off, size_t bytes) { hc_copy(/*to_dev=*/false, p, blob + off, bytes); });
        });
        try {
            return hc.cache.insert(std::move(entry), protected_prefix_len);
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    // The sequence becomes entry.tokens. After an exception it is undefined (broken): reset() it.
    void nemochonk_restore_snapshot(const HostCacheEntry& entry) {
        if (weights_lost) throw std::runtime_error("NemoChonk: a failed change of layout left the weights undefined; load the model again");
        broken = true;
        drain();
        if (entry.tokens.empty() || entry.tokens.size() > size_t(max_ctx))
            throw std::runtime_error("NemoChonk host cache: invalid cached prefix length");
        const int pos = static_cast<int>(entry.tokens.size());
        const bool restore_mtp = entry.df2_valid_from == 1;
        const nemochonk_hc::Layout l = hc_layout(pos, restore_mtp);
        if ((restore_mtp && !mtp) || !l.ok || entry.rank_blobs.size() != size_t(hc_ranks()) || entry.rank_blobs[0].count != l.total_bytes)
            throw std::runtime_error("NemoChonk host cache: snapshot layout mismatch");
        with_host_cache_copy_batch(hc_queue(0), [&] {
            uint8_t* const blob = const_cast<uint8_t*>(entry.rank_blobs[0].data());   // only read
            hc_visit(l, restore_mtp, [&](void* p, size_t off, size_t bytes) { hc_copy(/*to_dev=*/true, p, blob + off, bytes); });
        });
        hc.hist = entry.tokens;
        hc.hist_ok = true;
        cur_pos = pos;
        if (mtp) mtp->pos = restore_mtp ? pos - 1 : -1;   // -1: one token per step, until a reset
        if (cache_unsure) {   // as in reset(): a slot that a failed step assigned may never have been filled
            cache.clear();
            cache_unsure = false;
        }
        broken = false;
    }

    // hc_glue::prefill plus one snapshot at the cut before a think tail, which the next turn's prompt still contains.
    int32_t nemochonk_prefill(const int32_t* tokens, size_t n, int max_chunk) {
        hc.last = {};
        set_last_prefill_cancelled(false);
        last_cut_len_ = 0;
        // Clears both lengths on a cancel or an exception, so that finish_request() never protects a stale cut or prompt.
        struct CutGuard {
            size_t& cut;
            size_t& prompt;
            size_t prompt_len = 0;
            bool commit = false;
            ~CutGuard() {
                if (!commit) cut = 0;
                prompt = commit ? prompt_len : 0;
            }
        } cut_guard{last_cut_len_, hc.last_prompt_snapshot_len};
        if (!tokens || n == 0) return -1;
        if (broken) throw std::runtime_error("NemoChonk: the last step failed; reset the sequence first");
        const int cur = cur_pos;
        const size_t prev_prompt_len = cur == 0 ? 0 : hc.last_prompt_snapshot_len;
        if (n > size_t(std::max(0, max_ctx - cur))) throw std::runtime_error("NemoChonk: context limit " + std::to_string(max_ctx) + " exceeded");
        const size_t eff_chunk = size_t(std::clamp(max_chunk, 1, kMaxChunk));
        const size_t derived_cut = hc.active(1) && cur == 0
                                       ? nemochonk_hc::derive_nemochonk_think_cut(tokens, n, think_tail_tokens_, hc.cache.min_tokens())
                                       : 0;
        size_t restored = 0;
        int32_t next_tok = -1;
        // A cached greedy next_tok cannot stand in for a sampled or constrained pick: recompute the last row.
        const bool sampling = sampling_active() || json_active();
        const size_t lookup_n = sampling ? n - 1 : n;
        if (hc.active(1) && cur == 0 && lookup_n > 0) {
            if (const HostCacheEntry* hit = hc.cache.find_longest_prefix(hc_key(), tokens, lookup_n, /*touch=*/true,
                                                                         /*allow_exact_without_next=*/sampling)) {
                const double t0 = now_s();
                try {
                    nemochonk_restore_snapshot(*hit);
                } catch (...) {
                    try { reset(); } catch (...) {}
                    throw;
                }
                hc.last.restore_ms = (now_s() - t0) * 1e3;
                restored = hit->tokens.size();
                if (restored == n) {
                    if (cancel_requested()) {
                        set_last_prefill_cancelled(true);
                        hc.last.restored = restored;
                        return -1;
                    }
                    next_tok = hit->next_tok;
                }
            }
        }
        // Protect the cut only while its entry is there; otherwise finish_request() falls back to the prompt.
        if (derived_cut > 0 && restored == derived_cut) {
            last_cut_len_ = derived_cut;
        } else if (derived_cut > 0 && restored > derived_cut) {
            const HostCacheEntry* cut_hit = hc.cache.find_longest_prefix(hc_key(), tokens, derived_cut, /*touch=*/true,
                                                                         /*allow_exact_without_next=*/true);
            if (cut_hit && cut_hit->tokens.size() == derived_cut) last_cut_len_ = derived_cut;
        }
        cut_guard.prompt_len = cur == 0 ? restored : prev_prompt_len;
        if (restored < n) {
            const size_t cut = derived_cut > restored ? derived_cut : 0;
            size_t off = restored;
            bool cancelled = false;
            while (off < n && !(cancelled = cancel_requested())) {
                const size_t step = nemochonk_hc::next_prefill_chunk_len(off, n, eff_chunk, cut);
                next_tok = forward_chunk(tokens + off, static_cast<int>(step), off + step == n);
                off += step;
                if (cut > 0 && off == cut && size_t(cur_pos) == cut && !cancel_requested()) {
                    const double t0 = now_s();
                    bool already_present = false;
                    const bool saved = nemochonk_save_snapshot(/*next_tok=*/-1, /*protected_prefix_len=*/0, &already_present);
                    if (saved) hc.last.keep_ms += (now_s() - t0) * 1e3;
                    if (saved || already_present) cut_guard.prompt_len = last_cut_len_ = derived_cut;
                }
            }
            if (cancelled || cancel_requested()) {   // the second poll: an X during the last chunk
                // Rows [0, cur_pos) stay live on the card. No snapshot: its copy would delay the reply.
                set_last_prefill_cancelled(true);
                hc.last.restored = restored;
                hc.last.evaluated = off - restored;
                return -1;
            }
            // A sampled or constrained pick is never stored (next_tok = -1). A stopped schema engine has not advanced the sequence.
            if (hc.active(1) && size_t(cur_pos) == size_t(cur) + n) {
                const double t0 = now_s();
                bool already_present = false;
                const bool saved = nemochonk_save_snapshot(sampling ? -1 : next_tok, last_cut_len_, &already_present);
                if (saved) hc.last.keep_ms += (now_s() - t0) * 1e3;
                if (saved || already_present) cut_guard.prompt_len = size_t(cur_pos);
            }
        }
        hc.last.restored = restored;
        hc.last.evaluated = n - restored;
        if (!cancel_requested()) cut_guard.commit = true;
        return next_tok;
    }

    // Whether everything on q is over. A finished launch may still have an error of its own to report; that alone does not count.
    static bool queue_idle(sycl::queue& q) noexcept {
        try {
            q.wait();
            return true;
        } catch (...) {
            return false;
        }
    }
    // For the destructor, when the card may still be reading or writing: whatever a copy or a kernel can reach stays allocated until the
    // process ends. Freed host pages would be used again under a running copy.
    void quarantine() noexcept {
        std::fprintf(stderr,
                     "[nemochonk] the card did not confirm the end of its work: %.1f GiB of card memory and %.1f GiB of host memory stay allocated\n",
                     double(total_vram_bytes()) / double(1u << 30), double(ram_experts.count) / double(1u << 30));
        for (EpPeer& p : ep_peers) {   // all cards: a peer reaches the master's memory, and the master's copies read a peer's host rows
            (void)p.h_tables.release();
            (void)p.h_y.release();
            (void)p.dev.release();
        }
        ep_peers.clear();
        (void)h_ep_latent.release();
        ram_experts.ptr = nullptr;
        ram_experts.count = 0;
        (void)h_stage.release();
        (void)h_ids.release();
        (void)h_la.release();
        for (auto& t : h_tables) (void)t.release();
        if (copy_q) (void)new (std::nothrow) sycl::queue(*copy_q);   // one more reference, never dropped
        (void)dev.release();   // its queue, its context and every allocation on the card
    }

    // Card memory outside total_vram_bytes, for the length of a scope. ptr is null when the driver has none.
    struct TempDevice {
        DeviceContext& dev;
        uint8_t* ptr;
        TempDevice(DeviceContext& d, size_t bytes) : dev(d), ptr(bytes ? sycl::malloc_device<uint8_t>(bytes, d.dev, d.ctx) : nullptr) {}
        ~TempDevice() {
            if (!ptr) return;
            if (!queue_idle(dev.q)) {   // a kernel may still use it
                std::fprintf(stderr, "[nemochonk] the card's queue does not finish; a temporary copy stays allocated\n");
                return;
            }
            try { release(); } catch (...) {}
        }
        void release() {   // the queue must be idle
            if (uint8_t* p = std::exchange(ptr, nullptr)) sycl::free(p, dev.ctx);   // disarmed first: free may throw
        }
        TempDevice(const TempDevice&) = delete;
        TempDevice& operator=(const TempDevice&) = delete;
    };

    using Taus = std::array<float, size_t(kMaxSpec)>;   // one for each draft of a step
    static std::string tau_text(const Taus& taus) {
        std::string s;
        for (const float t : taus) {
            char one[32];
            std::snprintf(one, sizeof one, "%s%g", s.empty() ? "" : ",", double(t));
            s += one;
        }
        return s;
    }

    enum class Prewarm { Off, Mmap, Ram };
    struct Options {
        std::optional<size_t> vram_experts_mib;   // unset: auto
        bool xetile16 = true, prefetch = true, advise = true;
        bool direct_dma = false, direct_dma_set = false;   // unset: follows prewarm=ram
        Prewarm prewarm = Prewarm::Off;
        size_t stage_mb = 192;
        bool mtp = true, mtp_hnorm_post = true;
        bool q8_fast = true, gdp_fuse = true;
        bool ram_interleave = false, async_h2d = true, l0_h2d = true, q8_fuse = true, batched_argmax = true;
        bool down_retile = false, hc_fuse = true, fast_route = true;
        bool q8_v2 = true, gdp_v2 = true, hc_v2 = true;   // in effect: q8_v2_active() and so on
        bool h2d_pipelined = true;                        // in effect: h2d_pipe_active()
        bool ram_integrity = false, ram_verify_h2d = false;   // the first follows prewarm=ram when unset
        nemochonk::q8fast::Shadow shadow_head = nemochonk::q8fast::Shadow::q1;
        bool lookahead = false;      // in effect: lookahead_active() (opt-in: K=4 regressed -0.49%, K=1 +1.21% w/ +3.9% PCIe)
        int lookahead_k = 1;         // in effect: lookahead_cap() (best measured opt-in K)
        float mtp_conf_tau = 0.0f;   // in effect: conf_tau()
        Taus mtp_tau_cont{}, mtp_tau_verify{};   // in effect: tau_cont(), tau_verify()
        bool mtp_tau_cont_set = false;           // false: mtp_tau_cont is mtp_conf_tau throughout
        bool mqa_v2 = true;
        // Whether any draft needs its margin.
        bool mtp_tau_active() const {
            const auto on = [](float t) { return t > 0.0f; };
            return std::any_of(mtp_tau_cont.begin(), mtp_tau_cont.end(), on) || std::any_of(mtp_tau_verify.begin(), mtp_tau_verify.end(), on);
        }

        static Options from_env() {
            Options o;
            const auto text = [](const char* name) {
                const char* v = std::getenv(name);
                return std::string(v ? v : "");
            };
            const auto bad = [](const char* name, const std::string& v, const char* want) {
                return std::invalid_argument(std::string(name) + " must be " + want + " (got '" + v + "')");
            };
            // The whole text as a decimal number in [lo, hi], or an error.
            const auto number = [&](const char* name, const std::string& v, size_t lo, size_t hi, const char* want) {
                size_t n = 0;
                const auto [end, ec] = std::from_chars(v.data(), v.data() + v.size(), n);
                if (ec != std::errc{} || end != v.data() + v.size() || n < lo || n > hi) throw bad(name, v, want);
                return n;
            };
            const auto flag = [&](const char* name, bool unset) {
                const std::string v = text(name);
                return v.empty() ? unset : number(name, v, 0, 1, "0 or 1") == 1;
            };
            if (const std::string v = text("B70_NEMOCHONK_VRAM_EXPERTS_MIB"); !v.empty() && v != "auto")
                o.vram_experts_mib = number("B70_NEMOCHONK_VRAM_EXPERTS_MIB", v, 0, size_t(1) << 30, "auto, 0 or a number of MiB");
            if (const std::string v = text("B70_NEMOCHONK_PREWARM"); v == "mmap") o.prewarm = Prewarm::Mmap;
            else if (v == "ram") o.prewarm = Prewarm::Ram;
            else if (!v.empty() && v != "0") throw bad("B70_NEMOCHONK_PREWARM", v, "0, mmap or ram");
            o.xetile16 = flag("B70_NEMOCHONK_XETILE16", o.xetile16);
            o.prefetch = flag("B70_NEMOCHONK_PREFETCH", o.prefetch);
            o.direct_dma_set = !text("B70_NEMOCHONK_DIRECT_DMA").empty();
            o.direct_dma = flag("B70_NEMOCHONK_DIRECT_DMA", o.prewarm == Prewarm::Ram);
            o.advise = flag("B70_NEMOCHONK_ADVISE", o.advise);
            o.mtp = flag("B70_NEMOCHONK_MTP", o.mtp);
            o.mtp_hnorm_post = flag("B70_NEMOCHONK_MTP_HNORM_POST", o.mtp_hnorm_post);
            o.q8_fast = flag("B70_NEMOCHONK_Q8_FAST", o.q8_fast);
            o.gdp_fuse = flag("B70_NEMOCHONK_GDP_FUSE", o.gdp_fuse);
            o.ram_interleave = flag("B70_NEMOCHONK_RAM_INTERLEAVE", o.ram_interleave);
            o.async_h2d = flag("B70_NEMOCHONK_ASYNC_H2D", o.async_h2d);
            o.l0_h2d = flag("B70_NEMOCHONK_L0_H2D", o.l0_h2d);
            o.h2d_pipelined = flag("B70_NEMOCHONK_H2D_PIPELINED", o.h2d_pipelined);
            o.q8_fuse = flag("B70_NEMOCHONK_Q8_FUSE", o.q8_fuse);   // in effect: q8_fused()
            o.batched_argmax = flag("B70_NEMOCHONK_BATCHED_ARGMAX", o.batched_argmax);
            o.down_retile = flag("B70_NEMOCHONK_DOWN_RETILE", o.down_retile);
            o.hc_fuse = flag("B70_NEMOCHONK_HC_FUSE", o.hc_fuse);
            o.fast_route = flag("B70_NEMOCHONK_FAST_ROUTE", o.fast_route);
            o.q8_v2 = flag("B70_NEMOCHONK_Q8_V2", o.q8_v2);
            o.gdp_v2 = flag("B70_NEMOCHONK_GDP_V2", o.gdp_v2);
            o.hc_v2 = flag("B70_NEMOCHONK_HC_V2", o.hc_v2);
            o.ram_integrity = flag("B70_NEMOCHONK_RAM_INTEGRITY", o.prewarm == Prewarm::Ram);
            o.ram_verify_h2d = flag("B70_NEMOCHONK_RAM_VERIFY_H2D", o.ram_verify_h2d);
            if (const std::string v = text("B70_NEMOCHONK_MTP_SHADOW_HEAD"); !v.empty())
                o.shadow_head = static_cast<nemochonk::q8fast::Shadow>(number("B70_NEMOCHONK_MTP_SHADOW_HEAD", v, 0, 2, "0, 1 or 2"));
            if (const std::string v = text("B70_NEMOCHONK_STAGE_MB"); !v.empty())
                o.stage_mb = number("B70_NEMOCHONK_STAGE_MB", v, 8, 4096, "8 to 4096");
            o.lookahead = flag("B70_NEMOCHONK_LOOKAHEAD", o.lookahead);
            if (const std::string v = text("B70_NEMOCHONK_LOOKAHEAD_K"); !v.empty())
                o.lookahead_k = static_cast<int>(number("B70_NEMOCHONK_LOOKAHEAD_K", v, 0, nemochonk::kLaMax, "0 to 16"));
            // The whole of `item` as a finite number, 0 or more; -0 counts as 0.
            const auto tau = [](std::string_view item) -> std::optional<float> {
                float t = 0.0f;
                const auto [end, ec] = std::from_chars(item.data(), item.data() + item.size(), t);
                if (ec != std::errc{} || end != item.data() + item.size() || !std::isfinite(t) || t < 0.0f) return std::nullopt;
                return t == 0.0f ? 0.0f : t;
            };
            // 1 to kMaxSpec of them between commas; the last one also counts for the drafts after it. False when unset.
            const auto taus = [&](const char* name, Taus& out) {
                const std::string v = text(name);
                if (v.empty()) return false;
                std::string_view rest = v;
                size_t n = 0;
                for (bool more = true; more; ++n) {
                    const size_t comma = rest.find(',');
                    const std::optional<float> t = tau(rest.substr(0, comma));
                    if (!t || n == out.size()) throw bad(name, v, "1 to 5 finite numbers, 0 or more, with commas between them");
                    std::fill(out.begin() + std::ptrdiff_t(n), out.end(), *t);
                    more = comma != rest.npos;
                    if (more) rest.remove_prefix(comma + 1);
                }
                return true;
            };
            static_assert(kMaxSpec == 5);   // the text above
            if (const std::string v = text("B70_NEMOCHONK_MTP_CONF_TAU"); !v.empty()) {
                const std::optional<float> t = tau(v);
                if (!t) throw bad("B70_NEMOCHONK_MTP_CONF_TAU", v, "a finite number, 0 or more");
                o.mtp_conf_tau = *t;
            }
            o.mtp_tau_cont_set = taus("B70_NEMOCHONK_MTP_TAU_CONT", o.mtp_tau_cont);
            if (!o.mtp_tau_cont_set) o.mtp_tau_cont.fill(o.mtp_conf_tau);
            taus("B70_NEMOCHONK_MTP_TAU_VERIFY", o.mtp_tau_verify);
            o.mqa_v2 = flag("B70_NEMOCHONK_MQA_V2", o.mqa_v2);
            if (o.direct_dma && o.prewarm != Prewarm::Ram)
                throw std::invalid_argument(
                    "B70_NEMOCHONK_DIRECT_DMA=1 requires B70_NEMOCHONK_PREWARM=ram (file-backed mmap triggers Xe BCS CAT errors)");
            return o;
        }
    };

    // Threads that sleep until run() hands them tasks. Joined by the jthread destructors.
    class WorkerPool {
    public:
        explicit WorkerPool(int n) {
            for (int i = 0; i < n; ++i) threads.emplace_back([this](std::stop_token stop) { work(stop); });
        }
        // task(0) .. task(n - 1), each once, in any order; returns when all are done. If tasks throw, the
        // others still run and the first exception comes out here.
        template <class F> void run(size_t n, F&& task) {
            if (n == 0) return;
            std::unique_lock lock(mu);
            call = [](void* f, size_t i) { (*static_cast<std::remove_reference_t<F>*>(f))(i); };
            arg = &task;
            next = 0;
            count = left = n;
            wake.notify_all();
            done.wait(lock, [&] { return left == 0; });
            if (const std::exception_ptr e = std::exchange(error, nullptr)) std::rethrow_exception(e);
        }

    private:
        void work(std::stop_token stop) {
            std::unique_lock lock(mu);
            while (wake.wait(lock, stop, [&] { return next < count; })) {
                const size_t i = next++;
                lock.unlock();
                std::exception_ptr failed;
                try {
                    call(arg, i);
                } catch (...) {
                    failed = std::current_exception();
                }
                lock.lock();
                if (failed && !error) error = std::move(failed);
                if (--left == 0) done.notify_one();
            }
        }
        std::mutex mu;
        std::condition_variable_any wake;
        std::condition_variable done;
        void (*call)(void*, size_t) = nullptr;
        void* arg = nullptr;
        size_t next = 0, count = 0, left = 0;
        std::exception_ptr error;   // the first one of this run()
        std::vector<std::jthread> threads;   // last: they use everything above
    };

    struct HyperConn { float *read = nullptr, *mix = nullptr, *write = nullptr; };
    struct Layer {
        bool recurrent = false, moe = false, dense = false;
        HyperConn attn, ffn;
        float *attn_norm = nullptr, *ffn_norm = nullptr;
        DevWeight q, k, v, out;
        // GDP
        DevWeight gate, alpha, beta;
        float *conv = nullptr, *dt_b = nullptr, *a = nullptr, *ssm_norm = nullptr;
        float *state = nullptr, *conv_state = nullptr;
        // MQA + DSA
        DevWeight ix_k, ix_q, ix_proj;
        float *ix_k_norm = nullptr, *ix_k_norm_b = nullptr, *ix_q_norm = nullptr, *ix_q_norm_b = nullptr;
        uint16_t *kv_k = nullptr, *kv_v = nullptr, *kv_ix = nullptr;
        // Dense FFN, or the shared expert of a MoE block
        DevWeight up, down;
        // Latent MoE
        float *moe_read = nullptr, *pre_exp_norm = nullptr, *routed_norm = nullptr, *exp_bias = nullptr;
        DevWeight router, latent_down, latent_up;
        const uint8_t *up_exps = nullptr, *down_exps = nullptr;   // [512] slices in the graph's own mapping
        const MappedFile *up_file = nullptr, *down_file = nullptr;   // null once the bank is in memory (prewarm=ram)
        bool interleaved_exps = false;   // expert e at up_exps + e * kExpertBytes, its down half right behind its up half
        int moe_index = -1;   // 0..27
    };

    ModelConfig cfg;
    Options opt;
    std::vector<std::unique_ptr<MappedFile>> expert_files;   // the caller's GGUFFile dies after load
    size_t host_expert_bytes = 0;
    std::vector<Layer> layers;
    DevWeight tok_embd, output;
    // The weights pack_q8_weights() has put in planar order. Their DevWeight still says Q8_0, so only gemm() and the shadow
    // head may read them.
    std::unordered_set<const uint8_t*> q8_planar;
    float *hc_head_read = nullptr, *output_norm = nullptr;
    int max_ctx = 0, cur_pos = 0;
    bool lossless = true, broken = false;
    bool weights_lost = false;   // a change of layout failed half-way
    bool ram_interleaved = false;

    // Declared before the host staging buffers: the destructor waits for the queues before any of them goes.
    std::unique_ptr<DeviceContext> dev;   // of several cards, the master
    std::optional<sycl::queue> copy_q;   // B70_NEMOCHONK_PREFETCH: in order, same context as dev->q
    // Ordinary pageable host memory on page boundaries. A copy from or into it is finished only once its event is.
    static constexpr std::align_val_t kHostAlign{4096};
    struct HostFree {
        void operator()(void* p) const noexcept { ::operator delete(p, kHostAlign); }
    };
    template <class T> using HostPages = std::unique_ptr<T[], HostFree>;
    template <class T> static HostPages<T> alloc_host(size_t n) {
        static_assert(std::is_trivially_copyable_v<T> && std::is_trivially_destructible_v<T>);
        const size_t page = static_cast<size_t>(kHostAlign), bytes = (n * sizeof(T) + page - 1) / page * page;
        return HostPages<T>(static_cast<T*>(::operator new(bytes, kHostAlign)));
    }

    // The drafter. E = kEmbd.
    struct MtpState {
        std::unique_ptr<GGUFFile> file;   // until upload_mtp() is done
        int k = 0;     // drafts per step, 1 .. kMaxSpec
        int pos = 0;   // slots in use: cur_pos - 1 while it follows the target
        Layer blk;     // no hyper-connections and no file-backed experts
        DevWeight eh_proj;
        float *enorm = nullptr, *hnorm = nullptr, *head_norm = nullptr;
        uint32_t* experts = nullptr;   // [1 + kExperts] slots: a zeroed one for a failed ranking, then expert e in slot e + 1
        nemochonk::ExpertJob* jobs = nullptr;       // [10] constant: row 0, output = rank
        nemochonk::ExpertGroup* groups = nullptr;   // [10] one job each, written by the router
        float *snap_state = nullptr, *snap_conv = nullptr;   // [k][all layers]: the recurrent state after row m
        float* x = nullptr;         // [E] the residual stream of a draft
        float* h = nullptr;         // [1 + kMaxChunk][E] hnorm(hidden state): of the last token kept, then of this chunk
        float* chained = nullptr;   // [E] the same of the previous draft
        nemochonk::q8fast::Shadow shadow_mode = nemochonk::q8fast::Shadow::off;   // off: drafts use the whole head
        uint8_t* shadow = nullptr;
        uint32_t* shadow_kept = nullptr;   // [q8fast::kMaxKeep] the bands a draft computes exactly
        float* margin = nullptr;           // [1] with a positive MTP_CONF_TAU, _TAU_CONT or _TAU_VERIFY and a shadow head only
        long long steps = 0, drafted = 0, accepted = 0, emitted = 0;   // of this request
    };
    std::unique_ptr<MtpState> mtp;
    bool spec_stats = false;

    size_t state_elems = 0, conv_elems = 0;
    float *d_state = nullptr, *d_conv_state = nullptr;
    int32_t *d_tokens = nullptr, *d_argmax = nullptr, *d_ids = nullptr, *d_topk = nullptr;
    float *d_streams = nullptr, *d_cur = nullptr, *d_out = nullptr, *d_shortcut = nullptr, *d_logits = nullptr;
    float *d_raw = nullptr, *d_mixed = nullptr, *d_part = nullptr, *d_beta = nullptr, *d_alpha = nullptr;
    float *d_inner = nullptr, *d_gate = nullptr;
    float *d_ix = nullptr, *d_ix_w = nullptr, *d_scores = nullptr;
    float *d_ff = nullptr, *d_router = nullptr, *d_wts = nullptr, *d_latent = nullptr, *d_h = nullptr, *d_y = nullptr;
    uint8_t *d_stage = nullptr, *d_tables = nullptr;
    int half_slots = 0, score_rows = 1;
    HostPages<uint8_t> h_stage;    // only with DIRECT_DMA=0
    // Jobs, groups and cache slots of one MoE step, packed for one copy. Two, so that the plan of a block never writes what the card may
    // still read for the block before.
    std::array<HostPages<uint8_t>, 2> h_tables;
    size_t next_tables = 0;
    HostPages<int32_t> h_ids;
    // Two or four cards. Rank 0 is `dev`, rank r is ep_peers[r - 1].
    static constexpr int kEpExperts = nemochonk::kMoeLayers * nemochonk::kExperts;
    static_assert(nemochonk::ep::kMaxChunk == kMaxChunk);
    struct EpPeer {
        std::unique_ptr<DeviceContext> dev;
        uint32_t* d_experts = nullptr;   // [28][count] slots of kExpertDwords, [up | down] each like d_cache
        uint8_t* d_tables = nullptr;
        float *d_latent = nullptr, *d_h = nullptr, *d_y = nullptr;   // d_y: only without peer access
        // The master's d_ep_io in this card's context, while ep_p2p. p2p_base is what Level Zero has to close.
        void* p2p_base = nullptr;
        const float* p2p_latent = nullptr;
        float* p2p_y = nullptr;
        HostPages<uint8_t> h_tables;
        HostPages<float> h_y;   // only without peer access
    };
    int ep_world = 1;
    std::vector<EpPeer> ep_peers;
    nemochonk::ep::EpPartition ep_part;
    bool ep_p2p = false;
    uint32_t* d_ep_experts = nullptr;   // the master's own share
    // One allocation for d_latent and d_y, so that a peer needs one mapping.
    static constexpr size_t kEpLatentBytes = size_t(kMaxChunk) * nemochonk::kLatent * sizeof(float);
    static constexpr size_t kEpYBytes = kEpLatentBytes * nemochonk::kExpertsUsed;
    static constexpr size_t ep_y_offset = (kEpLatentBytes + 63) / 64 * 64, kEpIoBytes = ep_y_offset + kEpYBytes;
    uint8_t* d_ep_io = nullptr;
    HostPages<float> h_ep_latent;   // only without peer access
    sycl::event ep_latent_ready;    // d_latent of the current block
    uint64_t ep_lookups = 0;        // experts used, counted like the hits and misses of the cache
    HostPages<nemochonk::LaRead> h_la;   // [1] the h2d thread's copy of a guess; only with B70_NEMOCHONK_LOOKAHEAD
    static constexpr size_t kMaxJobs = size_t(kMaxChunk) * nemochonk::kExpertsUsed;
    static constexpr size_t kTableBytes = kMaxJobs * (sizeof(nemochonk::ExpertJob) + sizeof(nemochonk::ExpertGroup)) +
                                          nemochonk::kExperts * sizeof(int32_t);

    // Expert cache. d_cache: cache.slots() x kExpertBytes, [up | down] each.
    uint32_t* d_cache = nullptr;
    nemochonk::ExpertSlru cache;
    bool cache_unsure = false;   // a step that assigned slots has not finished yet
    uint64_t h2d_bytes = 0;
    std::array<std::array<bool, nemochonk::kExperts>, nemochonk::kMoeLayers> advised{};
    // The staging halves take turns, across layers too. A half is written again only after its reader has finished.
    size_t next_half = 0;
    std::array<sycl::event, 2> half_copied, half_read;
    sycl::event ids_ready;   // the routing of the current block
    // B70_NEMOCHONK_LOOKAHEAD. The guess belongs to the h2d thread while it has a job, like the counters.
    // Where the guesses are on the card: d_raw, behind the rows of a step that may have one. While such a step runs, d_raw is written by
    // gdp() and attention(), M rows of at most kGdpChannels, all before kLaBase; mtp_input() uses it between trunk passes, and for the
    // drafts of a step stays before kLaBase as well. Longer steps write all of it, but have no guess, and none outlives its step.
    static_assert(nemochonk::kLaEnd <= size_t(kMaxChunk) * nemochonk::kGdpChannels);
    static_assert(size_t(kMaxSpec) * 2 * nemochonk::kEmbd <= nemochonk::kLaBase && nemochonk::kHeads * nemochonk::kHeadDim <= nemochonk::kGdpChannels);
    nemochonk::LaScratch* la_scratch(size_t which) const {
        if ((reinterpret_cast<uintptr_t>(d_raw) & 63u) != 0)
            throw std::logic_error("NemoChonk: d_raw must be 64-byte aligned for lookahead scratch aliasing");
        return reinterpret_cast<nemochonk::LaScratch*>(d_raw + nemochonk::kLaBase) + which;
    }
    size_t next_la = 0;   // which of the two
    nemochonk::LookaheadState la_state;
    uint64_t la_prefetched = 0, la_hits = 0, la_wasted = 0;   // the first is the sum of the others once nothing is under way
    // One MoE step: the experts in use, those in the cache first, and where each one's jobs and groups start.
    using Use = nemochonk::ExpertUse;
    std::array<Use, nemochonk::kExperts + 1> uses;
    std::array<int, nemochonk::kExperts> first_job;
    std::array<int, kMaxJobs> next_job;

    static constexpr int kCopyWorkers = 8;
    std::optional<WorkerPool> pool;

    // The owner of copy_q and l0_copy uses them alone: the h2d thread while it has a job, else the caller.
    nemochonk::L0CopyList l0_copy;

    // B70_PROF=1. prof is the running step's accumulator, or null.
    ProfAccum prof_pf{"nemochonk_pf"}, prof_dec{"nemochonk_dec"};
    ProfAccum* prof = nullptr;
    using Clock = std::chrono::steady_clock;
    static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }
    struct ProfStep {
        NemoChonkGraph& g;
        int tokens;
        Clock::time_point t0;
        ProfStep(NemoChonkGraph& graph, int M) : ProfStep(graph, M > 1 ? graph.prof_pf : graph.prof_dec, M) {}
        ProfStep(NemoChonkGraph& graph, ProfAccum& a, int M) : g(graph), tokens(M) {
            if (!a.on) return;
            a.pending.clear();   // of a step that failed
            g.prof = &a;
            t0 = Clock::now();
        }
        ~ProfStep() {
            if (!g.prof) return;
            try {   // collect() allocates; a lost sample must not end the process
                if (!g.broken) g.prof->collect(ms_since(t0), tokens);
            } catch (...) {}
            g.prof = nullptr;
        }
        ProfStep(const ProfStep&) = delete;
        ProfStep& operator=(const ProfStep&) = delete;
    };
    struct HostTimer {
        ProfAccum* acc;
        const char* label;
        Clock::time_point t0;
        HostTimer(ProfAccum* a, const char* l) : acc(a), label(l) { if (acc) t0 = Clock::now(); }
        ~HostTimer() {
            if (!acc) return;
            try { acc->add_host(label, ms_since(t0)); } catch (...) {}
        }
        HostTimer(const HostTimer&) = delete;
        HostTimer& operator=(const HostTimer&) = delete;
    };

    // Everything launched while a Phase lives counts under its name, also in the functions the drafter shares with the
    // target; its wall time is a host row of the same name.
    const char* prof_phase = nullptr;
    const char* label(const char* own) const { return prof_phase ? prof_phase : own; }
    struct Phase {
        NemoChonkGraph& g;
        HostTimer timer;
        ScopedProfSink sink;
        Phase(NemoChonkGraph& graph, const char* name) : g(graph), timer(graph.prof, name), sink(graph.prof, name) {
            g.prof_phase = name;
        }
        ~Phase() { g.prof_phase = nullptr; }
        Phase(const Phase&) = delete;
        Phase& operator=(const Phase&) = delete;
    };

    // Prewarm. The buffer replaces the mappings; its thread is behind it, so it ends before anything it reads.
    PageAlignedBuffer<uint8_t> ram_experts;
    // One digest for each up or down half of an expert, in the order of ram_experts. Only prewarm=ram with interleave keeps the two halves
    // of an expert together, but a half is one piece in either layout. Written by the constructor alone.
    ram_integrity::SlabDigestTable ram_digests;
    std::jthread prewarm_thread;

    // ---- Load ------------------------------------------------------------------------------------------------------

    // What the target and the drafter file must agree on with the kernels.
    static void validate_hparams(const GGUFFile& g, int blocks) {
        using namespace nemochonk;
        auto want = [&](const char* key, int64_t expected) {
            const auto it = g.meta_i.find("nemochonk." + std::string(key));
            if (it == g.meta_i.end() || it->second != expected)
                throw std::runtime_error("NemoChonk: nemochonk." + std::string(key) + " must be " + std::to_string(expected) +
                                         " (got " + (it == g.meta_i.end() ? "none" : std::to_string(it->second)) + ")");
        };
        auto want_f = [&](const char* key, float expected) {
            const auto it = g.meta_f.find("nemochonk." + std::string(key));
            if (it == g.meta_f.end() || static_cast<float>(it->second) != expected)
                throw std::runtime_error("NemoChonk: unexpected nemochonk." + std::string(key));
        };
        want("block_count", blocks);
        want("embedding_length", kEmbd);
        want("attention.head_count", kHeads);
        want("attention.key_length", kHeadDim);
        want("attention.value_length", kHeadDim);
        want("hyper_connection.count", kStreams);
        want("expert_count", kExperts);
        want("expert_used_count", kExpertsUsed);
        want("expert_shared_count", 1);
        want("expert_weights_norm", 1);
        want("expert_gating_func", 2);
        want("moe_latent_size", kLatent);
        want("attention.indexer.head_count", kDsaHeads);
        want("attention.indexer.key_length", kDsaDim);
        want("attention.indexer.top_k", kDsaTopK);
        want("ssm.conv_kernel", kConvKernel);
        want("ssm.group_count", kGdpHeads);
        want("ssm.state_size", kGdpKey);
        want("ssm.inner_size", kGdpInner);
        want_f("expert_weights_scale", kRoutedScale);
        want_f("attention.layer_norm_rms_epsilon", kRmsEps);
        want_f("attention.layer_norm_epsilon", kLnEps);
        const auto space = g.meta_s.find("nemochonk.router_bias_space");
        if (space == g.meta_s.end() || space->second != "score")
            throw std::runtime_error("NemoChonk: router_bias_space must be 'score'");
    }

    void validate_metadata(const GGUFFile& g) const {
        using namespace nemochonk;
        if (cfg.arch != "nemochonk") throw std::invalid_argument("NemoChonkGraph requires the nemochonk architecture");
        if (cfg.vocab_size <= 0) throw std::runtime_error("NemoChonk: the GGUF has no vocabulary size");
        if (cfg.nextn_predict_layers != 0)
            throw std::runtime_error("NemoChonk: this is an MTP file, not the 40-block target model");
        validate_hparams(g, kTrunkBlocks);
        if (cfg.n_ff != 12288 || cfg.expert_ff_len != kExpertFF)
            throw std::runtime_error("NemoChonk: unexpected feed-forward sizes");
        const auto split = g.meta_i.find("split.tensors.count");
        if (split != g.meta_i.end() && split->second != static_cast<int64_t>(g.tensors.size()))
            throw std::runtime_error("NemoChonk: found " + std::to_string(g.tensors.size()) + " of " +
                                     std::to_string(split->second) + " tensors; a GGUF shard is missing");
    }

    static constexpr int kTrunkBlocks = 40;
    static int64_t per_block(const GGUFFile& g, const char* key, int il, int blocks = kTrunkBlocks) {
        const auto it = g.meta_ia.find("nemochonk." + std::string(key));
        if (it == g.meta_ia.end() || it->second.size() != size_t(blocks))
            throw std::runtime_error("NemoChonk: nemochonk." + std::string(key) + " must list " + std::to_string(blocks) +
                                     " blocks");
        return it->second[static_cast<size_t>(il)];
    }

    // Checks tensors of one file by name, shape and type and, with upload, places them on the card.
    struct Loader {
        NemoChonkGraph& graph;
        const GGUFFile& g;
        bool upload;
        std::vector<uint8_t> stage;
        size_t seen = 0;

        Loader(NemoChonkGraph& owner, const GGUFFile& file, bool place)
            : graph(owner), g(file), upload(place), stage(place ? size_t(16) << 20 : 0) {}

        const TensorInfo& check(const std::string& name, uint64_t n0, uint64_t n1, uint64_t n2, bool type_ok_f32,
                                bool type_ok_q8, bool type_ok_mx) {
            const TensorInfo& t = g.require(name);
            const bool type_ok = (type_ok_f32 && t.type == GGML_F32) || (type_ok_q8 && t.type == GGML_Q8_0) ||
                                 (type_ok_mx && t.type == GGML_MXFP4);
            if (!type_ok || !t.host_ptr || t.ne[0] != n0 || t.ne[1] != n1 || t.ne[2] != n2 || t.ne[3] != 1 ||
                t.nbytes != ggml_row_bytes(t.type, n0) * n1 * n2)
                throw std::runtime_error("NemoChonk: tensor " + name + " has type " + ggml_type_name(t.type) + " and shape [" +
                                         std::to_string(t.ne[0]) + "," + std::to_string(t.ne[1]) + "," +
                                         std::to_string(t.ne[2]) + "], expected [" + std::to_string(n0) + "," +
                                         std::to_string(n1) + "," + std::to_string(n2) + "]");
            ++seen;
            return t;
        }
        void matrix(DevWeight& w, const std::string& name, int K, int N) {
            const TensorInfo& t = check(name, uint64_t(K), uint64_t(N), 1, true, true, false);
            if (upload) w = graph.dev->upload_weight(t, stage, t.file_ptr);
        }
        void floats(float*& p, const std::string& name, int n0, int n1 = 1) {
            const TensorInfo& t = check(name, uint64_t(n0), uint64_t(n1), 1, true, false, false);
            if (upload) {
                p = graph.dev->alloc_dev<float>(size_t(n0) * size_t(n1));
                graph.dev->upload_bytes_staged(reinterpret_cast<uint8_t*>(p), t.host_ptr, t.nbytes, stage, t.file_ptr);
            }
        }
        const TensorInfo& experts(const std::string& name, int K, int N) {
            return check(name, uint64_t(K), uint64_t(N), uint64_t(nemochonk::kExperts), false, false, true);
        }
        void done() const {
            if (seen != g.tensors.size())
                throw std::runtime_error("NemoChonk: the GGUF has " + std::to_string(g.tensors.size() - seen) +
                                         " tensors this graph does not use");
        }

        // Multi-query attention with its DSA indexer. p: "blk.<n>."
        void attention(Layer& L, const std::string& p) {
            using namespace nemochonk;
            matrix(L.q, p + "attn_q.weight", kEmbd, kHeads * kHeadDim);
            matrix(L.k, p + "attn_k.weight", kEmbd, kHeadDim);
            matrix(L.v, p + "attn_v.weight", kEmbd, kHeadDim);
            matrix(L.out, p + "attn_output.weight", kHeads * kHeadDim, kEmbd);
            matrix(L.ix_k, p + "indexer.attn_k.weight", kEmbd, kDsaDim);
            matrix(L.ix_q, p + "indexer.attn_q_b.weight", kEmbd, kDsaHeads * kDsaDim);
            matrix(L.ix_proj, p + "indexer.proj.weight", kEmbd, kDsaHeads);
            floats(L.ix_k_norm, p + "indexer.k_norm.weight", kDsaDim);
            floats(L.ix_k_norm_b, p + "indexer.k_norm.bias", kDsaDim);
            floats(L.ix_q_norm, p + "indexer.q_norm.weight", kEmbd);
            floats(L.ix_q_norm_b, p + "indexer.q_norm.bias", kEmbd);
        }
        // A latent MoE without its expert banks, and the shared expert.
        void moe(Layer& L, const std::string& p) {
            using namespace nemochonk;
            floats(L.pre_exp_norm, p + "ffn_pre_exp_norm.weight", kEmbd);
            floats(L.routed_norm, p + "ffn_routed_norm.weight", kLatent);
            floats(L.exp_bias, p + "exp_probs_b.bias", kExperts);
            matrix(L.router, p + "ffn_gate_inp.weight", kEmbd, kExperts);
            matrix(L.latent_down, p + "ffn_latent_down.weight", kEmbd, kLatent);
            matrix(L.latent_up, p + "ffn_latent_up.weight", kLatent, kEmbd);
            matrix(L.up, p + "ffn_up_shexp.weight", kEmbd, kExpertFF);
            matrix(L.down, p + "ffn_down_shexp.weight", kExpertFF, kEmbd);
        }
    };

    // Walks every tensor of the model. upload = false only checks; upload = true also places it.
    void load(const GGUFFile& g, bool upload) {
        using namespace nemochonk;
        Loader io(*this, g, upload);
        auto matrix = [&](DevWeight& w, const std::string& name, int K, int N) { io.matrix(w, name, K, N); };
        auto floats = [&](float*& p, const std::string& name, int n0, int n1 = 1) { io.floats(p, name, n0, n1); };
        auto bank = [&](const uint8_t*& p, const MappedFile*& file, const std::string& name, int K, int N) {
            const TensorInfo& t = io.experts(name, K, N);
            if (upload) p = own_mapping(t, file);
        };

        matrix(tok_embd, "token_embd.weight", kEmbd, cfg.vocab_size);
        matrix(output, "output.weight", kEmbd, cfg.vocab_size);
        require_embed_lookup_supported("token_embd.weight", g.require("token_embd.weight").type);
        floats(output_norm, "output_norm.weight", kEmbd);
        floats(hc_head_read, "hc_head_read.weight", kStreams);
        layers.resize(kTrunkBlocks);
        int n_moe = 0;
        for (int il = 0; il < kTrunkBlocks; ++il) {
            Layer& L = layers[static_cast<size_t>(il)];
            const std::string p = "blk." + std::to_string(il) + ".";
            const int64_t kv = per_block(g, "attention.head_count_kv", il);
            const int64_t ff = per_block(g, "feed_forward_length", il);
            const int64_t ex = per_block(g, "expert_feed_forward_length", il);
            if ((kv != 0 && kv != 1) || (ff != 0 && ff != cfg.n_ff) || (ex != 0 && ex != kExpertFF) || (ff && ex))
                throw std::runtime_error("NemoChonk: unsupported layout of block " + std::to_string(il));
            L.recurrent = kv == 0;
            L.moe = ex > 0;
            L.dense = ff > 0;
            if (L.moe) L.moe_index = n_moe++;
            auto hyper = [&](HyperConn& h, const std::string& part) {
                floats(h.read, p + "hc_" + part + "_read.weight", kStreams);
                floats(h.mix, p + "hc_" + part + "_mix.weight", kStreams, kStreams);
                floats(h.write, p + "hc_" + part + "_write.weight", kStreams);
            };
            hyper(L.attn, "attn");
            floats(L.attn_norm, p + "attn_norm.weight", kEmbd);
            if (L.recurrent) {
                matrix(L.q, p + "attn_q.weight", kEmbd, kGdpQ);
                matrix(L.k, p + "attn_k.weight", kEmbd, kGdpK);
                matrix(L.v, p + "attn_v.weight", kEmbd, kGdpV);
                matrix(L.gate, p + "attn_gate.weight", kEmbd, kGdpInner);
                matrix(L.out, p + "attn_output.weight", kGdpInner, kEmbd);
                matrix(L.alpha, p + "ssm_alpha.weight", kEmbd, kGdpHeads);
                matrix(L.beta, p + "ssm_beta.weight", kEmbd, kGdpHeads * kGdpSteps);
                floats(L.conv, p + "ssm_conv1d.weight", kConvKernel, kGdpChannels);
                floats(L.dt_b, p + "ssm_dt.bias", kGdpHeads);
                floats(L.a, p + "ssm_a.weight", kGdpHeads);
                floats(L.ssm_norm, p + "ssm_norm.weight", kGdpInner);
            } else {
                io.attention(L, p);
            }
            if (!L.moe && !L.dense) continue;
            hyper(L.ffn, "ffn");
            floats(L.ffn_norm, p + "ffn_norm.weight", kEmbd);
            if (L.dense) {
                matrix(L.up, p + "ffn_up.weight", kEmbd, cfg.n_ff);
                matrix(L.down, p + "ffn_down.weight", cfg.n_ff, kEmbd);
                continue;
            }
            floats(L.moe_read, p + "hc_moe_read.weight", kStreams);
            io.moe(L, p);
            bank(L.up_exps, L.up_file, p + "ffn_up_exps.weight", kLatent, kExpertFF);
            bank(L.down_exps, L.down_file, p + "ffn_down_exps.weight", kExpertFF, kLatent);
        }
        if (n_moe != kMoeLayers)
            throw std::runtime_error("NemoChonk: expected " + std::to_string(kMoeLayers) + " MoE blocks, found " +
                                     std::to_string(n_moe));
        io.done();
    }

    // ---- Drafter load ----------------------------------------------------------------------------------------------

    // Every tensor of the drafter file. Its token_embd and output are the target's and are only compared.
    void load_mtp(const GGUFFile& g, bool upload) {
        using namespace nemochonk;
        MtpState& t = *mtp;
        Loader io(*this, g, upload);
        DrainOnError guard(*this);   // copies out of io.stage end before it goes
        guard.armed = upload;        // there is no device yet when only checking
        const std::string p = "blk.40.";
        for (const char* name : {"token_embd.weight", "output.weight"})
            io.check(name, uint64_t(kEmbd), uint64_t(cfg.vocab_size), 1, true, true, false);
        io.matrix(t.eh_proj, p + "nextn.eh_proj.weight", 2 * kEmbd, kEmbd);
        io.floats(t.enorm, p + "nextn.enorm.weight", kEmbd);
        io.floats(t.hnorm, p + "nextn.hnorm.weight", kEmbd);
        io.floats(t.head_norm, p + "nextn.shared_head_norm.weight", kEmbd);
        io.floats(t.blk.attn_norm, p + "attn_norm.weight", kEmbd);
        io.floats(t.blk.ffn_norm, p + "ffn_norm.weight", kEmbd);
        io.attention(t.blk, p);
        io.moe(t.blk, p);
        const TensorInfo& up = io.experts(p + "ffn_up_exps.weight", kLatent, kExpertFF);
        const TensorInfo& down = io.experts(p + "ffn_down_exps.weight", kExpertFF, kLatent);
        io.done();
        if (!upload) return;
        t.experts = dev->alloc_dev<uint32_t>(size_t(kExperts + 1) * kExpertDwords);
        dev->q.memset(t.experts, 0, kExpertBytes);
        pack_mtp_experts(up, t.experts, kExpertFF, kLatent, io.stage);
        pack_mtp_experts(down, t.experts + kUpDwords, kLatent, kExpertFF, io.stage);
        dev->q.wait_and_throw();
        guard.armed = false;
    }

    // [512][N][K] in file layout -> dst + (e + 1) * kExpertDwords in tiles. Goes through the host buffer (the card never
    // copies from a file mapping) and the staging halves, which nothing uses while loading. The caller holds a DrainOnError
    // over `host`.
    void pack_mtp_experts(const TensorInfo& t, uint32_t* dst, int N, int K, std::vector<uint8_t>& host) {
        using namespace nemochonk;
        static_assert(kUpBytes == kDownBytes);
        const size_t batch = std::min(host.size(), 2 * size_t(half_slots) * kExpertBytes) / kUpBytes;
        const uint64_t offset = uint64_t(t.host_ptr - t.file_ptr->data);
        sycl::queue& q = dev->q;
        for (size_t e = 0; e < size_t(kExperts); e += batch) {
            const size_t n = std::min(batch, size_t(kExperts) - e);
            t.file_ptr->read_at(host.data(), n * kUpBytes, offset + e * kUpBytes);
            q.memcpy(d_stage, host.data(), n * kUpBytes);
            for (size_t i = 0; i < n; ++i)
                launch_pack_xetile16_mxfp4(q, d_stage + i * kUpBytes, dst + (e + i + 1) * kExpertDwords, N, K);
            q.wait_and_throw();   // host and d_stage are reused
        }
    }

    // The drafter runs on the target's own copy of this tensor: same type and shape, and the same bytes at three places.
    static void require_tied(const GGUFFile& trunk, const GGUFFile& draft, const std::string& name) {
        constexpr size_t kSample = size_t(64) << 10;
        const TensorInfo &a = trunk.require(name), &b = draft.require(name);
        bool same = a.type == b.type && a.nbytes == b.nbytes && a.nbytes >= kSample && std::equal(a.ne, a.ne + 4, b.ne);
        if (same)
            for (const size_t at : {size_t(0), (a.nbytes - kSample) / 2, a.nbytes - kSample})
                same = same && std::memcmp(a.host_ptr + at, b.host_ptr + at, kSample) == 0;
        if (!same)
            throw std::runtime_error("NemoChonk: " + name + " of the MTP file differs from the target model's; the files do "
                                     "not belong together");
    }

    // Opens and checks the drafter file before a device is opened. B70_NEMOCHONK_MTP=0 leaves the graph without a drafter.
    void attach_mtp(const GGUFFile& trunk, const std::string& path, int spec_k) {
        using namespace nemochonk;
        if (spec_k < 1 || spec_k > kMaxSpec)
            throw std::invalid_argument("NemoChonk: draft depth must be 1.." + std::to_string(kMaxSpec) + " (got " +
                                        std::to_string(spec_k) + ")");
        if (!opt.mtp) {
            std::fprintf(stderr, "[nemochonk] B70_NEMOCHONK_MTP=0: the drafter %s is not used\n", path.c_str());
            return;
        }
        auto file = std::make_unique<GGUFFile>(path, GGUFFile::SingleFileOnly{});
        const GGUFFile& g = *file;
        constexpr int kBlk = kTrunkBlocks, kBlocks = kBlk + 1, kVocab = 262144;
        const auto arch = g.meta_s.find("general.architecture");
        if (arch == g.meta_s.end() || arch->second != "nemochonk")
            throw std::runtime_error("NemoChonk: " + path + " is not a nemochonk MTP file");
        validate_hparams(g, kBlocks);
        const auto scalar = [&](const char* key) {
            const auto it = g.meta_i.find("nemochonk." + std::string(key));
            return it == g.meta_i.end() ? int64_t(-1) : it->second;
        };
        if (scalar("nextn_predict_layers") != 1 || scalar("vocab_size") != kVocab || cfg.vocab_size != kVocab)
            throw std::runtime_error("NemoChonk: the MTP file needs one nextn block and a vocabulary of " +
                                     std::to_string(kVocab) + ", like the target");
        if (per_block(g, "attention.head_count_kv", kBlk, kBlocks) != 1 ||
            per_block(g, "expert_feed_forward_length", kBlk, kBlocks) != kExpertFF ||
            per_block(g, "feed_forward_length", kBlk, kBlocks) != 0)
            throw std::runtime_error("NemoChonk: unsupported layout of block 40 in the MTP file");
        mtp = std::make_unique<MtpState>();
        mtp->k = spec_k;
        load_mtp(g, /*upload=*/false);
        require_tied(trunk, g, "token_embd.weight");
        require_tied(trunk, g, "output.weight");
        mtp->file = std::move(file);
    }

    // The staging buffer for the length of a scope. One card has it for good; several have none, since it would take the place of experts.
    struct StageLoan {
        NemoChonkGraph& g;
        std::optional<TempDevice> tmp;
        explicit StageLoan(NemoChonkGraph& graph) : g(graph) {
            if (g.d_stage) return;
            tmp.emplace(*g.dev, 2 * size_t(g.half_slots) * nemochonk::kExpertBytes);
            if (!tmp->ptr) throw std::runtime_error("NemoChonk: the driver has no memory for a staging buffer");
            g.d_stage = tmp->ptr;
        }
        ~StageLoan() { if (tmp) g.d_stage = nullptr; }   // then tmp waits for the queue and frees it
        StageLoan(const StageLoan&) = delete;
        StageLoan& operator=(const StageLoan&) = delete;
    };

    // After alloc_scratch() (it borrows d_stage) and before alloc_expert_cache(). Also before pack_q8_weights(): the shadow head
    // is built from the file layout.
    void upload_mtp() {
        using namespace nemochonk;
        MtpState& t = *mtp;
        const size_t E = kEmbd, h_rows = 1 + size_t(kMaxChunk), k = size_t(t.k);
        const size_t kv_bytes = size_t(max_ctx) * size_t(2 * kHeadDim + kDsaDim) * sizeof(uint16_t);
        const size_t snap_bytes = k * (state_elems + conv_elems) * sizeof(float);
        const size_t table_bytes = size_t(kExpertsUsed) * (sizeof(ExpertJob) + sizeof(ExpertGroup));
        size_t dense = 0;
        for (const auto& [name, info] : t.file->tensors)
            if (name.starts_with("blk.") && info.type != GGML_MXFP4) dense += info.nbytes;
        const size_t need = dense + size_t(kExperts + 1) * kExpertBytes + kv_bytes + snap_bytes + table_bytes +
                            (h_rows + 2) * E * sizeof(float);
        const size_t used = dev->total_vram_bytes, limit = card_budget();
        if (!vram_alloc_fits(limit, used, need))
            throw std::runtime_error("NemoChonk: the drafter needs " + std::to_string(need >> 20) + " MiB of the card, " +
                                     std::to_string((limit > used ? limit - used : 0) >> 20) +
                                     " MiB are left; lower --ctx or drop --draft");
        if (opt.shadow_head != q8fast::Shadow::off) {   // only an optimization: without it drafts use the whole head
            const bool usable = output.ptr && output.type == GGML_Q8_0 && q8fast::shadow_shape_ok(opt.shadow_head, output.N, output.K) &&
                                output.nbytes == q8fast::q8_bytes(output.N, output.K);
            const size_t margin_extra = opt.mtp_tau_active() ? sizeof(float) : 0;   // t.shadow_mode is not set yet
            if (usable && vram_alloc_fits(limit, used, need + q8fast::shadow_bytes(opt.shadow_head, output.N, output.K) +
                                                           q8fast::kMaxKeep * sizeof(uint32_t) + margin_extra))
                t.shadow_mode = opt.shadow_head;
            else
                std::fprintf(stderr, "[nemochonk] shadow head off: %s\n",
                             usable ? "no room on the card" : "output.weight is not a Q8_0 matrix it supports");
        }
        {
            const StageLoan stage(*this);
            load_mtp(*t.file, /*upload=*/true);
        }
        t.blk.kv_k = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kHeadDim);
        t.blk.kv_v = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kHeadDim);
        t.blk.kv_ix = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kDsaDim);
        t.snap_state = dev->alloc_dev<float>(k * state_elems);
        t.snap_conv = dev->alloc_dev<float>(k * conv_elems);
        t.x = dev->alloc_dev<float>(E);
        t.h = dev->alloc_dev<float>(h_rows * E);
        t.chained = dev->alloc_dev<float>(E);
        t.jobs = dev->alloc_dev<ExpertJob>(kExpertsUsed);
        t.groups = dev->alloc_dev<ExpertGroup>(kExpertsUsed);
        std::array<ExpertJob, kExpertsUsed> jobs;
        std::array<ExpertGroup, kExpertsUsed> groups;
        DrainOnError guard(*this);   // the copies out of these two end before they go
        for (int r = 0; r < kExpertsUsed; ++r) {
            jobs[size_t(r)] = {0, 0, r};
            groups[size_t(r)] = {0, r, 1};
        }
        dev->q.memcpy(t.jobs, jobs.data(), sizeof jobs);
        dev->q.memcpy(t.groups, groups.data(), sizeof groups);
        if (t.shadow_mode != q8fast::Shadow::off) alloc_shadow();
        if (t.shadow_mode != q8fast::Shadow::off)
            q8fast::launch_shadow_build(dev->q, t.shadow_mode, output.ptr, t.shadow, output.N, output.K);
        dev->q.wait_and_throw();
        guard.armed = false;
        const std::string path = t.file->file.path;
        t.file.reset();
        std::fprintf(stderr,
                     "[nemochonk] mtp=%d spec=nemochonk-mtp(k=%d) hnorm_post=%d draft=%s: %.1f MiB on the card (dense %.2f, "
                     "%d experts %.2f, kv %.2f, rollback %.2f)\n",
                     t.k, t.k, int(opt.mtp_hnorm_post), path.c_str(), double(dev->total_vram_bytes - used) / double(1u << 20),
                     double(dense) / double(1u << 20), kExperts, double(kExperts) * double(kExpertBytes) / double(1u << 20),
                     double(kv_bytes) / double(1u << 20), double(snap_bytes) / double(1u << 20));
    }

    // The two buffers of the shadow head. When the driver has no memory for them, neither stays and drafts use the whole head. Every
    // other error propagates; the build and all launches are outside, so an execution error never ends up here.
    void alloc_shadow() {
        using namespace nemochonk;
        MtpState& t = *mtp;
        const size_t mark = dev->allocs.size(), used = dev->total_vram_bytes;
        const auto give_up = [&](const char* why) {
            t.shadow_mode = q8fast::Shadow::off;
            t.shadow = nullptr;
            t.shadow_kept = nullptr;
            t.margin = nullptr;
            dev->total_vram_bytes = used;
            while (dev->allocs.size() > mark) {   // no launch has seen them
                void* p = dev->allocs.back();
                dev->allocs.pop_back();
                sycl::free(p, dev->ctx);
            }
            std::fprintf(stderr, "[nemochonk] shadow head off: %s\n", why);
        };
        try {
            const bool need_margin = opt.mtp_tau_active();   // t.shadow_mode is active here
            dev->allocs.reserve(mark + (need_margin ? 3 : 2));   // so that alloc_dev() cannot fail between allocation and registration
            t.shadow = dev->alloc_dev<uint8_t>(q8fast::shadow_bytes(t.shadow_mode, output.N, output.K));
            t.shadow_kept = dev->alloc_dev<uint32_t>(q8fast::kMaxKeep);
            if (need_margin) t.margin = dev->alloc_dev<float>(1);
        } catch (const std::bad_alloc& e) {
            give_up(e.what());
        } catch (const std::runtime_error& e) {
            const std::string_view why = e.what();
            if (why.find("OOM") == why.npos && why.find("malloc_device") == why.npos) throw;
            give_up(e.what());
        }
    }

    // The matrices that may be in planar order. Not output.weight: it is as fast in the file layout (faster for 4 rows). Not token_embd (the
    // embedding lookup reads single rows of the file layout), and not the matrices of up to 512 rows, which launch_gemm() adds up in another
    // order (planar_shape_ok()).
    std::vector<const DevWeight*> planar_candidates() const {
        using namespace nemochonk;
        std::vector<const DevWeight*> v;
        const auto add = [&](const DevWeight& w) {
            if (w.ptr && w.type == GGML_Q8_0 && q8fast::planar_shape_ok(w.N, w.K) && w.nbytes == q8fast::q8_bytes(w.N, w.K)) v.push_back(&w);
        };
        const auto add_layer = [&](const Layer& L) {
            for (const DevWeight* w : {&L.q, &L.k, &L.v, &L.out, &L.gate, &L.alpha, &L.beta, &L.ix_k, &L.ix_q, &L.ix_proj, &L.up, &L.down,
                                       &L.router, &L.latent_down, &L.latent_up})
                add(*w);
        };
        for (const Layer& L : layers) add_layer(L);
        if (mtp) {
            add(mtp->eh_proj);
            add_layer(mtp->blk);
        }
        return v;
    }

    void pack_q8_weights() {
        if (opt.q8_fast && !relayout_q8_weights(/*planar=*/true) && (weights_lost || broken))
            throw std::runtime_error("NemoChonk: packing the Q8_0 weights failed on the card");   // a refusal leaves them in file order
    }

    // The candidates into planar order or back into the file layout, each in its own allocation, through one temporary copy: the staging
    // buffer, which is free outside a step, or memory of its own. False, with nothing changed, when neither is large enough or anything
    // fails before the first launch. False with weights_lost and broken set when it fails later: the weights are then undefined.
    bool relayout_q8_weights(bool planar) noexcept {
        try {
            return try_relayout_q8_weights(planar);
        } catch (const std::exception& e) {
            relayout_failed(e.what());
        } catch (...) {
            relayout_failed("unknown error");
        }
        return false;
    }
    void relayout_failed(const char* why) const noexcept {
        std::fprintf(stderr, "[nemochonk] q8_fast: the change of layout failed: %s; %s\n", why,
                     weights_lost ? "the weights are undefined, load the model again" : "the weights are unchanged");
    }
    bool try_relayout_q8_weights(bool planar) {
        using namespace nemochonk;
        std::vector<const DevWeight*> todo;
        size_t largest = 0, bytes = 0;
        for (const DevWeight* w : planar_candidates()) {
            if (is_planar(*w) == planar) continue;
            todo.push_back(w);
            largest = std::max(largest, w->nbytes);
        }
        if (todo.empty()) return true;
        if (const std::exception_ptr e = drain_both()) {   // the h2d thread and both queues: nothing reads the weights or the staging buffer
            broken = cache_unsure = true;                  // an earlier launch failed, so the sequence is unknown: reset() first
            std::rethrow_exception(e);
        }
        const bool staged = d_stage && largest <= 2 * size_t(half_slots) * kExpertBytes;   // several cards have no staging buffer
        const auto refuse = [&](const char* why) {
            std::fprintf(stderr, "[nemochonk] q8_fast: the weights stay in %s order: %s (%zu MiB needed)\n", planar ? "file" : "planar", why,
                         largest >> 20);
            return false;
        };
        if (!staged && !vram_alloc_fits(dev->vram_limit(), dev->total_vram_bytes, largest)) return refuse("no room for a temporary copy");
        TempDevice tmp(*dev, staged ? 0 : largest);
        uint8_t* const scratch = staged ? d_stage : tmp.ptr;
        if (!scratch) return refuse("the driver has no memory for a temporary copy");
        std::unordered_set<const uint8_t*> now_planar;   // now: after the first launch nothing here may allocate
        if (planar) {
            now_planar = q8_planar;
            for (const DevWeight* w : todo) now_planar.insert(w->ptr);
        }
        const bool was_broken = broken;
        weights_lost = broken = true;   // until every matrix is known to be whole
        DrainOnError guard(*this);      // after tmp, so an error drains the queue before tmp is freed
        for (const DevWeight* w : todo) {
            bytes += w->nbytes;
            dev->q.memcpy(scratch, w->ptr, w->nbytes);
            if (planar) q8fast::launch_planar_repack(dev->q, scratch, w->ptr, w->N, w->K);
            else        q8fast::launch_planar_unpack(dev->q, scratch, w->ptr, w->N, w->K);
        }
        dev->q.wait_and_throw();
        tmp.release();   // may throw, so before anything says that the weights are whole
        guard.armed = false;
        q8_planar.swap(now_planar);
        weights_lost = false;
        broken = was_broken;
        std::fprintf(stderr, "[nemochonk] q8_fast: %zu matrices, %.1f MiB in %s order\n", todo.size(), double(bytes) / double(1u << 20),
                     planar ? "planar" : "file");
        return true;
    }

    // The same bytes in a mapping this graph owns.
    const uint8_t* own_mapping(const TensorInfo& t, const MappedFile*& file) {
        if (!t.file_ptr) throw std::runtime_error("NemoChonk: expert tensor without a file: " + t.name);
        file = nullptr;
        for (const auto& f : expert_files)
            if (f->path == t.file_ptr->path) file = f.get();
        if (!file) {
            expert_files.push_back(std::make_unique<MappedFile>(t.file_ptr->path, /*random_access=*/true));
            file = expert_files.back().get();
            if (file->size != t.file_ptr->size) throw std::runtime_error("NemoChonk: GGUF changed during load: " + file->path);
        }
        host_expert_bytes += t.nbytes;
        return file->data + (t.host_ptr - t.file_ptr->data);
    }

    void alloc_state() {
        using namespace nemochonk;
        size_t n_rec = 0;
        for (const Layer& L : layers) n_rec += L.recurrent ? 1 : 0;
        state_elems = n_rec * kGdpStateElems;
        const size_t conv_layer = size_t(kConvKernel - 1) * kGdpChannels;
        conv_elems = n_rec * conv_layer;
        d_state = dev->alloc_dev<float>(state_elems);
        d_conv_state = dev->alloc_dev<float>(conv_elems);
        size_t r = 0;
        for (Layer& L : layers) {
            if (L.recurrent) {
                L.state = d_state + r * kGdpStateElems;
                L.conv_state = d_conv_state + r * conv_layer;
                ++r;
            } else {
                L.kv_k = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kHeadDim);
                L.kv_v = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kHeadDim);
                L.kv_ix = dev->alloc_dev<uint16_t>(size_t(max_ctx) * kDsaDim);
            }
        }
    }

    void alloc_scratch() {
        using namespace nemochonk;
        const size_t M = kMaxChunk, E = kEmbd;
        auto f = [&](size_t n) { return dev->alloc_dev<float>(n); };
        d_tokens = dev->alloc_dev<int32_t>(M);
        const size_t head_rows = mtp ? size_t(mtp->k) + 1 : 1;
        d_argmax = dev->alloc_dev<int32_t>(head_rows);
        d_streams = f(M * kStreams * E);
        d_cur = f(M * E);
        d_out = f(M * E);
        d_shortcut = f(M * E);
        d_logits = f(head_rows * size_t(cfg.vocab_size));
        d_raw = f(M * kGdpChannels);
        d_mixed = f(M * kGdpChannels);
        d_part = f(M * kGdpK);
        d_beta = f(M * kGdpHeads * kGdpSteps);
        d_alpha = f(M * kGdpHeads);
        d_inner = f(M * kHeads * kHeadDim);   // GDP output (1536) or attention output (4096)
        d_gate = f(M * kGdpInner);
        d_ix = f(M * kDsaHeads * kDsaDim);
        d_ix_w = f(M * kDsaHeads);
        d_topk = dev->alloc_dev<int32_t>(M * kDsaTopK);
        if (max_ctx > kDsaTopK) {   // 64 MiB of scores, at least one row
            score_rows = static_cast<int>(std::clamp<size_t>((size_t(16) << 20) / size_t(max_ctx), 1, M));
            d_scores = f(size_t(score_rows) * size_t(max_ctx));
        }
        d_ff = f(M * size_t(std::max(cfg.n_ff, kExpertFF)));
        d_router = f(M * kExperts);
        d_ids = dev->alloc_dev<int32_t>(M * kExpertsUsed);
        d_wts = f(M * kExpertsUsed);
        if (ep_active()) {   // side by side: see d_ep_io
            d_ep_io = dev->alloc_dev_aligned<uint8_t>(64, kEpIoBytes);
            d_latent = reinterpret_cast<float*>(d_ep_io);
            d_y = reinterpret_cast<float*>(d_ep_io + ep_y_offset);
        } else {
            d_latent = f(M * kLatent);
        }
        d_tables = dev->alloc_dev<uint8_t>(kTableBytes);
        d_h = f(M * kExpertsUsed * kExpertFF);
        if (!ep_active()) d_y = f(M * kExpertsUsed * kLatent);
        half_slots = static_cast<int>(std::clamp<size_t>((opt.stage_mb << 20) / kExpertBytes / 2, 1, kExperts));
        if (!ep_active()) d_stage = dev->alloc_dev<uint8_t>(2 * size_t(half_slots) * kExpertBytes);
        if (!opt.direct_dma && !ep_active()) h_stage = alloc_host<uint8_t>(2 * size_t(half_slots) * kExpertBytes);
        h_ids = alloc_host<int32_t>(M * kExpertsUsed);
        if (opt.prefetch && opt.async_h2d && opt.lookahead && opt.lookahead_k > 0 && !ep_active()) h_la = alloc_host<LaRead>(1);
        for (auto& t : h_tables) t = alloc_host<uint8_t>(kTableBytes);
    }

    // Most the graph may allocate. kHeadroom is free memory of the (capped) card, the reserve of vram_limit() included;
    // the sampler allocates its scratch from it later.
    size_t card_budget() const { return card_budget(*dev); }
    static size_t card_budget(const DeviceContext& dc) {
        constexpr size_t kHeadroom = size_t(2560) << 20;
        const size_t total = dc.total_mem();
        return std::min(dc.vram_limit(), total > kHeadroom ? total - kHeadroom : 0);
    }

    // The last allocation: what is left of the budget.
    void alloc_expert_cache() {
        using namespace nemochonk;
        if (opt.vram_experts_mib == size_t(0)) return;
        const size_t used = dev->total_vram_bytes, limit = card_budget();
        size_t room = limit > used ? limit - used : 0;
        if (opt.vram_experts_mib) room = std::min(room, *opt.vram_experts_mib << 20);
        for (size_t slots = std::min(room / kExpertBytes, size_t(ExpertSlru::kMaxSlots)); slots > 0; slots -= (slots + 7) / 8) {
            if (!vram_alloc_fits(dev->vram_limit(), used, slots * kExpertBytes)) continue;
            try {
                d_cache = dev->alloc_dev<uint32_t>(slots * kExpertDwords);
            } catch (const std::exception& e) {   // the driver has less than the plan: try a smaller cache
                std::fprintf(stderr, "[nemochonk] expert cache of %zu slots: %s\n", slots, e.what());
                continue;
            }
            cache = ExpertSlru(static_cast<int>(slots));
            return;
        }
    }

    // ---- Prewarm ---------------------------------------------------------------------------------------------------

    struct Bank { const uint8_t** data; const MappedFile** file; size_t offset, bytes; Layer* layer; bool is_down; };
    std::vector<Bank> banks_in_file_order() {
        std::vector<Bank> v;
        for (Layer& L : layers) {
            if (!L.moe) continue;
            v.push_back({&L.up_exps, &L.up_file, size_t(L.up_exps - L.up_file->data), nemochonk::kUpBytes * nemochonk::kExperts, &L, false});
            v.push_back({&L.down_exps, &L.down_file, size_t(L.down_exps - L.down_file->data),
                         nemochonk::kDownBytes * nemochonk::kExperts, &L, true});
        }
        std::sort(v.begin(), v.end(), [](const Bank& a, const Bank& b) {
            return (*a.file)->path != (*b.file)->path ? (*a.file)->path < (*b.file)->path : a.offset < b.offset;
        });
        return v;
    }
    static size_t mem_available_bytes() {   // 0 when the system does not say
        std::ifstream f("/proc/meminfo");
        std::string key, unit;
        for (size_t kib = 0; f >> key >> kib; std::getline(f, unit))
            if (key == "MemAvailable:") return kib << 10;
        return 0;
    }
    // The graph's own mappings advise random access; this one reads ahead.
    static std::unique_ptr<MappedFile> open_sequential(const std::string& path) {
        auto f = std::make_unique<MappedFile>(path);
#ifndef _WIN32
        ::posix_fadvise(f->fd, 0, 0, POSIX_FADV_SEQUENTIAL);
#endif
        return f;
    }

    // Every bank in file order, each expert's half straight to its place beside the other half. Only when all of it is there do the layers
    // switch over.
    void read_interleaved(const std::vector<Bank>& banks) {
        using namespace nemochonk;
        static_assert(kUpBytes == kDownBytes && kExpertBytes == kUpBytes + kDownBytes);
        constexpr size_t kLayerBytes = size_t(kExperts) * kExpertBytes, kDropBytes = size_t(16) << 20, kPage = 4096;
        if (host_expert_bytes != size_t(kMoeLayers) * kLayerBytes) throw std::logic_error("NemoChonk: unexpected size of the expert banks");
        const auto home = [&](const Bank& b) { return ram_experts.ptr + size_t(b.layer->moe_index) * kLayerBytes + (b.is_down ? kUpBytes : 0); };
        std::unique_ptr<MappedFile> f;
        for (const Bank& b : banks) {
            if (!f || f->path != (*b.file)->path) f = open_sequential((*b.file)->path);
            uint8_t* const to = home(b);
            size_t dropped = b.offset / kPage * kPage;
            for (size_t e = 0; e < size_t(kExperts); ++e) {
                const size_t end = b.offset + (e + 1) * kUpBytes;
                f->read_at(to + e * kExpertBytes, kUpBytes, end - kUpBytes);
                if (end - dropped < kDropBytes && e + 1 < size_t(kExperts)) continue;
#ifndef _WIN32
                // The page cache must not keep a second copy of the banks. Only a hint: a failure costs memory. Whole pages only, so the
                // next range starts with the page this one ends in.
                (void)::posix_fadvise(f->fd, static_cast<off_t>(dropped), static_cast<off_t>(end - dropped), POSIX_FADV_DONTNEED);
#endif
                dropped = end / kPage * kPage;
            }
        }
        for (const Bank& b : banks) {
            *b.data = home(b);
            *b.file = nullptr;
            b.layer->interleaved_exps = true;
        }
        ram_interleaved = true;
    }

    void prewarm() {
        static constexpr size_t kChunk = size_t(16) << 20, kRamNeeded = size_t(60) << 30;
        if (opt.prewarm == Prewarm::Off) return;
        const std::vector<Bank> banks = banks_in_file_order();
        if (opt.prewarm == Prewarm::Ram) {
            const size_t avail = mem_available_bytes();
            try {
                if (avail < kRamNeeded)
                    throw std::runtime_error(std::to_string(avail >> 30) + " GiB of memory available, 60 needed");
                std::fprintf(stderr, "[nemochonk] reading %.1f GiB of experts into memory\n",
                             double(host_expert_bytes) / double(1u << 30));
                ram_experts.resize(host_expert_bytes);
                if (opt.ram_interleave) {
                    read_interleaved(banks);
                    return;
                }
                std::unique_ptr<MappedFile> f;
                size_t at = 0;
                for (const Bank& b : banks) {
                    if (!f || f->path != (*b.file)->path) f = open_sequential((*b.file)->path);
                    for (size_t o = 0; o < b.bytes; o += kChunk) {
                        const size_t chunk = std::min(kChunk, b.bytes - o);
                        f->read_at(ram_experts.ptr + at + o, chunk, b.offset + o);
#ifndef _WIN32
                        // The page cache must not keep a second copy of the banks. Only a hint: a failure costs memory.
                        (void)::posix_fadvise(f->fd, static_cast<off_t>(b.offset + o), static_cast<off_t>(chunk),
                                              POSIX_FADV_DONTNEED);
#endif
                    }
                    at += b.bytes;
                }
                at = 0;   // everything is read: switch over
                for (const Bank& b : banks) {
                    *b.data = ram_experts.ptr + at;
                    *b.file = nullptr;
                    at += b.bytes;
                }
                return;
            } catch (const std::exception& e) {
                ram_experts.reset();
                if (opt.direct_dma)
                    throw std::runtime_error(
                        std::string("NemoChonk: prewarm=ram failed with direct_dma=1 (cannot fall back to mmap): ") + e.what() +
                        (opt.direct_dma_set ? "" : "; B70_NEMOCHONK_DIRECT_DMA=0 allows the fallback"));
                opt.prewarm = Prewarm::Mmap;
                std::fprintf(stderr, "[nemochonk] prewarm=ram is not possible (%s); using prewarm=mmap\n", e.what());
            }
        }
        if (opt.direct_dma) throw std::logic_error("NemoChonk: direct_dma=1 cannot use mmap prewarm");
        struct Range { std::string path; size_t offset, bytes; };
        std::vector<Range> ranges;
        for (const Bank& b : banks) ranges.push_back({(*b.file)->path, b.offset, b.bytes});
        prewarm_thread = std::jthread([ranges = std::move(ranges)](std::stop_token stop) {
            try {
                std::vector<uint8_t> buf(kChunk);
                std::unique_ptr<MappedFile> f;
                for (const Range& r : ranges) {
                    if (!f || f->path != r.path) f = open_sequential(r.path);
                    for (size_t o = 0; o < r.bytes; o += kChunk) {
                        if (stop.stop_requested()) return;
                        f->read_at(buf.data(), std::min(kChunk, r.bytes - o), r.offset + o);
                    }
                }
                std::fprintf(stderr, "[nemochonk] prewarm: every expert has been read once\n");
            } catch (const std::exception& e) {   // only an optimization
                std::fprintf(stderr, "[nemochonk] prewarm stopped: %s\n", e.what());
            }
        });
    }

    // B70_NEMOCHONK_RAM_INTEGRITY. Digests of what prewarm=ram has put in memory, then every byte read again and compared. It finds cells
    // that do not hold what they were given, and gives RAM_VERIFY_H2D its digests; a byte that was wrong before the first pass looks right.
    void check_ram_experts() {
        if (!opt.ram_integrity || opt.prewarm != Prewarm::Ram || !ram_experts.ptr) return;
        const auto blocks = ram_integrity::probe_linux_offline_memory_blocks();
        auto t0 = Clock::now();
        ram_digests.compute(ram_experts.ptr, host_expert_bytes, nemochonk::kUpBytes);
        const double hash_ms = ms_since(t0);
        t0 = Clock::now();
        const auto bad = ram_digests.verify_all(ram_experts.ptr, host_expert_bytes, nemochonk::kUpBytes);
        std::fprintf(stderr,
                     "[nemochonk] ram_integrity: experts=%zu bytes=%.2f GiB hash_ms=%.1f verify_ms=%.1f ok=%d | offline_mem_blocks=%zu (%s) "
                     "offline_mib=%zu cmdline_persist=%d\n",
                     host_expert_bytes / nemochonk::kExpertBytes, double(host_expert_bytes) / double(1u << 30), hash_ms, ms_since(t0),
                     int(bad.ok), blocks.offline_blocks.size(),
                     blocks.available ? ram_integrity::format_blocks(blocks.offline_blocks).c_str() : "unknown", blocks.offline_mib,
                     int(blocks.cmdline_has_badram_persistence));
        if (!blocks.offline_blocks.empty() && !blocks.cmdline_has_badram_persistence)
            std::fprintf(stderr,
                         "[nemochonk] ram_integrity: WARNING: memory blocks %s are offline, but the kernel command line has no memmap= or "
                         "badram=. A reboot brings them back unless a boot service takes them offline again\n",
                         ram_integrity::format_blocks(blocks.offline_blocks).c_str());
        if (!bad.ok)
            throw std::runtime_error("NemoChonk: the experts in host memory changed after they were read (" + ram_integrity::format_mismatch(bad) +
                                     "); the memory of this host is not reliable");
    }
    // B70_NEMOCHONK_RAM_VERIFY_H2D as it is in effect. Fails closed in verify_ram_half() if ram_digests was unexpectedly emptied/corrupted.
    bool ram_verify_h2d_active() const { return opt.ram_verify_h2d && opt.ram_integrity && opt.prewarm == Prewarm::Ram; }
    // Throws unless the half of an expert at p, inside ram_experts, is what was loaded.
    void verify_ram_half(const Layer& L, int expert, const uint8_t* p, const char* which) const {
        if (!ram_digests.consistent() || ram_digests.slab_bytes != nemochonk::kUpBytes || ram_digests.total_bytes != host_expert_bytes)
            throw std::logic_error("NemoChonk: ram_digests table inconsistent or uninitialized during ram_verify_h2d");
        if (!ram_experts.ptr || !p) throw std::logic_error("NemoChonk: null expert pointer during ram_verify_h2d");
        const uintptr_t base = reinterpret_cast<uintptr_t>(ram_experts.ptr);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
        if (addr < base || addr - base >= host_expert_bytes)
            throw std::logic_error("NemoChonk: expert pointer outside ram_experts during ram_verify_h2d");
        const size_t at = static_cast<size_t>(addr - base);
        if (at % ram_digests.slab_bytes != 0) throw std::logic_error("NemoChonk: an expert in memory does not start on a digest");
        if (const auto bad = ram_digests.verify_slab(at / ram_digests.slab_bytes, p, ram_digests.slab_bytes); !bad.ok)
            throw std::runtime_error("NemoChonk: ram_verify_h2d: " + std::string(which) + " half of expert " + std::to_string(expert) + " of MoE layer " +
                                     std::to_string(L.moe_index) + " changed in host memory (" + ram_integrity::format_mismatch(bad) + ")");
    }

    // ---- Forward ---------------------------------------------------------------------------------------------------

    // Waits for the h2d thread, its copies and both queues, whatever the first one reports, and returns the first error. The thread comes
    // first: it may still submit, and what it waits for is already on dev->q.
    std::exception_ptr drain_both() noexcept {
        std::exception_ptr first;
        if (h2d) first = h2d->settle();
        try {
            l0_copy.sync();
        } catch (...) {
            if (!first) first = std::current_exception();
        }
        const auto wait = [&](sycl::queue& q) {
            try {
                q.wait_and_throw();
            } catch (...) {
                if (!first) first = std::current_exception();
            }
        };
        if (copy_q) wait(*copy_q);
        wait(dev->q);
        for (EpPeer& p : ep_peers) wait(p.dev->q);
        drop_lookahead();   // of a step that failed: a finished one has used its guesses
        return first;
    }
    void drain() {
        if (const std::exception_ptr e = drain_both()) std::rethrow_exception(e);
    }
    // A step that throws leaves nothing running: the caller's error propagates once both queues are idle. broken and
    // cache_unsure stay set until reset().
    struct DrainOnError {
        NemoChonkGraph& g;
        bool armed = true;
        explicit DrainOnError(NemoChonkGraph& graph) : g(graph) {}
        ~DrainOnError() { if (armed) g.drain_both(); }
        DrainOnError(const DrainOnError&) = delete;
        DrainOnError& operator=(const DrainOnError&) = delete;
    };
    // Launches go to the ScopedProfSink around the call.
    void gemm(const DevWeight& w, const float* x, float* y, int M) {
        if (is_planar(w)) gemm_planar(w, x, y, M, w.N);
        else              launch_gemm(dev->q, w.type, w.ptr, x, y, w.N, w.K, M, nullptr, false, false, false, std::nullopt,
                                      kernel_plan::gemv_runtime_plan(), drafter_mode_on());
    }
    bool is_planar(const DevWeight& w) const { return q8_planar.contains(w.ptr); }
    // B70_NEMOCHONK_Q8_FUSE as it is in effect, for the banner and for every launch: only while the weights are in planar order.
    bool q8_fused() const { return opt.q8_fuse && !q8_planar.empty(); }
    // The levers of Wave-NC7 as they are in effect, for the banner and for every launch. Q8_V2 covers all planar launches, fused or not,
    // so it asks for planar weights and not for Q8_FUSE.
    bool q8_v2_active() const { return opt.q8_v2 && !q8_planar.empty(); }
    bool gdp_v2_active() const { return opt.gdp_fuse && opt.gdp_v2; }
    bool hc_v2_active() const { return opt.hc_fuse && opt.hc_v2; }
    // B70_NEMOCHONK_H2D_PIPELINED as it is in effect. It needs the thread of B70_NEMOCHONK_ASYNC_H2D.
    bool h2d_pipe_active() const { return h2d != nullptr && opt.h2d_pipelined; }
    // B70_NEMOCHONK_LOOKAHEAD as it is in effect. Without a cache every guess would be copied twice.
    bool lookahead_active() const { return h2d != nullptr && opt.prefetch && opt.lookahead && opt.lookahead_k > 0 && cache.slots() > 0; }
    int lookahead_cap() const { return lookahead_active() ? std::min(opt.lookahead_k, half_slots) : 0; }
    // The thresholds as they are in effect: only the exact rows behind a shadow head give the margin. mtp->margin exists when
    // mtp_tau_active(), so whoever reads a positive threshold here may use it.
    bool mtp_tau_active() const { return mtp && mtp->shadow_mode != nemochonk::q8fast::Shadow::off && opt.mtp_tau_active(); }
    Taus tau_cont() const { return mtp_tau_active() ? opt.mtp_tau_cont : Taus{}; }
    Taus tau_verify() const { return mtp_tau_active() ? opt.mtp_tau_verify : Taus{}; }
    float conf_tau() const { return mtp_tau_active() && !opt.mtp_tau_cont_set ? opt.mtp_conf_tau : 0.0f; }
    // The bits of launch_gemm() in VerifyScope, whatever the mode. Row m of y starts at m * pitch.
    void gemm_planar(const DevWeight& w, const float* x, float* y, int M, int pitch) {
        nemochonk::q8fast::launch_planar_gemm(dev->q, w.ptr, x, y, w.N, w.K, M, pitch, verify_chunk_cap(8, 8), kEmit,
                                              q8_v2_active());
    }
    static constexpr auto kEmit = [](const sycl::event& e) { prof_emit(e); };
    void read(const float* w, const float* norm, float* out, int M) {
        ScopedProfSink sink(prof, "hc");
        prof_emit(nemochonk::launch_hc_read_norm(dev->q, d_streams, w, norm, out, M, nemochonk::kEmbd, nemochonk::kRmsEps,
                                                 hc_v2_active()));
    }
    void write(const HyperConn& h, const float* u, int M) {
        ScopedProfSink sink(prof, "hc");
        prof_emit(nemochonk::launch_hc_write(dev->q, d_streams, h.mix, h.write, u, M, nemochonk::kEmbd, hc_v2_active()));
    }

    // Tokens d_tokens[0, M) at cur_pos through the 40 blocks, into d_streams. snap: keep the recurrent state after each of
    // rows 0 .. M - 2 in the drafter's snapshots.
    void run_trunk(int M, bool snap) {
        {
            ScopedProfSink sink(prof, "embed");
            launch_embed_lookup(dev->q, tok_embd.type, tok_embd.ptr, d_tokens, d_cur, M, nemochonk::kEmbd, 1.0f);
        }
        {
            ScopedProfSink sink(prof, "hc");
            prof_emit(nemochonk::launch_hc_init(dev->q, d_cur, d_streams, M, nemochonk::kEmbd));
        }
        const HyperConn* pending_write = nullptr;
        const bool ahead = lookahead_active() && M <= nemochonk::kLaRows;
        for (size_t i = 0; i < layers.size(); ++i) {
            const Layer* next = ahead && i + 1 < layers.size() && layers[i + 1].moe ? &layers[i + 1] : nullptr;
            pending_write = run_block(layers[i], pending_write, M, snap, next);
        }
        if (pending_write) write(*pending_write, d_out, M);
    }

    // next: the MoE block behind this one when its experts are to be guessed, else null. A block without a feed-forward part gives no
    // guess: the router of the next block follows its mixer at once.
    const HyperConn* run_block(const Layer& L, const HyperConn* pending_write, int M, bool snap, const Layer* next) {
        const bool hv2 = hc_v2_active();
        if (pending_write) {
            ScopedProfSink sink(prof, "hc");
            if (L.moe) {
                prof_emit(nemochonk::launch_hc_write_read2_norm(
                    dev->q, d_streams, pending_write->mix, pending_write->write, d_out,
                    L.attn.read, L.attn_norm, d_cur, L.moe_read, L.pre_exp_norm, d_shortcut,
                    M, nemochonk::kEmbd, nemochonk::kRmsEps, hv2));
            } else {
                prof_emit(nemochonk::launch_hc_write_read_norm(
                    dev->q, d_streams, pending_write->mix, pending_write->write, d_out,
                    L.attn.read, L.attn_norm, d_cur, M, nemochonk::kEmbd, nemochonk::kRmsEps, hv2));
            }
        } else if (opt.hc_fuse && L.moe) {
            ScopedProfSink sink(prof, "hc");
            prof_emit(nemochonk::launch_hc_read2_norm(dev->q, d_streams, L.attn.read, L.attn_norm, d_cur, L.moe_read,
                                                      L.pre_exp_norm, d_shortcut, M, nemochonk::kEmbd, nemochonk::kRmsEps,
                                                      hv2));
        } else {
            read(L.attn.read, L.attn_norm, d_cur, M);
            if (L.moe) read(L.moe_read, L.pre_exp_norm, d_shortcut, M);   // before the mixer writes the streams
        }
        if (L.moe && opt.prefetch) route(L, M);
        if (L.recurrent) gdp(L, M, snap);
        else             attention(L, M, cur_pos);
        if (!L.moe && !L.dense) {
            if (hv2) return &L.attn;
            write(L.attn, d_out, M);
            return nullptr;
        }
        if (opt.hc_fuse) {
            ScopedProfSink sink(prof, "hc");
            prof_emit(nemochonk::launch_hc_write_read_norm(dev->q, d_streams, L.attn.mix, L.attn.write, d_out, L.ffn.read,
                                                           L.ffn_norm, d_cur, M, nemochonk::kEmbd, nemochonk::kRmsEps,
                                                           hv2));
        } else {
            write(L.attn, d_out, M);
            read(L.ffn.read, L.ffn_norm, d_cur, M);
        }
        std::optional<Guess> guess;
        if (next) guess = launch_lookahead(*next, M);
        if (L.moe) {
            latent_moe(L, M, guess);
        } else {
            if (guess) post_lookahead(*guess, M);   // the h2d thread has nothing else to do in this block
            ScopedProfSink sink(prof, "dense_q8_gemm");
            dense_ffn(L, d_cur, d_out, M);
        }
        if (hv2) return &L.ffn;
        write(L.ffn, d_out, M);
        return nullptr;
    }

    void dense_ffn(const Layer& L, const float* x, float* y, int M) {
        if (q8_fused() && is_planar(L.up)) {
            nemochonk::q8fast::launch_planar_gemm<true>(dev->q, L.up.ptr, x, d_ff, L.up.N, L.up.K, M, 0, verify_chunk_cap(8, 8), kEmit,
                                                        q8_v2_active());
        } else {
            gemm(L.up, x, d_ff, M);
            prof_emit(nemochonk::launch_relu2(dev->q, d_ff, size_t(M) * size_t(L.up.N)));
        }
        gemm(L.down, d_ff, y, M);
    }

    // Rows of a [M][n] projection into columns [col, col + n) of the [M][16896] conv input.
    void project_into(const DevWeight& w, int col, int M) {
        if (is_planar(w)) {
            gemm_planar(w, d_cur, d_raw + col, M, nemochonk::kGdpChannels);
            return;
        }
        gemm(w, d_cur, d_part, M);
        ScopedProfSink sink(prof, "gdp_prep_rec");
        prof_emit(nemochonk::launch_place_columns(dev->q, d_part, d_raw + col, M, w.N, nemochonk::kGdpChannels));
    }

    void gdp(const Layer& L, int M, bool snap) {
        using namespace nemochonk;
        // Slot m of the snapshots is laid out like the live state of all layers, so a rollback is one copy of each.
        float* snap_state = snap ? mtp->snap_state + (L.state - d_state) : nullptr;
        float* snap_conv = snap ? mtp->snap_conv + (L.conv_state - d_conv_state) : nullptr;
        sycl::queue& q = dev->q;
        ScopedProfSink gemms(prof, "dense_q8_gemm");
        const int cap = verify_chunk_cap(8, 8);
        const bool fuse_inputs = q8_fused() && is_planar(L.q) && is_planar(L.k) && is_planar(L.v) && is_planar(L.gate);
        if (fuse_inputs) {
            q8fast::launch_planar_qkvg(q, {L.q.ptr, L.q.N}, {L.k.ptr, L.k.N}, {L.v.ptr, L.v.N}, {L.gate.ptr, L.gate.N}, d_cur, d_raw,
                                       kGdpChannels, d_gate, kEmbd, M, cap, kEmit, q8_v2_active());
        } else {
            project_into(L.q, 0, M);
            project_into(L.k, kGdpQ, M);
            project_into(L.v, kGdpQ + kGdpK, M);
        }
        // Where launch_gemm() would run launch_gemv_kpar(): one row, or any number in VerifyScope.
        if (q8_fused() && dispatch_m(M) == 1 && L.alpha.type == GGML_Q8_0 && L.beta.type == GGML_Q8_0 &&
            q8fast::kpar_pair_shape_ok(L.alpha.N, L.beta.N, kEmbd)) {
            q8fast::launch_q8_kpar_pair(q, L.alpha.ptr, L.alpha.N, L.beta.ptr, L.beta.N, d_cur, d_alpha, d_beta, kEmbd, M, cap, kEmit);
        } else {
            gemm(L.beta, d_cur, d_beta, M);
            gemm(L.alpha, d_cur, d_alpha, M);
        }
        if (!fuse_inputs) gemm(L.gate, d_cur, d_gate, M);
        {
            ScopedProfSink sink(prof, "gdp_prep_rec");
            if (opt.gdp_fuse) {
                prof_emit(launch_gdp_conv_state_l2(q, d_raw, L.conv_state, L.conv, d_mixed, M, snap_conv, conv_elems));
                // GDP_V2 launches the recurrence and the gate norm separately and returns the second event.
                if (prof && gdp_v2_active()) {
                    sycl::event rec_ev;
                    const sycl::event gn_ev =
                        launch_gdp_rec_gate_norm(q, d_mixed, d_beta, d_alpha, L.dt_b, L.a, L.state, d_gate, L.ssm_norm, d_inner, M, snap_state,
                                                 state_elems, true, /*gdp_v2_variant=*/3, &rec_ev);
                    prof_emit(rec_ev);
                    prof_emit(gn_ev);
                } else {
                    prof_emit(launch_gdp_rec_gate_norm(q, d_mixed, d_beta, d_alpha, L.dt_b, L.a, L.state, d_gate, L.ssm_norm, d_inner, M, snap_state,
                                                       state_elems, gdp_v2_active()));
                }
            } else {
                prof_emit(launch_gdp_conv(q, d_raw, L.conv_state, L.conv, d_mixed, M));
                prof_emit(launch_gdp_conv_state(q, d_raw, L.conv_state, M, snap_conv, conv_elems));
                prof_emit(launch_gdp_l2_norm(q, d_mixed, M));
                prof_emit(launch_gdp_recurrence(q, d_mixed, d_beta, d_alpha, L.dt_b, L.a, L.state, d_inner, M, snap_state,
                                                state_elems));
                prof_emit(launch_gdp_gate_norm(q, d_inner, d_gate, L.ssm_norm, M));
            }
        }
        gemm(L.out, d_inner, d_out, M);
    }

    // Key, value and indexer key of the M normalized rows in d_cur, at positions [pos, pos + M).
    void append_kv(const Layer& L, int M, int pos) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        ScopedProfSink gemms(prof, label("dense_q8_gemm"));
        auto append = [&](const float* x, uint16_t* kv, int n) {
            ScopedProfSink sink(prof, label("mqa"));
            prof_emit(launch_append_f16(q, x, kv, pos, M, n));
        };
        gemm(L.k, d_cur, d_part, M);
        append(d_part, L.kv_k, kHeadDim);
        gemm(L.v, d_cur, d_part, M);
        append(d_part, L.kv_v, kHeadDim);
        // The indexer key is cached from position 0: selection needs all of them once the sequence is long.
        gemm(L.ix_k, d_cur, d_part, M);
        {
            ScopedProfSink sink(prof, label("dsa_score_topk"));
            prof_emit(launch_layer_norm(q, d_part, L.ix_k_norm, L.ix_k_norm_b, d_ix, M, kDsaDim, kLnEps));
        }
        append(d_ix, L.kv_ix, kDsaDim);
    }

    // d_out = attention of the M normalized rows in d_cur at positions [pos, pos + M).
    void attention(const Layer& L, int M, int pos) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        append_kv(L, M, pos);
        ScopedProfSink gemms(prof, label("dense_q8_gemm"));
        if (pos + M > kDsaTopK) {
            ScopedProfSink sink(prof, label("dsa_score_topk"));
            prof_emit(launch_layer_norm(q, d_cur, L.ix_q_norm, L.ix_q_norm_b, d_part, M, kEmbd, kLnEps));
            gemm(L.ix_q, d_part, d_ix, M);
            if (L.ix_proj.type == GGML_F32)   // the shared FP32 GEMV flushes subnormals
                prof_emit(launch_indexer_proj(q, reinterpret_cast<const float*>(L.ix_proj.ptr), d_cur, d_ix_w, M));
            else
                gemm(L.ix_proj, d_cur, d_ix_w, M);
            for (int r = 0; r < M; r += score_rows) {
                const int rows = std::min(score_rows, M - r);
                prof_emit(launch_dsa_score(q, d_ix + size_t(r) * kDsaHeads * kDsaDim, d_ix_w + size_t(r) * kDsaHeads,
                                           L.kv_ix, d_scores, size_t(max_ctx), pos + r, rows));
                prof_emit(launch_dsa_topk(q, d_scores, d_topk + size_t(r) * kDsaTopK, size_t(max_ctx), pos + r, rows));
            }
        }
        gemm(L.q, d_cur, d_raw, M);
        {
            ScopedProfSink sink(prof, label("mqa"));
            prof_emit(launch_mqa(q, d_raw, L.kv_k, L.kv_v, d_topk, d_inner, pos, M, opt.mqa_v2));
        }
        gemm(L.out, d_inner, d_out, M);
    }

    // Router and latent projection of the shortcut. Nothing up to the experts touches d_ids, d_wts or d_latent.
    // groups: the drafter's. Its experts are all resident, so the router addresses them itself and no ids go to h_ids.
    void route(const Layer& L, int M, nemochonk::ExpertGroup* groups = nullptr) {
        {
            ScopedProfSink sink(prof, label("router_route"));
            gemm(L.router, d_shortcut, d_router, M);
            ids_ready = prof_emit(nemochonk::launch_route(dev->q, d_router, L.exp_bias, d_ids, d_wts, M, groups, opt.fast_route));
        }
        // A copy to pageable host memory blocks the calling thread until its queue has reached it (measured: 37.9 ms behind
        // a 37.9 ms kernel), so with prefetch it waits until the mixer is queued and then runs on the copy queue.
        // With the h2d thread nobody here waits for it: the thread takes over while this one queues the mixer.
        if (!groups && (!opt.prefetch || ep_active())) read_ids(dev->q, M);
        if (!groups && h2d) post_plan(L, M);
        ScopedProfSink sink(prof, label("dense_q8_gemm"));
        gemm(L.latent_down, d_shortcut, d_latent, M);
        if (!groups && ep_active()) ep_latent_ready = dev->q.ext_oneapi_submit_barrier();   // the peers read d_latent once this is over
    }
    void read_ids(sycl::queue& q, int M) {
        HostTimer t(prof, "routed_wait_submit");
        ids_ready = q.memcpy(h_ids.get(), d_ids, sizeof(int32_t) * size_t(M) * nemochonk::kExpertsUsed, ids_ready);
    }

    // A guess at the experts of the block `next`: its router on the streams as this block's mixer has left them, into a scratch that no
    // step of this length touches. d_shortcut, d_router, d_ids and d_wts stay what they are.
    struct Guess {
        const Layer* next;
        size_t scratch;   // la_scratch() of it
        sycl::event ready;
    };
    Guess launch_lookahead(const Layer& next, int M) {
        using namespace nemochonk;
        // The h2d thread may not have read the last guess yet, but it has read the one before: the block that one was for has waited for
        // its plan, which is behind the reading in the queue of the thread.
        const size_t which = next_la;
        next_la ^= 1;
        LaScratch* const s = la_scratch(which);
        ScopedProfSink sink(prof, "lookahead");
        prof_emit(launch_hc_read_norm(dev->q, d_streams, next.moe_read, next.pre_exp_norm, s->shortcut, M, kEmbd, kRmsEps, hc_v2_active()));
        gemm(next.router, s->shortcut, s->read.logits, M);
        return {&next, which, prof_emit(launch_route(dev->q, s->read.logits, next.exp_bias, s->read.ids, s->wts, M, nullptr, opt.fast_route))};
    }
    // The job that copies the guessed experts into the staging half whose turn it is. Once this block has no batch left to post: the job
    // reads the cache as the plan of the next block, posted behind it, will find it. It gives no slot and evicts nothing.
    void post_lookahead(const Guess& g, int M) {
        const size_t half = next_half;
        next_half ^= 1;   // so the next block copies its own misses into the other one first
        h2d->post([this, &N = *g.next, M, from = la_scratch(g.scratch), ready = g.ready, half, free = half_read[half]]() mutable {
            const auto t0 = Clock::now();
            if (l0_copy.ready()) {
                ready.wait_and_throw();
                l0_copy.copy(h_la.get(), &from->read, sizeof(nemochonk::LaRead));
                l0_copy.sync();
            } else {
                copy_q->memcpy(h_la.get(), &from->read, sizeof(nemochonk::LaRead), ready).wait_and_throw();
            }
            handoff.la_ids_ms = ms_since(t0);
            std::array<int, nemochonk::kLaMax> experts{};
            const int n = nemochonk::rank_lookahead(h_la[0], M, lookahead_cap(), cache, N.moe_index, experts);
            if (n == 0) return;
            copy_experts(N, size_t(n), [&](size_t i) { return experts[i]; }, half, free, handoff.copy[half]);
            la_state = {true, N.moe_index, half, n, experts};
            la_prefetched += uint64_t(n);
        });
    }
    // On the h2d thread, or while it has no job.
    void drop_lookahead() noexcept {
        if (la_state.valid) {
            la_wasted += uint64_t(la_state.n_la);
            h2d_bytes += uint64_t(la_state.n_la) * nemochonk::kExpertBytes;
        }
        la_state.clear();
    }

    void latent_moe(const Layer& L, int M, const std::optional<Guess>& guess) {
        using namespace nemochonk;
        if (ep_active()) {
            latent_moe_ep(L, M);
            return;
        }
        sycl::queue& q = dev->q;
        const bool pipelined = h2d_pipe_active();
        SettleOnUnwind settle(pipelined ? h2d.get() : nullptr);   // an error here leaves no job of this block behind
        if (!opt.prefetch) route(L, M);
        {
            ScopedProfSink sink(prof, "shexp");
            dense_ffn(L, d_cur, d_shortcut, M);   // the shortcut has been consumed; it now holds the shared output
        }
        if (h2d) {
            HostTimer t(prof, "routed_wait");
            h2d->wait_announced();
        } else {
            if (opt.prefetch && !l0_copy.ready()) read_ids(*copy_q, M);
            {
                HostTimer t(prof, "routed_wait");
                ids_ready.wait_and_throw();   // also: the previous step's copies out of h_tables are complete
                if (opt.prefetch && l0_copy.ready()) l0_read_ids(M);
            }
            HostTimer t(prof, "cache_lookup");
            handoff.plan = plan_experts(L, M, take_tables());
        }
        const Plan p = handoff.plan;
        {
            ScopedProfSink sink(prof, "moe_tables", double(p.table_bytes));
            prof_emit(q.memcpy(d_tables, h_tables[p.tables].get(), p.table_bytes));
        }
        // The copy of the guess ended before this block was planned. Its half is not written again before half_read says so: the next batch
        // for it is posted below, after install().
        if (p.la_copied > 0) {
            take_copy(p.la_half, size_t(p.la_copied));
            if (prof) prof->add_host("la_ids", handoff.la_ids_ms);
        }
        for (int a = 0, b; a < p.la_hits; a = b) {   // one launch for neighbours
            for (b = a + 1; b < p.la_hits && p.la_src[size_t(b)] == p.la_src[size_t(b) - 1] + 1;) ++b;
            install(p, p.la_half, p.hits + a, p.hits + b, p.la_src[size_t(a)]);
        }
        // Resident experts and guessed ones first: they need no copy, and the first batch of the others may still be on its way.
        const int first = p.hits + p.la_hits;
        run_cached(p, 0, first, M);
        for (int at = first, end; at < p.experts; at = end) {
            end = batch_end(p, at);
            const size_t half = next_half;
            next_half ^= 1;
            if (!h2d) {
                copy_uses(L, at, end, half, half_read[half], handoff.copy[half]);
            } else {
                if (at != first && !pipelined) post_batch(L, at, end, half);   // the first batch is part of the job route() posted
                {
                    HostTimer t(prof, "h2d_wait");
                    h2d->finish();
                }
                // The next batch fills the other half while this one is installed and run. The last reader of that half was launched one
                // batch ago, or by an earlier block, so the thread waits for nothing this one has yet to launch.
                if (pipelined && end < p.experts) post_batch(L, end, batch_end(p, end), half ^ 1);
            }
            take_copy(half, size_t(end - at));
            if (at < p.cached) {
                install(p, half, at, end);
                run_cached(p, at, end, M);
            } else {   // no slot left: straight from the staging half
                half_read[half] = run_raw(p, stage_half(half), at, end);
            }
        }
        if (h2d && first == p.experts) h2d->finish();
        if (h2d && prof) {
            prof->add_host("h2d_ids", handoff.ids_ms);
            prof->add_host("cache_lookup", handoff.plan_ms);
        }
        if (guess) {
            settle.disarm();   // the job runs on into the next block. From here an error is left to the DrainOnError of the step
            post_lookahead(*guess, M);
        }
        finish_moe(L, M);
    }

    // d_out = d_shortcut (the shared expert) + latent_up(norm(weighted sum of the expert outputs in d_y))
    void finish_moe(const Layer& L, int M) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        {
            ScopedProfSink sink(prof, label("moe_sum_norm"));
            prof_emit(launch_expert_sum(q, d_y, d_wts, d_latent, M));
            prof_emit(launch_rms_norm(q, d_latent, L.routed_norm, d_latent, M, kLatent, kRmsEps));
        }
        {
            ScopedProfSink sink(prof, label("dense_q8_gemm"));
            gemm(L.latent_up, d_latent, d_out, M);
        }
        ScopedProfSink sink(prof, label("moe_sum_norm"));
        prof_emit(launch_add(q, d_shortcut, d_out, d_out, size_t(M) * kEmbd));
    }

    // ---- Drafter ---------------------------------------------------------------------------------------------------
    // Runs between passes of the target, whose scratch is free then: d_raw holds the [2 E] rows of eh_proj.

    void norm(const float* in, const float* w, float* out, int M) {
        prof_emit(nemochonk::launch_rms_norm(dev->q, in, w, out, M, nemochonk::kEmbd, nemochonk::kRmsEps));
    }

    // out [n][E] = eh_proj([enorm(embedding) | h]). tokens [n] on the card; h [n][E] has been through hnorm.
    void mtp_input(const int32_t* tokens, const float* h, int n, float* out) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        launch_embed_lookup(q, tok_embd.type, tok_embd.ptr, tokens, d_cur, n, kEmbd, 1.0f);
        norm(d_cur, mtp->enorm, d_cur, n);
        prof_emit(launch_place_columns(q, d_cur, d_raw, n, kEmbd, 2 * kEmbd));
        prof_emit(launch_place_columns(q, h, d_raw + kEmbd, n, kEmbd, 2 * kEmbd));
        gemm(mtp->eh_proj, d_raw, out, n);
    }

    // Slots [pos, pos + n) from n (token, hidden state) pairs. Later drafts read nothing else of these rows, so attention
    // and MoE are skipped.
    void mtp_append(const int32_t* tokens, const float* h, int n, int pos) {
        mtp_input(tokens, h, n, d_out);
        norm(d_out, mtp->blk.attn_norm, d_cur, n);
        append_kv(mtp->blk, n, pos);
    }

    // mtp->h rows 1 .. n = hnorm(hidden state) of target rows 0 .. n - 1, still in d_streams. One kernel reads the streams
    // and normalizes, with the same bits as reading first and normalizing the result.
    void mtp_capture(int n) {
        float* rows = mtp->h + nemochonk::kEmbd;
        prof_emit(nemochonk::launch_hc_read_norm(dev->q, d_streams, hc_head_read, opt.mtp_hnorm_post ? output_norm : mtp->hnorm,
                                                 rows, n, nemochonk::kEmbd, nemochonk::kRmsEps, hc_v2_active()));
        if (opt.mtp_hnorm_post) norm(rows, mtp->hnorm, rows, n);
    }
    // Target row n - 1 is the last one kept: its hidden state waits in row 0 for the next token.
    void mtp_keep_last(int n) {
        prof_emit(dev->q.memcpy(mtp->h, mtp->h + size_t(n) * nemochonk::kEmbd, nemochonk::kEmbd * sizeof(float)));
    }

    // After the target ran tokens d_tokens[0, M) at cur_pos: the drafter's slots for them. Token 0 of a sequence has no
    // predecessor and so no slot; token i of any later chunk pairs with row i of mtp->h.
    void mtp_follow(int M) {
        if (mtp->pos != std::max(cur_pos - 1, 0)) return;   // fell behind: no drafts until reset()
        if (logits_selection_active()) {   // sampled tokens are never drafted, so do not pay for them
            mtp->pos = -1;
            return;
        }
        Phase phase(*this, "mtp_resync");
        mtp_capture(M);
        const int first = cur_pos == 0 ? 1 : 0, n = M - first;
        if (n > 0) mtp_append(d_tokens + first, mtp->h + size_t(first) * nemochonk::kEmbd, n, mtp->pos);
        mtp_keep_last(M);
        mtp->pos += n;
    }

    // Draft i of this step: d_tokens[i] -> d_tokens[i + 1], all on the card.
    // margin: on the card, gets the lead of the draft's logit over the second one. Null, or with a shadow head only.
    void mtp_draft(int i, bool last, float* margin = nullptr) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        const MtpState& t = *mtp;
        const Layer& L = t.blk;
        mtp_input(d_tokens + i, i == 0 ? t.h : t.chained, 1, t.x);
        norm(t.x, L.attn_norm, d_cur, 1);
        norm(t.x, L.pre_exp_norm, d_shortcut, 1);   // the MoE reads the stream as it was before attention
        route(L, 1, t.groups);
        attention(L, 1, t.pos + i);
        prof_emit(launch_add(q, t.x, d_out, t.x, kEmbd));
        norm(t.x, L.ffn_norm, d_cur, 1);
        dense_ffn(L, d_cur, d_shortcut, 1);
        prof_emit(launch_expert_up_xetile16(q, t.experts, t.jobs, t.groups, kExpertsUsed, d_latent, d_h, kLatent, kExpertFF, 1));
        prof_emit(launch_expert_down_xetile16(q, t.experts, t.jobs, t.groups, kExpertsUsed, d_h, d_y, kExpertFF, kLatent, 1));
        finish_moe(L, 1);
        prof_emit(launch_add(q, t.x, d_out, t.x, kEmbd));
        norm(t.x, t.head_norm, d_cur, 1);
        if (t.shadow_mode != q8fast::Shadow::off) {   // d_logits is only its scratch
            const q8fast::ShadowHead head{t.shadow_mode, t.shadow, output.ptr, is_planar(output), output.N, output.K};
            q8fast::launch_shadow_argmax(q, head, d_cur, d_logits, t.shadow_kept, d_tokens + i + 1, [](const sycl::event& e) { prof_emit(e); },
                                         margin);
        } else {
            gemm(output, d_cur, d_logits, 1);
            launch_argmax(q, d_logits, cfg.vocab_size, d_tokens + i + 1);
        }
        if (!last) norm(opt.mtp_hnorm_post ? d_cur : t.x, t.hnorm, t.chained, 1);   // the counterpart of mtp_capture()
    }

    void report_spec() {
        if (!mtp) return;
        if (spec_stats && mtp->steps > 0)
            std::fprintf(stderr, "[nemochonk] mtp=%d request: steps=%lld drafted=%lld accepted=%lld (%.2f%%) tok/step=%.3f\n",
                         mtp->k, mtp->steps, mtp->drafted, mtp->accepted,
                         100.0 * double(mtp->accepted) / double(std::max(1LL, mtp->drafted)),
                         double(mtp->emitted) / double(mtp->steps));
        clear_spec();
    }
    void clear_spec() { mtp->steps = mtp->drafted = mtp->accepted = mtp->emitted = 0; }

    // ---- Experts of the target -------------------------------------------------------------------------------------

    // uses[0, hits) are resident, uses[hits, cached) get a slot now, uses[cached, experts) found every slot pinned. The first la_hits of
    // those with a new slot are on the card already, in the staging half la_half.
    // The device tables: jobs in that order, their groups, then the slot of every cached expert.
    struct Plan {
        int hits = 0, cached = 0, experts = 0;
        size_t table_bytes = 0, tables = 0;   // which of h_tables
        const nemochonk::ExpertJob* jobs = nullptr;
        const nemochonk::ExpertGroup* groups = nullptr;
        const int32_t* slots = nullptr;
        int la_copied = 0, la_hits = 0;   // experts the guess for this block copied, and those of them it needs
        size_t la_half = 0;
        std::array<int, nemochonk::kLaMax> la_src{};   // [la_hits] ascending: where each is in that half
    };

    // Missing experts travel in batches of up to a staging half, those with a slot before those without.
    int batch_end(const Plan& p, int at) const { return std::min(at + half_slots, at < p.cached ? p.cached : p.experts); }
    size_t take_tables() {
        const size_t t = next_tables;
        next_tables ^= 1;
        return t;
    }

    // Copy timings and events for the main thread, which alone keeps the profile.
    struct CopyLog {
        double advise_ms = 0.0, stage_ms = 0.0, free_ms = 0.0, submit_ms = 0.0;
        bool advised = false, staged = false;
        std::vector<std::pair<sycl::event, size_t>> events;   // with B70_PROF, and not through Level Zero
    };
    // What the copies of a block hand to latent_moe(). Belongs to the h2d thread while it has a job, except that `plan` is final once
    // announced and that a job only touches the copy log of the staging half it fills: the main thread reads the other one meanwhile.
    struct Handoff {
        Plan plan;
        double ids_ms = 0.0, plan_ms = 0.0;
        double la_ids_ms = 0.0;   // of the guess for the block that is planned
        std::array<CopyLog, 2> copy;   // per staging half
    } handoff;

    void l0_read_ids(int M) {   // ids_ready has been waited for
        l0_copy.copy(h_ids.get(), d_ids, sizeof(int32_t) * size_t(M) * nemochonk::kExpertsUsed);
        l0_copy.sync();
    }

    // The job of a block: ids, plan, first batch. Right after launch_route(), so the copies overlap the mixer and the shared expert.
    void post_plan(const Layer& L, int M) {
        const size_t half = next_half;   // latent_moe() moves on when it takes the batch
        h2d->post([this, &L, M, tables = take_tables(), half, ids = ids_ready, free = half_read[half]]() mutable {
            handoff.ids_ms = handoff.plan_ms = 0.0;
            auto t0 = Clock::now();
            if (l0_copy.ready()) {
                ids.wait_and_throw();
                l0_read_ids(M);
            } else {
                copy_q->memcpy(h_ids.get(), d_ids, sizeof(int32_t) * size_t(M) * nemochonk::kExpertsUsed, ids).wait_and_throw();
            }
            handoff.ids_ms = ms_since(t0);
            t0 = Clock::now();
            handoff.plan = plan_experts(L, M, tables);
            handoff.plan_ms = ms_since(t0);
            const Plan p = handoff.plan;
            h2d->announce();   // from here on `uses` is only read, by both threads
            const int first = p.hits + p.la_hits;
            if (first < p.experts) copy_uses(L, first, batch_end(p, first), half, free, handoff.copy[half]);
        });
    }

    // The job of a later batch: uses[at, end) into `half`.
    void post_batch(const Layer& L, int at, int end, size_t half) {
        h2d->post([this, &L, at, end, half, free = half_read[half]] { copy_uses(L, at, end, half, free, handoff.copy[half]); });
    }

    // Reads h_ids; writes cache, uses and h_tables[tables].
    Plan plan_experts(const Layer& L, int M, size_t tables) {
        using namespace nemochonk;
        const int n_jobs = M * kExpertsUsed;
        first_job.fill(-1);
        int n = 0;
        std::array<int, kExperts> active;
        for (int j = n_jobs - 1; j >= 0; --j) {   // backwards, so that every list ascends
            const int e = h_ids[size_t(j)];
            // The router marks a row without a finite ranking with ids of -1; the ids index host memory.
            if (e < 0 || e >= kExperts || (first_job[size_t(e)] >= 0 && first_job[size_t(e)] / kExpertsUsed == j / kExpertsUsed))
                throw std::runtime_error("NemoChonk: invalid routed expert " + std::to_string(e) + " (non-finite router output?)");
            if (first_job[size_t(e)] < 0) active[size_t(n++)] = e;
            next_job[size_t(j)] = first_job[size_t(e)];
            first_job[size_t(e)] = j;
        }
        std::sort(active.begin(), active.begin() + n);

        Plan p;
        p.experts = n;
        p.tables = tables;
        cache.begin_chunk();
        std::array<int, kExperts> missing;
        int n_missing = 0;
        for (int i = 0; i < n; ++i) {   // every hit is pinned before the first eviction
            const int e = active[size_t(i)], slot = cache.find(L.moe_index, e);
            if (slot >= 0) uses[size_t(p.hits++)] = {e, slot, 0, 0};
            else           missing[size_t(n_missing++)] = e;
        }
        if (n_missing > 0) cache_unsure = true;
        if (!la_state.covers(L.moe_index)) drop_lookahead();
        const MissPlan miss = place_missing(cache, L.moe_index, missing.data(), n_missing, half_slots, la_state, uses.data() + p.hits);
        p.cached = p.hits + miss.cached;
        if (la_state.valid) {   // used up, whatever this block needs of it
            p.la_copied = la_state.n_la;
            p.la_hits = miss.la_hits;
            p.la_half = la_state.half;
            p.la_src = miss.la_src;
            la_hits += uint64_t(miss.la_hits);
            la_wasted += uint64_t(la_state.n_la - miss.la_hits);
            la_state.clear();
        }

        static_assert(sizeof(ExpertJob) == 12 && sizeof(ExpertGroup) == 12);
        std::array<ExpertGroup, kMaxJobs> groups;
        uint8_t* host = h_tables[tables].get();
        int job = 0, group = 0;
        for (int i = 0; i < n; ++i) {
            Use& u = uses[size_t(i)];
            u.job0 = job;
            u.group0 = group;
            for (int j = first_job[size_t(u.expert)]; j >= 0; j = next_job[size_t(j)], ++job) {
                const ExpertJob one{j / kExpertsUsed, u.slot, j};
                std::memcpy(host + size_t(job) * sizeof one, &one, sizeof one);
                if ((job - u.job0) % kGroupMax == 0) groups[size_t(group++)] = {u.slot, job, 0};
                ++groups[size_t(group - 1)].count;
            }
        }
        uses[size_t(n)] = {-1, -1, job, group};
        const size_t groups_at = size_t(job) * sizeof(ExpertJob), slots_at = groups_at + size_t(group) * sizeof(ExpertGroup);
        std::memcpy(host + groups_at, groups.data(), size_t(group) * sizeof(ExpertGroup));
        for (int i = 0; i < p.cached; ++i) {
            const int32_t slot = uses[size_t(i)].slot;
            std::memcpy(host + slots_at + size_t(i) * sizeof slot, &slot, sizeof slot);
        }
        p.table_bytes = slots_at + size_t(p.cached) * sizeof(int32_t);
        p.jobs = reinterpret_cast<const ExpertJob*>(d_tables);
        p.groups = reinterpret_cast<const ExpertGroup*>(d_tables + groups_at);
        p.slots = reinterpret_cast<const int32_t*>(d_tables + slots_at);
        return p;
    }

    uint8_t* stage_half(size_t half) const { return d_stage + half * size_t(half_slots) * nemochonk::kExpertBytes; }

    void copy_uses(const Layer& L, int at, int end, size_t half, const sycl::event& free, CopyLog& log) {
        copy_experts(L, size_t(end - at), [&](size_t i) { return uses[size_t(at) + i].expert; }, half, free, log);
    }
    // Copies the experts expert_at(0) .. expert_at(n - 1) of L into a staging half as [up | down] each, once `free`, the last reader of that
    // half, is done. Runs on the thread that owns the copy queue. Afterwards take_copy() makes dev->q wait for it.
    template <class ExpertAt>
    void copy_experts(const Layer& L, size_t n, const ExpertAt& expert_at, size_t half, const sycl::event& free, CopyLog& log) {
        using namespace nemochonk;
        log = {};
        uint8_t* const card = stage_half(half);
        const size_t up_stride = L.interleaved_exps ? kExpertBytes : kUpBytes, down_stride = L.interleaved_exps ? kExpertBytes : kDownBytes;
        auto up = [&](size_t i) { return L.up_exps + size_t(expert_at(i)) * up_stride; };
        auto down = [&](size_t i) { return L.down_exps + size_t(expert_at(i)) * down_stride; };
        if (opt.advise && L.up_file && L.down_file) {   // start the disk reads of cold pages together
            const auto t0 = Clock::now();
            for (size_t i = 0; i < n; ++i) {
                bool& seen = advised[size_t(L.moe_index)][size_t(expert_at(i))];
                if (std::exchange(seen, true)) continue;
                L.up_file->advise_willneed(up(i), kUpBytes);
                L.down_file->advise_willneed(down(i), kDownBytes);
            }
            log.advised = true;
            log.advise_ms = ms_since(t0);
        }
        if (ram_verify_h2d_active()) {   // the whole batch before its first copy
            for (size_t i = 0; i < n; ++i) {
                const int expert = expert_at(i);
                verify_ram_half(L, expert, up(i), "up");
                verify_ram_half(L, expert, down(i), "down");
            }
        }
        uint8_t* host = nullptr;
        if (!opt.direct_dma) {
            const auto t0 = Clock::now();
            half_copied[half].wait_and_throw();   // the last copy out of this host half
            host = h_stage.get() + half * size_t(half_slots) * kExpertBytes;
            pool->run(n, [&](size_t i) {
                if (L.interleaved_exps) {
                    std::memcpy(host + i * kExpertBytes, up(i), kExpertBytes);
                    return;
                }
                std::memcpy(host + i * kExpertBytes, up(i), kUpBytes);
                std::memcpy(host + i * kExpertBytes + kUpBytes, down(i), kDownBytes);
            });
            log.staged = true;
            log.stage_ms = ms_since(t0);
        } else if (L.up_file || L.down_file) {
            throw std::logic_error("NemoChonk: direct_dma=1 requires RAM-backed experts");
        }
        // copy(destination, source, bytes) for every piece
        const auto pieces = [&](auto&& copy) {
            if (host) {
                copy(card, host, n * kExpertBytes);
                return;
            }
            for (size_t i = 0; i < n; ++i) {
                if (L.interleaved_exps) {
                    copy(card + i * kExpertBytes, up(i), kExpertBytes);
                } else {
                    copy(card + i * kExpertBytes, up(i), kUpBytes);
                    copy(card + i * kExpertBytes + kUpBytes, down(i), kDownBytes);
                }
            }
        };
        auto t0 = Clock::now();
        if (l0_copy.ready()) {
            sycl::event reader = free;
            reader.wait_and_throw();
            log.free_ms = ms_since(t0);
            t0 = Clock::now();
            pieces([&](uint8_t* dst, const uint8_t* src, size_t bytes) { l0_copy.copy(dst, src, bytes); });
            l0_copy.sync();
            half_copied[half] = sycl::event{};   // complete
        } else {
            // The queue is in order: once the first copy has waited for the half's last reader, so have the others.
            sycl::queue& q = opt.prefetch ? *copy_q : dev->q;
            bool first = true;
            pieces([&](uint8_t* dst, const uint8_t* src, size_t bytes) {
                half_copied[half] = std::exchange(first, false) ? q.memcpy(dst, src, bytes, free) : q.memcpy(dst, src, bytes);
                if (dev->prof_enabled) log.events.emplace_back(half_copied[half], bytes);
            });
        }
        log.submit_ms = ms_since(t0);
    }

    // On the main thread, once copy_experts() of `half` has returned: whatever is launched from now on sees its n experts. The h2d thread
    // may be filling the other half by now, so nothing of that one is touched here or in install(), run_cached() and run_raw().
    void take_copy(size_t half, size_t n) {
        if (opt.prefetch && !l0_copy.ready()) dev->q.ext_oneapi_submit_barrier({half_copied[half]});
        h2d_bytes += n * nemochonk::kExpertBytes;
        if (!prof) return;
        const CopyLog& log = handoff.copy[half];
        if (log.advised) prof->add_host("advise_willneed", log.advise_ms);
        if (log.staged) prof->add_host("stage_cpu_memcpy", log.stage_ms);
        if (l0_copy.ready()) prof->add_host("h2d_half_wait", log.free_ms);
        prof->add_host("h2d_submit", log.submit_ms);   // through Level Zero: until the copies are complete
        for (const auto& [e, bytes] : log.events) {
            if (opt.prefetch) prof->add_event_detail("h2d_copy", e, double(bytes));   // overlaps the kernels: not busy time
            else              prof->add_event("h2d_copy", e, double(bytes), true);
        }
    }

    // Staged experts uses[at, end) into their cache slots. They are neighbours in the half, from place `src` on. In-order queue: earlier
    // readers of an evicted slot are done.
    void install(const Plan& p, size_t half, int at, int end, int src = 0) {
        using namespace nemochonk;
        const uint8_t* card = stage_half(half) + size_t(src) * kExpertBytes;
        ScopedProfSink sink(prof, opt.xetile16 ? "moe_pack_xetile16" : "moe_copy_raw", double(end - at) * double(kExpertBytes));
        if (opt.xetile16) {
            half_read[half] = prof_emit(launch_pack_experts_xetile16(dev->q, card, d_cache, p.slots + at, end - at));
            return;
        }
        for (int i = at; i < end; ++i)
            half_read[half] = prof_emit(dev->q.memcpy(d_cache + size_t(uses[size_t(i)].slot) * kExpertDwords,
                                                      card + size_t(i - at) * kExpertBytes, kExpertBytes));
    }

    void run_cached(const Plan& p, int at, int end, int M) {
        using namespace nemochonk;
        if (at == end) return;
        if (!opt.xetile16) {
            run_raw(p, reinterpret_cast<const uint8_t*>(d_cache), at, end);
            return;
        }
        const ExpertGroup* groups = p.groups + uses[size_t(at)].group0;
        const int n = uses[size_t(end)].group0 - uses[size_t(at)].group0;
        {
            ScopedProfSink sink(prof, "moe_up", double(n) * double(kUpBytes));
            prof_emit(launch_expert_up_xetile16(dev->q, d_cache, p.jobs, groups, n, d_latent, d_h, kLatent, kExpertFF, M));
        }
        ScopedProfSink sink(prof, "moe_down", double(n) * double(kDownBytes));
        prof_emit(launch_expert_down_xetile16(dev->q, d_cache, p.jobs, groups, n, d_h, d_y, kExpertFF, kLatent, M, opt.down_retile));
    }

    // Experts in the file layout; base is what their slots count from.
    sycl::event run_raw(const Plan& p, const uint8_t* base, int at, int end) {
        using namespace nemochonk;
        const int job0 = uses[size_t(at)].job0, n = uses[size_t(end)].job0 - job0;
        {
            ScopedProfSink sink(prof, "moe_up", double(end - at) * double(kUpBytes));
            prof_emit(launch_expert_up(dev->q, base, p.jobs + job0, n, d_latent, d_h));
        }
        ScopedProfSink sink(prof, "moe_down", double(end - at) * double(kDownBytes));
        return prof_emit(launch_expert_down(dev->q, base, p.jobs + job0, n, d_h, d_y));
    }

    // ---- Two or four cards -----------------------------------------------------------------------------------------

    bool ep_active() const { return ep_world > 1; }
    DeviceContext& ep_dev(int r) { return r == 0 ? *dev : *ep_peers[size_t(r) - 1].dev; }
    uint32_t*& ep_experts(int r) { return r == 0 ? d_ep_experts : ep_peers[size_t(r) - 1].d_experts; }

    static void check_ep_cards(const std::vector<int>& cards, size_t n_gpus) {
        for (size_t i = 0; i < cards.size(); ++i) {
            if (cards[i] < 0 || size_t(cards[i]) >= n_gpus)
                throw std::runtime_error("Invalid NemoChonk GPU card index " + std::to_string(cards[i]) + " (" + std::to_string(n_gpus) +
                                         " cards found)");
            if (std::find(cards.begin(), cards.begin() + std::ptrdiff_t(i), cards[i]) != cards.begin() + std::ptrdiff_t(i))
                throw std::invalid_argument("NemoChonk: card " + std::to_string(cards[i]) + " is listed twice");
        }
    }

    // Whether every peer is done. Each queue is asked, whatever the others say.
    bool ep_peers_idle() noexcept {
        bool idle = true;
        for (EpPeer& p : ep_peers) idle = queue_idle(p.dev->q) && idle;
        return idle;
    }
    // Unmaps the master's memory from the peers. Every queue must be idle, and the memory still allocated.
    [[nodiscard]] bool close_ep_p2p() noexcept {
        ep_p2p = false;
        bool all_closed = true;
        for (EpPeer& p : ep_peers) {
            p.p2p_latent = nullptr;
            p.p2p_y = nullptr;
            void* const base = p.p2p_base;
#if defined(B70_HAS_L0_BCS_INTEROP)
            if (!base) continue;
            try {
                const auto ctx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(p.dev->ctx);
                if (const auto rc = L0FastApi::get().close_ipc(ctx, base); rc != ZE_RESULT_SUCCESS) {
                    std::fprintf(stderr, "[nemochonk] card %d: a peer mapping was not closed (Level Zero 0x%x)\n", p.dev->card_idx, unsigned(rc));
                    all_closed = false;
                } else {
                    p.p2p_base = nullptr;
                }
            } catch (...) {
                all_closed = false;
            }
#else
            (void)base;
            p.p2p_base = nullptr;
#endif
        }
        return all_closed;
    }
    // Waits for every card, then closes the mappings. False: some card does not finish or a mapping fails to close, so nothing it may still reach is freed.
    [[nodiscard]] bool release_ep_p2p() noexcept {
        (void)drain_both();
        const bool master_idle = queue_idle(dev->q), peers_idle = ep_peers_idle();
        if (!master_idle || !peers_idle) return false;
        return close_ep_p2p();
    }
    // Over the loading of several cards: the destructor does not run for a constructor that throws, and the members would free the
    // master's memory with the mappings still open.
    struct EpLoadGuard {
        NemoChonkGraph& g;
        bool armed;
        explicit EpLoadGuard(NemoChonkGraph& graph) : g(graph), armed(graph.ep_active()) {}
        ~EpLoadGuard() { if (armed && g.dev && !g.release_ep_p2p()) g.quarantine(); }
        EpLoadGuard(const EpLoadGuard&) = delete;
        EpLoadGuard& operator=(const EpLoadGuard&) = delete;
    };

    // A context of its own for every card: a shared one would hold a host copy of each buffer.
    void open_ep_peers(const std::vector<int>& cards, const std::vector<sycl::device>& gpus) {
        ep_peers.reserve(cards.size() - 1);
        for (size_t r = 1; r < cards.size(); ++r) {
            auto dc = std::make_unique<DeviceContext>(gpus[size_t(cards[r])], cards[r]);
            apply_vram_cap_from_env(*dc, r, cards.size());
            ep_peers.emplace_back().dev = std::move(dc);   // never a peer without a device
        }
    }

    // The rest of the constructor once the master has everything but experts.
    void finish_ep_load() {
        if (opt.vram_experts_mib || opt.prewarm != Prewarm::Off || opt.lookahead)
            std::fprintf(stderr, "[nemochonk] EP=%d: every expert is on a card; VRAM_EXPERTS_MIB, PREWARM, DIRECT_DMA and LOOKAHEAD do nothing\n",
                         ep_world);
        alloc_ep_peer_scratch();
        init_ep_p2p();
        alloc_ep_experts();
        load_ep_experts();
        reset();
        print_ep_banner();
    }

    void alloc_ep_peer_scratch() {
        using namespace nemochonk;
        for (EpPeer& p : ep_peers) {
            p.d_tables = p.dev->alloc_dev<uint8_t>(kTableBytes);
            p.d_latent = p.dev->alloc_dev<float>(kEpLatentBytes / sizeof(float));
            p.d_h = p.dev->alloc_dev<float>(kMaxJobs * kExpertFF);
            p.d_y = p.dev->alloc_dev<float>(kEpYBytes / sizeof(float));   // 1.9 MiB; the self-test uses it as well
            p.h_tables = alloc_host<uint8_t>(kTableBytes);
        }
    }

    // B70_TP_P2P (default 1): the peers reach the master's latent rows and expert outputs directly. Else, or when that does not work, through
    // host memory: the same bits, slower.
    void init_ep_p2p() {
        std::string why = "B70_TP_P2P=0";
        if (b70::env_flag("B70_TP_P2P", true)) {
            why = connect_ep_p2p();
            if (why.empty()) {
                ep_p2p = true;
                return;
            }
            if (!release_ep_p2p()) throw std::runtime_error("NemoChonk: a card does not finish its work after peer access failed: " + why);
        }
        std::fprintf(stderr, "[nemochonk] EP=%d: no direct peer access (%s); latent rows and expert outputs go through host memory\n", ep_world,
                     why.c_str());
        h_ep_latent = alloc_host<float>(kEpLatentBytes / sizeof(float));
        for (EpPeer& p : ep_peers) p.h_y = alloc_host<float>(kEpYBytes / sizeof(float));
    }

    // Maps d_ep_io into every peer and tries it out. Empty when that worked, else the reason; the caller then closes what is open.
    std::string connect_ep_p2p() {
#if defined(B70_HAS_L0_BCS_INTEROP)
        constexpr auto kL0 = sycl::backend::ext_oneapi_level_zero;
        const L0FastApi& api = L0FastApi::get();
        if (!api.ipc_ok) return "Level Zero peer/IPC entry points not found";
        const auto card = [](const DeviceContext& dc) { return "card " + std::to_string(dc.card_idx); };
        try {
            for (int r = 0; r < ep_world; ++r)
                if (ep_dev(r).dev.get_backend() != kL0) return card(ep_dev(r)) + " is not a Level Zero device";
            const auto ctx0 = sycl::get_native<kL0>(dev->ctx);
            const auto dev0 = sycl::get_native<kL0>(dev->dev);
            for (EpPeer& p : ep_peers) {
                ze_bool_t can = 0;
                if (api.can_peer(sycl::get_native<kL0>(p.dev->dev), dev0, &can) != ZE_RESULT_SUCCESS || !can)
                    return card(*p.dev) + " cannot access " + card(*dev);
            }
            // The driver exports whole allocations, and SYCL may have cut d_ep_io out of a larger one.
            void* base = nullptr;
            size_t size = 0;
            if (api.addr_range(ctx0, d_ep_io, &base, &size) != ZE_RESULT_SUCCESS || !base) return "zeMemGetAddressRange failed on " + card(*dev);
            const uintptr_t b = reinterpret_cast<uintptr_t>(base), at = reinterpret_cast<uintptr_t>(d_ep_io);
            if (at < b || at - b > size || size - (at - b) < kEpIoBytes) return "the exchange buffer is outside its allocation";
            const size_t off = size_t(at - b);
            // One export for all peers, and never put back: the driver keys imported mappings by the number of the file descriptor and does
            // not forget them, so a number that is used again can map an old buffer (TPAllReduce::release_p2p()).
            ze_ipc_mem_handle_t handle{};
            if (api.get_ipc(ctx0, base, &handle) != ZE_RESULT_SUCCESS) return "zeMemGetIpcHandle failed on " + card(*dev);
            for (EpPeer& p : ep_peers) {
                void* mapped = nullptr;
                if (api.open_ipc(sycl::get_native<kL0>(p.dev->ctx), sycl::get_native<kL0>(p.dev->dev), handle, 0, &mapped) != ZE_RESULT_SUCCESS ||
                    !mapped)
                    return "zeMemOpenIpcHandle failed: " + card(*p.dev) + " <- " + card(*dev);
                p.p2p_base = mapped;   // from here on close_ep_p2p() closes it
                if (mapped == base || mapped == static_cast<void*>(d_ep_io)) return "the mapping on " + card(*p.dev) + " has the master's own address";
                p.p2p_latent = reinterpret_cast<const float*>(static_cast<const uint8_t*>(mapped) + off);
                p.p2p_y = reinterpret_cast<float*>(static_cast<uint8_t*>(mapped) + off + ep_y_offset);
            }
            return test_ep_p2p();
        } catch (const std::exception& e) {
            return e.what();
        }
#else
        return "built without Level Zero interop";
#endif
    }

    // Both directions of every mapping, over their whole length. Twice with other values: the second round also fails when a card still
    // sees what it had read before the other one wrote. Copies only, no kernel of ours. Empty when all is well.
    std::string test_ep_p2p() {
        static std::atomic<uint32_t> next_tag{1};   // never the same twice in a process, so an old buffer cannot pass
        constexpr size_t kWords = kEpYBytes / sizeof(uint32_t);
        HostPages<uint32_t> want = alloc_host<uint32_t>(kWords), got = alloc_host<uint32_t>(kWords);
        // If a copy wait throws without confirming completion, wait for all cards before freeing want/got; leak them if any card stays busy.
        struct Guard {
            NemoChonkGraph& g;
            HostPages<uint32_t>& want;
            HostPages<uint32_t>& got;
            bool armed = true;
            Guard(NemoChonkGraph& graph, HostPages<uint32_t>& w, HostPages<uint32_t>& gt) : g(graph), want(w), got(gt) {}
            ~Guard() {
                if (!armed) return;
                (void)g.drain_both();
                const bool master_idle = queue_idle(g.dev->q), peers_idle = g.ep_peers_idle();
                if (!master_idle || !peers_idle) {
                    (void)want.release();
                    (void)got.release();
                }
            }
            Guard(const Guard&) = delete;
            Guard& operator=(const Guard&) = delete;
        } guard(*this, want, got);
        const auto fill = [&](size_t bytes) {
            uint32_t x = next_tag.fetch_add(1, std::memory_order_relaxed) * 0x9E3779B1u;
            for (size_t i = 0; i < bytes / sizeof(uint32_t); ++i) want[i] = x += 0x6D2B79F5u;
        };
        const auto copy = [](sycl::queue& q, void* dst, const void* src, size_t bytes) { q.memcpy(dst, src, bytes).wait_and_throw(); };
        for (int round = 0; round < 2; ++round) {
            for (EpPeer& p : ep_peers) {
                sycl::queue &q = dev->q, &pq = p.dev->q;
                fill(kEpLatentBytes);
                copy(q, d_latent, want.get(), kEpLatentBytes);
                copy(pq, p.d_latent, p.p2p_latent, kEpLatentBytes);   // as latent_moe_ep() does
                copy(pq, got.get(), p.d_latent, kEpLatentBytes);
                if (std::memcmp(got.get(), want.get(), kEpLatentBytes) != 0) {
                    guard.armed = false;
                    return "self-test: card " + std::to_string(p.dev->card_idx) + " does not read what the master wrote";
                }
                fill(kEpYBytes);
                copy(pq, p.d_y, want.get(), kEpYBytes);
                copy(pq, p.p2p_y, p.d_y, kEpYBytes);
                copy(q, d_h, d_y, kEpYBytes);   // read by the card, not by the host
                copy(q, got.get(), d_h, kEpYBytes);
                if (std::memcmp(got.get(), want.get(), kEpYBytes) != 0) {
                    guard.armed = false;
                    return "self-test: the master does not read what card " + std::to_string(p.dev->card_idx) + " wrote";
                }
            }
        }
        guard.armed = false;
        return {};
    }

    // The last allocation on every card: its share of the experts, as slots of all 28 layers.
    void alloc_ep_experts() {
        using namespace nemochonk;
        std::array<int, ep::kMaxRanks> cap{};
        for (int r = 0; r < ep_world; ++r) {
            const DeviceContext& dc = ep_dev(r);
            const size_t limit = card_budget(dc), room = limit > dc.total_vram_bytes ? limit - dc.total_vram_bytes : 0;
            cap[size_t(r)] = static_cast<int>(std::min<size_t>(kExperts, room / (size_t(kMoeLayers) * kExpertBytes)));
        }
        std::string err;
        ep_part = ep::compute_ep_partition(ep_world, cap.data(), &err);
        if (!err.empty())
            throw std::runtime_error("NemoChonk: the experts do not fit on " + std::to_string(ep_world) + " cards: " + err +
                                     "; lower --ctx, drop --draft or use more cards");
        for (int r = 0; r < ep_world; ++r)
            if (const size_t n = size_t(ep_part.count[size_t(r)]); n > 0)
                ep_experts(r) = ep_dev(r).alloc_dev<uint32_t>(size_t(kMoeLayers) * n * kExpertDwords);
    }

    // Every bank in file order, 32 experts at a time: into host memory, to the owners of these experts, into their slots. Neither the
    // page cache nor this process keeps the banks.
    void load_ep_experts() {
        using namespace nemochonk;
        static_assert(kUpBytes == kDownBytes);
        constexpr int kBatch = 32;
        constexpr size_t kBatchBytes = size_t(kBatch) * kUpBytes, kPage = 4096;
        const std::vector<Bank> banks = banks_in_file_order();
        if (banks.size() != 2 * size_t(kMoeLayers) || host_expert_bytes != size_t(kEpExperts) * kExpertBytes)
            throw std::logic_error("NemoChonk: unexpected size of the expert banks");
        const auto t0 = Clock::now();
        HostPages<uint8_t> host = alloc_host<uint8_t>(kBatchBytes);
        std::array<std::optional<TempDevice>, ep::kMaxRanks> stage;
        for (int r = 0; r < ep_world && opt.xetile16; ++r) {
            if (ep_part.count[size_t(r)] == 0) continue;
            stage[size_t(r)].emplace(ep_dev(r), kBatchBytes);
            if (!stage[size_t(r)]->ptr)
                throw std::runtime_error("NemoChonk: no memory for a staging buffer on card " + std::to_string(ep_dev(r).card_idx));
        }
        // An error waits for all cards before any buffer above goes. If one does not finish, its copies may still read `host`.
        struct Guard {
            NemoChonkGraph& g;
            HostPages<uint8_t>& host;
            bool armed = true;
            Guard(NemoChonkGraph& graph, HostPages<uint8_t>& h) : g(graph), host(h) {}
            ~Guard() {
                if (!armed) return;
                (void)g.drain_both();
                const bool master_idle = queue_idle(g.dev->q), peers_idle = g.ep_peers_idle();
                if (!master_idle || !peers_idle) (void)host.release();
            }
            Guard(const Guard&) = delete;
            Guard& operator=(const Guard&) = delete;
        } guard(*this, host);

        std::unique_ptr<MappedFile> f;
        for (const Bank& b : banks) {
            if (!f || f->path != (*b.file)->path) f = open_sequential((*b.file)->path);
            const int N = b.is_down ? kLatent : kExpertFF, K = b.is_down ? kExpertFF : kLatent;
            size_t dropped = b.offset / kPage * kPage;
            for (int e0 = 0; e0 < kExperts; e0 += kBatch) {
                const int e1 = std::min(e0 + kBatch, kExperts);
                const size_t end = b.offset + size_t(e1) * kUpBytes;
                f->read_at(host.get(), size_t(e1 - e0) * kUpBytes, b.offset + size_t(e0) * kUpBytes);
#ifndef _WIN32
                // Only a hint: a failure costs memory. Whole pages, so the next range starts with the page this one ends in.
                (void)::posix_fadvise(f->fd, static_cast<off_t>(dropped), static_cast<off_t>(end - dropped), POSIX_FADV_DONTNEED);
#endif
                dropped = end / kPage * kPage;
                for (int r = 0; r < ep_world; ++r) {
                    const int lo = std::max(e0, ep_part.begin[size_t(r)]), hi = std::min(e1, ep_part.begin[size_t(r)] + ep_part.count[size_t(r)]);
                    if (lo >= hi) continue;
                    sycl::queue& q = ep_dev(r).q;
                    const uint8_t* const from = host.get() + size_t(lo - e0) * kUpBytes;
                    uint8_t* const card = opt.xetile16 ? stage[size_t(r)]->ptr : nullptr;
                    if (card) q.memcpy(card, from, size_t(hi - lo) * kUpBytes);
                    for (int e = lo; e < hi; ++e) {
                        uint32_t* const to = ep_experts(r) + size_t(ep_part.local_slot(b.layer->moe_index, e)) * kExpertDwords +
                                             (b.is_down ? kUpDwords : 0);
                        if (card) launch_pack_xetile16_mxfp4(q, card + size_t(e - lo) * kUpBytes, to, N, K);
                        else      q.memcpy(to, from + size_t(e - lo) * kUpBytes, kUpBytes);
                    }
                }
                drain();   // all cards: `host` and the staging buffers are written again
            }
        }
        guard.armed = false;
        std::fprintf(stderr, "[nemochonk] EP=%d: %.2f GiB of experts onto the cards in %.1f s\n", ep_world,
                     double(host_expert_bytes) / double(1u << 30), ms_since(t0) / 1000.0);
        for (Layer& L : layers) {   // nothing reads the files again
            L.up_exps = L.down_exps = nullptr;
            L.up_file = L.down_file = nullptr;
        }
        expert_files.clear();
        host_expert_bytes = 0;
    }

    void print_ep_banner() {
        using namespace nemochonk;
        std::string split, vram;
        int resident = 0;
        for (int r = 0; r < ep_world; ++r) {
            const int n = ep_part.count[size_t(r)];
            char one[64];
            std::snprintf(one, sizeof one, "%s%d:%d", r ? "," : "", ep_dev(r).card_idx, n);
            split += one;
            std::snprintf(one, sizeof one, "%s%d:%.1f", r ? "," : "", ep_dev(r).card_idx, double(ep_dev(r).total_vram_bytes) / double(1u << 20));
            vram += one;
            resident += n * kMoeLayers;
        }
        std::fprintf(stderr,
                     "[nemochonk] EP=%d p2p=%d experts=%d/%d experts_per_layer=[%s] vram_gib=%.2f vram_mib=[%s] host_experts=0 kv=f16 "
                     "xetile16=%d prefetch=%d mtp=%d hnorm_post=%d q8_fast=%d shadow=%d gdp_fuse=%d q8_fuse=%d batched_argmax=%d "
                     "down_retile=%d hc_fuse=%d fast_route=%d q8_v2=%d gdp_v2=%d hc_v2=%d mtp_conf_tau=%.4g mqa_v2=%d mtp_tau_cont=%s "
                     "mtp_tau_verify=%s\n",
                     ep_world, int(ep_p2p), resident, kEpExperts, split.c_str(), double(total_vram_bytes()) / double(1u << 30), vram.c_str(),
                     int(opt.xetile16), int(opt.prefetch), mtp_draft_count(), int(mtp && opt.mtp_hnorm_post), int(!q8_planar.empty()),
                     int(mtp ? mtp->shadow_mode : q8fast::Shadow::off), int(opt.gdp_fuse), int(q8_fused()), int(opt.batched_argmax),
                     int(opt.down_retile), int(opt.hc_fuse), int(opt.fast_route), int(q8_v2_active()), int(gdp_v2_active()),
                     int(hc_v2_active()), double(conf_tau()), int(opt.mqa_v2), tau_text(tau_cont()).c_str(), tau_text(tau_verify()).c_str());
    }

    // The jobs of one card, whose table `tables` holds on that card: h, then y. acc: the profile, or null for a peer, since the clocks of
    // two cards do not compare.
    void run_ep_experts(sycl::queue& q, const uint32_t* experts, const uint8_t* tables, const nemochonk::ep::EpRankPlan& p, const float* latent,
                        float* h, float* y, int M, ProfAccum* acc) {
        using namespace nemochonk;
        const auto* const jobs = reinterpret_cast<const ExpertJob*>(tables);
        const auto* const groups = reinterpret_cast<const ExpertGroup*>(tables + p.groups_at);
        const auto* const raw = reinterpret_cast<const uint8_t*>(experts);   // the file layout knows jobs only
        const double n = opt.xetile16 ? p.n_groups : p.n_experts;            // for the profile, as run_cached() and run_raw() count
        {
            ScopedProfSink sink(acc, "moe_up", n * double(kUpBytes));
            prof_emit(opt.xetile16 ? launch_expert_up_xetile16(q, experts, jobs, groups, p.n_groups, latent, h, kLatent, kExpertFF, M)
                                   : launch_expert_up(q, raw, jobs, p.n_jobs, latent, h));
        }
        ScopedProfSink sink(acc, "moe_down", n * double(kDownBytes));
        prof_emit(opt.xetile16 ? launch_expert_down_xetile16(q, experts, jobs, groups, p.n_groups, h, y, kExpertFF, kLatent, M, opt.down_retile)
                               : launch_expert_down(q, raw, jobs, p.n_jobs, h, y));
    }

    // latent_moe() on several cards. Everything on the master up to here is on dev->q, which is in order: once ids_ready is over, so are the
    // last block's reads of d_y and its copies out of h_tables and h_y.
    void latent_moe_ep(const Layer& L, int M) {
        using namespace nemochonk;
        sycl::queue& q = dev->q;
        if (!opt.prefetch) route(L, M);
        {
            ScopedProfSink sink(prof, "shexp");
            dense_ffn(L, d_cur, d_shortcut, M);   // the shortcut has been consumed; it now holds the shared output
        }
        {
            HostTimer t(prof, "routed_wait");
            ids_ready.wait_and_throw();
            ep_latent_ready.wait_and_throw();
        }
        std::array<ep::EpRankPlan, ep::kMaxRanks> plans;
        {
            HostTimer t(prof, "ep_plan");
            std::array<uint8_t*, ep::kMaxRanks> tables{h_tables[0].get()};
            for (size_t i = 0; i < ep_peers.size(); ++i) tables[i + 1] = ep_peers[i].h_tables.get();
            ep::plan_ep_layer<ExpertJob, ExpertGroup>(h_ids.get(), M, L.moe_index, ep_part, tables, plans);
        }
        bool any_peer = false;
        for (int r = 0; r < ep_world; ++r) {
            ep_lookups += uint64_t(plans[size_t(r)].n_experts);
            any_peer = any_peer || (r > 0 && plans[size_t(r)].n_experts > 0);
        }
        const size_t latent_bytes = size_t(M) * kLatent * sizeof(float), y_bytes = latent_bytes * kExpertsUsed;
        if (any_peer && !ep_p2p) {
            HostTimer t(prof, "ep_latent_d2h");
            q.memcpy(h_ep_latent.get(), d_latent, latent_bytes).wait_and_throw();
        }
        for (size_t i = 0; i < ep_peers.size(); ++i) {
            EpPeer& p = ep_peers[i];
            const ep::EpRankPlan& plan = plans[i + 1];
            if (plan.n_experts == 0) continue;
            sycl::queue& pq = p.dev->q;
            pq.memcpy(p.d_tables, p.h_tables.get(), plan.table_bytes);
            pq.memcpy(p.d_latent, ep_p2p ? p.p2p_latent : h_ep_latent.get(), latent_bytes);
            run_ep_experts(pq, p.d_experts, p.d_tables, plan, p.d_latent, p.d_h, ep_p2p ? p.p2p_y : p.d_y, M, nullptr);
        }
        if (const ep::EpRankPlan& own = plans[0]; own.n_experts > 0) {
            {
                ScopedProfSink sink(prof, "moe_tables", double(own.table_bytes));
                prof_emit(q.memcpy(d_tables, h_tables[0].get(), own.table_bytes));
            }
            run_ep_experts(q, d_ep_experts, d_tables, own, d_latent, d_h, d_y, M, prof);
        }
        // A copy into pageable memory holds this thread until its queue has reached it, so these come after the launches of every card.
        std::array<sycl::event, ep::kMaxRanks> peer_ev;
        for (size_t i = 0; i < ep_peers.size(); ++i) {
            if (plans[i + 1].n_experts == 0) continue;
            EpPeer& p = ep_peers[i];
            if (!ep_p2p) p.dev->q.memcpy(p.h_y.get(), p.d_y, y_bytes);
            peer_ev[i + 1] = p.dev->q.ext_oneapi_submit_barrier();
        }
        {
            HostTimer t(prof, "ep_peer_wait");
            for (size_t r = 1; r < size_t(ep_world); ++r)
                if (plans[r].n_experts > 0) peer_ev[r].wait_and_throw();
        }
        if (any_peer && !ep_p2p) {   // the rows each peer owns, neighbours in one copy. Every row has one owner
            const int n = M * kExpertsUsed;
            for (int j = 0, end; j < n; j = end) {
                const int r = ep_part.owner_of(h_ids[size_t(j)]);
                for (end = j + 1; end < n && ep_part.owner_of(h_ids[size_t(end)]) == r;) ++end;
                if (r == 0) continue;
                q.memcpy(d_y + size_t(j) * kLatent, ep_peers[size_t(r) - 1].h_y.get() + size_t(j) * kLatent,
                         size_t(end - j) * kLatent * sizeof(float));
            }
        }
        finish_moe(L, M);
    }

    // B70_NEMOCHONK_ASYNC_H2D. route() posts a job that reads the ids, plans the block (cache, uses, first_job, next_job, h_ids and one of
    // h_tables belong to it until it announces the plan) and copies the first batch. It never launches on dev->q and never touches prof:
    // timings and events come back in `handoff`.
    // The last member of all, so the thread ends before anything it uses.
    std::unique_ptr<nemochonk::OneJobThread> h2d;
};

} // namespace b70
