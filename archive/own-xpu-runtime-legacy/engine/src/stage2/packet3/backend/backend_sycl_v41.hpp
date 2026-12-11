// Backend41: SYCL executor for the DeepSeek V4.1 Flash decode step on B70s.
//
// Placement for 6 cards of 31.9 GiB, packed by exact placement.tsv bytes
// (layers are 3.1-4.8 GB, growing with depth):
//   t0: embed+L0-7 (26.7)  t1: L8-14 (26.6)  t2: L15-21 (28.4)
//   t3: L22-27 (27.2)      t4: L28-33 (28.7) t5: L34-39+head (27.8+0.5)
//
// Host-memory rules (measured 2026-11-09 on the 15 GiB six-card host; the
// earlier design froze the machine four times, see
// notes/2026-11-09-dsv41-device-load-host-memory.md):
// * ONE SYCL CONTEXT PER CARD. In a context that holds several cards every
//   device-USM byte is also populated in host RAM (1:1; 6 GiB on the card
//   cost 6 GiB of MemAvailable). In a one-card context 28 GiB on the card
//   cost 56 MiB. A shared context can never hold this 154 GiB model.
// * NEVER OVERCOMMIT A CARD. xe does not fail an allocation that does not
//   fit: it evicts other buffers (ours or another process's) from VRAM into
//   host RAM. We read each card's free memory first and refuse to start.
// * Bounded upload: weights go disk -> 32 MiB staging buffer -> card, one
//   thread per card, with a MemAvailable floor that aborts the load.
// * No device-to-device copies; inter-card traffic is staged through host.
//
// Design:
// * Activations ("streams", 4 x 5120 bf16 = 40 KB) migrate card-to-card as
//   layers advance; all other cross-card reads are served by mirrored state.
// * compress_kv rows (4 publishers) and index keys are mirrored on every
//   active card; a publish appends one row everywhere. Window rings are per
//   layer and live on the layer's card.
// * Weights are uploaded raw (GGUF row bytes); device gemv decodes with
//   iq3::element.
//
// Decode-only v1: prefill runs in the CPU reference runner; its state is
// handed off through a state dump, then decode steps run here.
//
// Options select a layer range so a subset of cards can be validated against
// the CPU reference trace (prefix: layers 0..N with no head; segment: streams
// injected from the reference at the first layer).
#pragma once
#ifndef OWN_RT_HOST_ONLY
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <condition_variable>
#include <sys/resource.h>
#include <cxxabi.h>
#include <deque>
#include <fcntl.h>
#include <fstream>
#include <map>
#include <mutex>
#include <pthread.h>
#include <source_location>
#include <sched.h>
#include <set>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
#include <tuple>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include "stage2/packet3/backend/trace_tags_v41.hpp"
#include "stage2/packet3/kernels/pack_v41.hpp"
#include "stage2/packet3/kernels/sycl_v41.hpp"
#include "stage2/packet3/kernels/sycl_v41_routed_r2.hpp" // routed expert kernels, bitwise production's (r2)
#include "stage2/packet3/kernels/sycl_v41_attn.hpp" // sparse attention in one or two launches, bitwise production's (attn a1)
#include "stage2/packet3/kernels/sycl_v41_idxfilt.hpp" // matrix-engine pre-filter of the index scores (idxfilt-1, OWN_IDX_FILT)
#include "stage2/packet3/kernels/sycl_v41_qboff.hpp" // query-b rows of the 16-head cards from their neighbours (qb-off-1)
#include "stage2/packet3/kernels/sycl_v41_draft.hpp"
#include "stage2/packet3/kernels/sycl_v41_k7.hpp" // K7: the stream mix's dot partials carried by the h exchange (OWN_K7)
#include "stage2/packet3/kernels/sycl_v41_fl.hpp" // fl-1: one-token norms folded into their consumers (OWN_FL)
#include "stage2/packet3/step/plan_v41.hpp"
#include "stage2/packet3/kernels/sycl_v41_routed_rux.hpp" // row-tiled prompt-block routed rows (rux-1, OWN_MT_RUX)
#include "stage2/packet3/kernels/sycl_v41_routed_rux4.hpp" // software-pipelined prompt-block routed rows (rux4-1, OWN_RUX4)
#include "stage2/packet3/kernels/sycl_v41_routed_rux5.hpp" // one-token / check routed rows, gathers first (rux5-1, OWN_RUX5)
#include "stage2/packet3/kernels/sycl_v41_routed_rux6.hpp" // prompt-block routed rows + x prefetches (rux6-1, OWN_RUX6)
#include "stage2/packet3/kernels/sycl_v41_routed_rux7.hpp" // prompt-block Q2_K routed down on the expert groups (rux7-1, OWN_RUX7)
#include "stage2/packet3/kernels/sycl_v41_routed_rux9.hpp" // prompt-block routed rows, x staged once in local memory (rux9-1, OWN_RUX9)
#include "stage2/packet3/kernels/sycl_v41_xll.hpp" // the pull exchange in one PCIe round trip (xll-1, OWN_XLL)
#include "stage2/packet3/kernels/sycl_v41_pace.hpp" // the 16-head cards' q_b / output-a rows at checks (pace-1, OWN_MT_PACE)
#include "stage2/packet3/kernels/sycl_v41_ck2.hpp" // checks' FFN norm + dots + router in one launch, dot rows as work-groups (ck2-1, OWN_CK2)
#include "stage2/packet3/kernels/sycl_v41_xchg2.hpp" // decode / check exchanges as peer-ordered pushes (xchg2-1, OWN_XPUSH2)
#include <level_zero/ze_api.h>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/ext/oneapi/backend/level_zero.hpp>
#include <variant>

namespace own41 {

// the pull exchange pinned to 128 registers (OWN_XPULL_GRF=128). The build's auto mode gives the lambda form 256,
// so each of the 83 exchanges per one-token step sits between 128-register kernels and costs two register-mode
// changes (~1 us of device idle each in tl85's timeline; gs1: ~2.9 us per 256-register kernel by the host clock).
// At 128 registers the kernel spills 256 bytes (17 references; tools/perf/xpull_grf_tu.cpp's dump). Same code.
struct XPullK128 {
    ops41sycl::XchgPull x;
    float *p0, *p1, *p2, *p3, *p4, *p5;
    uint32_t *err;
    void operator()(sycl::nd_item<1> it) const { x(it, p0, p1, p2, p3, p4, p5, err); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<32>};
    }
};
// xchg2-1 (OWN_XPUSH2): the peer-ordered push exchange (ops41sycl::XchgQ) at 128 registers, SIMD32, as XPullK128; the
// peer pointers and the card's counter words are this functor's own fields (direct kernel arguments)
struct XQK128 {
    ops41sycl::XchgQ x;
    float *p0, *p1, *p2, *p3, *p4, *p5;
    uint32_t *cnt, *err;
    void operator()(sycl::nd_item<1> it) const { x(it, p0, p1, p2, p3, p4, p5, cnt, err); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<32>};
    }
};
// OWN_MT_DSPLIT: XPullK128 with a second region (ops41sycl::XchgPull2); the peer pointers are this functor's own
// fields (direct kernel arguments), as in XPullK128
struct XPullK128x2 {
    ops41sycl::XchgPull2 x;
    float *p0, *p1, *p2, *p3, *p4, *p5;
    uint32_t *err;
    void operator()(sycl::nd_item<1> it) const { x(it, p0, p1, p2, p3, p4, p5, err); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<32>};
    }
};
// OWN_PX: XPullK128 / XPullK128x2 built for 256 registers (the exchange queue's pulls that run beside 256-register
// work: a 128- and a 256-register launch never share a card). The same code, the same copy.
struct XPullK256 {
    ops41sycl::XchgPull x;
    float *p0, *p1, *p2, *p3, *p4, *p5;
    uint32_t *err;
    void operator()(sycl::nd_item<1> it) const { x(it, p0, p1, p2, p3, p4, p5, err); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<32>};
    }
};
struct XPullK256x2 {
    ops41sycl::XchgPull2 x;
    float *p0, *p1, *p2, *p3, *p4, *p5;
    uint32_t *err;
    void operator()(sycl::nd_item<1> it) const { x(it, p0, p1, p2, p3, p4, p5, err); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<256>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<32>};
    }
};
// OWN_PX_BCS (bcs-1): the copy flags' wait (ops41sycl::XchgWaitB) on qs at 128 registers, one sub-group of 32; the
// arena and the error word are direct kernel arguments
struct XWaitBK128 {
    ops41sycl::XchgWaitB x;
    float *mine;
    uint32_t *err;
    void operator()(sycl::nd_item<1> it) const { x(it, mine, err); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<32>};
    }
};
// OWN_XLL: the one-trip pull (ops41sycl::XchgPullL, kernels/sycl_v41_xll.hpp) at 128 registers, as XPullK128; the
// peer pointers are this functor's own fields (direct kernel arguments)
template <typename X> struct XPullLK128 {
    X x;
    float *p0, *p1, *p2, *p3, *p4, *p5;
    uint32_t *cnt, *err;
    void operator()(sycl::nd_item<1> it) const { x(it, p0, p1, p2, p3, p4, p5, cnt, err, nullptr); }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<32>};
    }
};

// OWN_XL2: a cache prefetch of up to three row ranges (64-byte lines), 128 registers (the exchange beside it is
// XPullK128 / XchgP at 128: no register-mode change), few work-groups (one wave: a multi-wave launch dispatched
// first would hold the exchange back until its last wave, xov). Reads nothing back, writes nothing.
struct L2PfK128 {
    const uint8_t *a0, *a1, *a2;
    unsigned l0, l1, l2;
    void operator()(sycl::nd_item<1> it) const {
        namespace ex = sycl::ext::oneapi::experimental;
        const unsigned n = l0 + l1 + l2, st = (unsigned)it.get_global_range(0);
        for (unsigned i = (unsigned)it.get_global_linear_id(); i < n; i += st) {
            const uint8_t *q = i < l0 ? a0 + (size_t)i * 64
                               : i < l0 + l1 ? a1 + (size_t)(i - l0) * 64 : a2 + (size_t)(i - l0 - l1) * 64;
            ex::prefetch((void *)q, ex::properties{ex::prefetch_hint_L3});
        }
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
                                                           sycl::ext::oneapi::experimental::sub_group_size<32>};
    }
};

inline long meminfo_kb(const char *key) {
    std::ifstream f("/proc/meminfo");
    std::string k, rest;
    long v;
    while (f >> k >> v) {
        std::getline(f, rest);
        if (k == std::string(key) + ":") return v;
    }
    return -1;
}

// ---- weight store: placement.tsv + shards.tsv (runner format) -------------
struct WeightTab {
    struct E {
        iq3::Type type;
        const uint8_t *ptr;
        long rows = 1, cols = 1, experts = 0;
        int shard = -1; // index into paths
        off_t off = 0;  // absolute file offset of the tensor bytes
    };
    std::unordered_map<std::string, E> w;
    std::vector<std::pair<const uint8_t *, size_t>> maps;
    std::vector<int> fds;
    std::vector<std::string> paths;
    ~WeightTab() {
        for (auto &[p, s] : maps) munmap((void *)p, s);
        for (int fd : fds) close(fd);
    }
    const E &at(const std::string &n) const {
        auto it = w.find(n);
        if (it == w.end()) throw std::invalid_argument("weight missing " + n);
        return it->second;
    }
    size_t row_bytes(const E &e) const {
        auto l = iq3::layout(e.type);
        return (size_t)(e.cols / l.elements) * l.bytes;
    }
    size_t bytes(const E &e) const {
        return row_bytes(e) * e.rows * (e.experts ? e.experts : 1);
    }
};

inline void load_weights(WeightTab &S, const std::string &placement,
                         const std::map<std::string, std::pair<std::string, long>> &shards) {
    std::map<std::string, std::pair<int, long>> base; // shard name -> (index, data start)
    for (auto &[name, pd] : shards) {
        int fd = open(pd.first.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("open shard " + pd.first);
        struct stat st;
        fstat(fd, &st);
        auto *p = (const uint8_t *)mmap(nullptr, st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (p == MAP_FAILED) throw std::runtime_error("mmap " + pd.first);
        base[name] = {(int)S.maps.size(), pd.second};
        S.maps.push_back({p, (size_t)st.st_size});
        S.fds.push_back(fd);
        S.paths.push_back(pd.first);
    }
    std::ifstream f(placement);
    if (!f) throw std::runtime_error("placement unreadable");
    std::string shard, name, comp;
    long kind, offset, size, layer, mask, rank;
    while (f >> shard >> name >> comp >> kind >> offset >> size >> layer >> mask >> rank) {
        std::vector<long> dims(rank);
        for (auto &d : dims) f >> d;
        WeightTab::E e;
        e.type = (iq3::Type)kind;
        auto [si, ds] = base.at(shard);
        e.shard = si;
        e.off = (off_t)(ds + offset);
        e.ptr = S.maps[si].first + e.off;
        e.cols = dims[0];
        if (rank == 3) { e.experts = dims[2]; e.rows = dims[1]; }
        else e.rows = rank > 1 ? dims[1] : 1;
        if ((size_t)e.off + S.bytes(e) > S.maps[si].second)
            throw std::runtime_error("tensor past end of shard: " + name);
        S.w[name] = e;
    }
}

// ---- placement -------------------------------------------------------------
inline int tile_of_layer(int L) {
    static const int map[40] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1,
                                1, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3,
                                4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5};
    return map[L]; // 8,7,7,6,6,6 layers -> 26.6..28.7GB per card (tsv bytes)
}
inline int layer_of_name(const std::string &n) { // -1: not a block tensor
    if (n.rfind("blk.", 0) != 0) return -1;
    return std::stoi(n.substr(4, n.find('.', 4) - 4));
}

// ---- backend ---------------------------------------------------------------
class Backend41 {
public:
    // Activation storage between operators: F32 by default; -DOWN41_ACT_BF16
    // builds the original BF16-activation executor (see ops41sycl::ActBF16).
#ifdef OWN41_ACT_BF16
    using Act = ops41sycl::ActBF16;
    static constexpr const char *act_name = "bf16";
#else
    using Act = ops41sycl::ActF32;
    static constexpr const char *act_name = "f32";
#endif
    using act_t = Act::T;
    static constexpr int TILES = 6;
    static constexpr int HEAD_TILE = 5;
    static constexpr int HC_SEG = 8; // hc_mix column segments (part of the arithmetic contract)
    struct Options {
        int layer_begin = 0, layer_end = 40; // layers executed on device
        bool head = true;                    // output norm + logits + argmax
        std::vector<int> devices;            // SYCL gpu indices for the ACTIVE tiles, ascending tile order
        long host_floor_mib = 3072;          // abort the load below this MemAvailable
        int up_par = 6;                      // uppar-1 (OWN_UP_PAR, 2026-11-17): cards uploading weights at once (1..6)
        bool hc_legacy = false;              // pre-2026-11-09 FFN pre-mix (A/B only)
        bool generic_kernels = false;        // runtime-type gemv kernels (A/B against the specialized ones)
        bool packed = true;                  // packed device rows + packed kernels where available (pack_v41.hpp)
        bool gprof = false;                  // profiling queues: GPU time between profile marks, no waits (OWN_GPROF)
        bool kprof = false;                  // with gprof: also kernel time per kernel type (OWN_GPROF=2)
        bool small_fast = true;              // latency-bound forms of norm / hc mix / sparse attention (OWN_SMALL=0: old)
        bool debug = false;
        // tensor parallel (OWN_TP): every layer runs on all `tp` active cards at
        // once, each with a row slice of the big matrices; the cards swap slices
        // card to card (XchgP). 1 = the layer pipeline above. Needs the f32 build.
        int tp = 1;
        bool tp_threads = true; // one host thread per card (OWN_TP_THREADS; trace runs force 0)
        int tp_pin[7] = {-1, -1, -1, -1, -1, -1, -1}; // OWN_TP_PIN="c0,..,c5[,m]": card c's host thread on CPU c_c,
                                // the main thread on CPU m (-1 = left to the scheduler). On this host the six
                                // threads otherwise float and can share a physical core (CPU n and n + 8).
        int tp_w[6] = {};       // tp: relative shares per card of the expert / shared-expert / output-b / engram rows
                                // (OWN_TP_WEIGHTS="w0,..,w5", all 0 = equal): the cards holding two of the eight
                                // attention groups can take fewer. Every row's sums are the same on any card.
        int tp_vw[6] = {};      // ... of the vocabulary rows: head, draft Markov rows (OWN_TP_VWEIGHTS)
        int tp_heads[6] = {};   // tp: attention heads per card in units of 4 (OWN_TP_HEADS="3,3,3,3,2,2", sum 16; all 0:
                                // the eight groups of 8 heads whole, 8c/6 per card). A group split between two
                                // neighbours: each runs the attention of its own heads, the pair swaps those head
                                // outputs (XchgPair), each runs its half of the group's output-a rows.
        bool tp_heads_dr = false; // ... the DSpark draft's stages too (OWN_TP_HEADS_DR=1; else whole groups)
        unsigned tp_heads_min = 0; // ... only for blocks of at least this many tokens (OWN_TP_HEADS_MIN=m > 1; the
                                // others keep whole groups): every card holds the q_b / output-a rows of both
        unsigned qb_off = 0;    // tp one-token steps (qb-off-1, OWN_QB_OFF=k, 0 = off): each 16-head card's two light
                                // neighbours compute k of its query-b heads (the same per-row code and rope) and
                                // push them into its s.q; it runs only the other 16 - 2k heads' rows and waits for
                                // the pushes in its query rope launch (sycl_v41_qboff.hpp). Whole groups only
        unsigned qb_off_wg = 2; // ... work-groups of each push (OWN_QB_OFF_WG, 1..4; each raises its own flag)
        unsigned qb_off_m[7] = {}; // qb-off-2 (OWN_QB_OFF_M): k per block size M = 2..6 (tpm_layer; 0 = off): the
                                // helpers compute k heads for the block first, the 16-head card pulls them inside
                                // its own query-b launch (sycl_v41_qboff.hpp, QbmHeavyK). Whole groups only, k <= 4
        int prof_card = 0;      // tp: the card whose marks and kernels OWN_GPROF records (OWN_GPROF_CARD)
        bool hc_ride = true;    // tp: stream mix inside the next matrix launches (OWN_HC_RIDE=0: own launches)
        bool router16 = true;   // router rows (F32, every value exact in 16 bits) stored halved (OWN_ROUTER16=0: F32)
        bool diet = true;       // tp: neighbouring launches merged (OWN_DIET=0: one launch per operator as before)
        bool down_ex = false;   // tp: shared expert down rows inside the expert down launch (OWN_DOWN_EX=1; no gain)
        int pair_wg = 128;      // tp: work-groups of the expert gate+up launch (OWN_PAIR_WG)
        int norm_wg = 64;       // items per work-group of the one-token norm launches (the 5,120-wide norm with the
                                // stream-mix dots, the q_a / kv norms; OWN_NORM_WG = 64 / 128 / 512): each row is a
                                // sub-group either way (same values); 16 rows per group put the double-precision
                                // chains on 13 of the 32 cores (round 18 n5: 9.9 -> 6.0 us with OWN_NORM_FF; g81 in
                                // the engine 14.9 -> 8.2 us, plain answers +4.6 %). Default 64 since g81 (512: old)
        int down_wg = 128;      // work-groups of the expert down launch (OWN_DOWN_WG)
        int pair_wg_iq1 = 0;    // gate+up work-groups for IQ1_S experts, 0 = pair_wg (OWN_PAIR_WG_IQ1)
        bool pair_g128 = true; // (default since tp103; OWN_PAIR_G128=0: off) xperm-1: one-token IQ2_S gate+up (e form, no extra rows) pinned to 128 registers
                                // (RoutedIQ2SPe128; same code and outputs; OWN_PAIR_G128=1)
        bool dr_fc_split = true; // the draft's dsp.fc rows split across the cards + an exchange (OWN_DR_FC_SPLIT)
        bool dr_mxp = true; // the draft's MXFP4 experts packed (pk41 MXFP4) and run grouped by expert (OWN_DR_MXP)
        bool q2k_fast = true;    // layer 0's unpacked Q2_K expert rows through RoutedQ2KF (bitwise; OWN_Q2K_FAST)
        bool bf16_rows = true;   // BF16 rows (indexer, compressor) by block reads through GemvH16P (OWN_BF16_ROWS)
        bool rope_out = true;   // tp: inverse rope in the attention output's store (OWN_ROPE_OUT=0: own launch)
        bool att_out_c = false; // tp: the attention output from local memory, a column per lane (SparseOutJC;
                                // OWN_ATT_OUT_C, the same outputs as SparseOutJB)
        unsigned att_hg = 1;    // tp: the score's heads per sub-group, 1 (default since tg86), 2 or 4 (OWN_ATT_HG; fewer = more sub-groups,
                                // every (head, slot) sum the same; tools/bench/bench_attn_dec.cpp, 2026-11-11)
        bool att_pk = true;     // tp (default since tg86; OWN_ATT_PK=0: off): a trimmed list's softmax built for its slot count (SparseSoftmaxP<n>, 128
                                // registers; OWN_ATT_PK) instead of SparseSoftmaxPN<640> (256 registers: mode changes)
        bool att_m = true;      // tp: att_hg / att_pk also in multi-token blocks (guess checks, prompt blocks; default since
                                // tg88: traces identical; OWN_ATT_M=0: the old forms)
        unsigned att_m_max = 16; // ... only in blocks of at most this many tokens (OWN_ATT_M_MAX; tg88: the 3K read in
                                 // blocks of 256 301 against 306 tok/s without them)
        bool att_t = true;      // tp: sparse attention in one or two launches (default since tp97, tg96b; OWN_ATT_T=0: off; sycl_v41_attn.hpp, tools/
                                // bench/bench_attn_a1.cpp), where OWN_ATT_OUT_C runs, not with OWN_PF. One launch
                                // (SparseOutF: score tiles + the softmax + the output; one token: with the window
                                // append) where att_f_on says so, else two (SparseScoreT tiles, then SparseOutJE with
                                // the softmax). The same outputs, rope'd outputs, ring rows and lists bitwise; attn_w
                                // keeps the raw scores
        unsigned att_t_m_max = 8; // ... in blocks of at most this many tokens (OWN_ATT_T_M_MAX)
        unsigned att_t_hg = 8;  // ... two launches: heads per score work-group, 8 or 16 (OWN_ATT_T_HG; 16 builds at
                                // 256 registers: two register-mode changes)
        bool att_f = true;      // ... the one-launch form where it is faster (OWN_ATT_F=0: two launches only); its
                                // registers and tile heads per shape (sycl_v41_attn.hpp att_f_grf / att_f_s8)
        unsigned att_wa = 2;    // (default 2 since tp102, tg100; OWN_ATT_WA=0: off) ... blocks of up to 8 tokens: WindowAppendM's work inside that launch (SparseOutF) or
                                // the score launch (SparseScoreT) instead of its own launch (the same ring rows, lists and
                                // outputs bitwise). OWN_ATT_WA=1 (attn wa-1): in every such block, in att_f_on's form;
                                // =2 (attn wa-2): per shape as att_wa_form says (one launch, score launch or not at all)
        bool xtail = false;     // tp: each exchange runs in its producer launch's last work-group (OWN_XTAIL=1; slower)
        bool xpull = true;      // tp: exchanges whose largest slice is >= xpull_min bytes copy by loads from the peers
                                // (ops41sycl::XchgPull; stores into a peer run at ~1 GB/s here) (OWN_XPULL=0: stores)
        unsigned xpull_min = 8192; // (OWN_XPULL_MIN)
        bool xpull_lb = false;  // XchgPull::copy_lb, every peer's loads of a round first (OWN_XPULL_LB=1; slower, e81d)
        // xchg2-1 (2026-11-12, opt-in; bench /home/steve/dsv41-work/xchg2/bench/xlat.cpp): decode / check exchanges as
        // posted writes into one peer at a time (Backend41::x2_form). OWN_XPUSH2=1: classes 0x0F; OWN_XPUSH2_MASK=m:
        // bit 0 output-a of one token by XchgP (was a pull), 1 h rows of blocks of 2-6 tokens by XchgQ (were XchgPushM
        // at 2, pulls from 3), 2 expert activations of one token by XchgQ (pull), 3 output-a of 2 tokens by XchgQ (pull),
        // 4 expert activations of 2-3 tokens by XchgQ (pull), 5 output-a of 3-6 tokens by XchgQ (pull; not with
        // OWN_MT_DSPLIT's second region). 0: off (today's forms)
        unsigned xpush2 = 0x0Fu; // OWN_XPUSH2 (xchg2-1): default on since tp109; 0 = the tp108 exchanges
        // qkv-1 (2026-11-13, opt-in; /home/steve/dsv41-work/qkv/README.md, plan item D): each card computes only its
        // share of the q_a + kv rows (rows [qkr0, qkr1) of the 1,792 concatenated rows, 16-row units, equal shares)
        // into the arena region xqk (token t at xqk + t * 1,792: q_a rows, then kv rows), the shares are all-gathered
        // (exchange part XP_QKV; with OWN_XPUSH2 an XchgP below qkv_xq tokens, an XchgQ from there up to 6 tokens;
        // larger blocks the pull, use_pull) and both norms read the gathered rows there. Every row is computed by the
        // same row code over the same packed row bytes and the same activations as in today's launch, only on one
        // card (Backend41::qkv_share1 / qkv_share_m / qkv_share_big). Bits (OWN_QKV_SPLIT): 2 one-token steps, 4 blocks
        // of 2-6 tokens (checks, small prompt blocks), 8 prompt blocks of more than 6 tokens; none in OWN_PX halves or
        // the draft's block steps. OWN_QKV_SPLIT=1: all (14), the default since tp110 (qsp110: plain +1.8 %, guessing
        // +1.8-1.9 %, same answers). 0: off, the arena and every launch as before.
        unsigned qkv_split = 14;
        unsigned qkv_xq = 5;   // OWN_QKV_XQ: blocks of at least this many tokens gather by XchgQ, smaller ones by XchgP
        unsigned qkv_wg = 128; // OWN_QKV_WG: items per work-group of the share launch, 128 or 512 (a row is a sub-group
                               // either way; a sixth of the rows in work-groups of 16 rows leaves cores idle)
        unsigned qkv_form = 1; // OWN_QKV_FORM (blocks of 2-6 tokens): the share's rows as DenseRowsG<1> (1) or
                               // DenseRowsG<2> (2) pairs (bench_qkv: G1 the fastest share form at 2-6 tokens; every
                               // form sums each row and token as the one-token rows do, bit for bit)
        unsigned xpull_grf = 128; // 128 (default since tg87: +3.1 %, same traces): XchgPull built for 128 registers (XPullK128),
                                  // no register-mode change around each pull exchange; OWN_XPULL_GRF=0: auto (256)
        // px-1 (OWN_PX=1, opt-in; /home/steve/dsv41-work/pb256/README-overlap.txt): prompt blocks of 2 x OWN_PX_MIN tokens
        // or more (even counts; not checks) run as two halves layer by layer (backend_sycl_v41_mt.inc px_layers), every
        // exchange of their layer loop on a second in-order queue per card (xqs, same context), in the same order with
        // the same numbers, each queued where it runs beside the other half's work in its own register mode. Each half
        // is a block of half the tokens at its positions (the same kernels and sums). 0 (default): off, every launch as
        // without it (xqs not even created).
        unsigned px = 0;
        unsigned px_min = 128; // OWN_PX_MIN: halves of at least this many tokens
        unsigned px_wg = 16;   // OWN_PX_WG: work-groups of the four per-layer pulls on xqs (the copy does not depend on it)
        // OWN_PX_GRF="a,b,..": the register mode of X1(A) X1(B) X2(A) X2(B) X3(A) X3(B) X4(A) X4(B) (128 / 256; 0: the
        // layer's routed-down mode, px_down_grf)
        unsigned px_grf[8] = {256, 256, 256, 128, 128, 0, 0, 128};
        // px-move (OWN_PX_MOVE, opt-in; pb256/pxmove): a pull runs beside only the ONE qs launch queued right after it
        // (the next qs launch starts after the pull's end: tg103 prompt timelines, 0 exceptions in 1,438 pulls), so
        // queue three of them right before a long launch: bit 1 X2(B) and X3(A) right before the routed gate / up
        // (after the expert groups) instead of before the groups; bit 2 X4(B) before half A's q_a rows (between phases
        // 0a and 0b) instead of before A's attention (its register mode then defaults to 256, the rows' mode, as X1(A)
        // in the same place of half B). Only the moment a pull is queued moves: the same launches, sums and exchange
        // order. 0 (default): as without it.
        unsigned px_move = 0;
        // OWN_PX_WGS="a,b,..": work-groups of X1(A) X1(B) .. X4(B) (0: OWN_PX_WG; the copy does not depend on it)
        unsigned px_wgs[8] = {};
        // OWN_PX_SERIAL: qs waits for each pull right after queueing it (no overlap; the same queues, order and bits).
        // Default 1 since tp115: the host-stability workaround (2026-11-14 / 15: 54 fresh six-card starts, no reset, with
        // the six CPU root links at Gen4; /home/steve/diagnostics/serial-exchange-20261114T2248). 0 = tp114's overlap.
        bool px_serial = true;
        bool px_check = false;  // OWN_PX_CHECK=1 (diagnostic): after each block as halves, the numbers' order on every
                                // exchange queue, the same pulls on every card, every flag word = its card's last number
        // px-512 (OWN_PX_BIG=1, opt-in; needs OWN_PX=1): prompt blocks of up to 2 x MTX tokens, each run as two halves
        // of at most MTX (every kernel launch still sees at most MTX tokens: the halves' layers, and the whole block's
        // engram rows and draft injection in pieces of at most MTX); the block buffers and exchange regions hold
        // 2 x MTX tokens (+ ~0.25 GiB per card at a 4K context). 0 (default): blocks of at most MTX, buffers as before.
        bool px_big = false;
        // bcs-1 (OWN_PX_BCS, default 1 since tp108 (tg107: traces identical, 3K read -8 %, 10K -7.5 %); acts only with
        // OWN_PX=1; /home/steve/dsv41-work/bcs/README.md): in a block run as halves
        // the four per-layer exchanges (X1 output-a + the attention partials, X2 output-b, X3 expert act + the FFN
        // partials, X4 FFN rows) and the engram rows travel as PUSHES on each card's copy engine (Level Zero copy-only
        // queue group, an in-order immediate list): after the rows' producer (an own event signalled on qs[c]'s native
        // list), the card's rows go into every peer's arena at the same offsets (2D region copies), then the exchange
        // number into each peer's copy flag word (arena word xbf + 16 c, its own 64-byte line). The reader waits for
        // its LOCAL copy flags in a one-work-group launch on qs right before the first launch that reads the rows
        // (XchgWaitB). The engram rows are pushed once per block (no second copy at layer 14). The pair swaps stay
        // XchgPair pulls on xqs. No sum changes (copies only). 1: each push queued right after its producer (xsite);
        // 2 (diagnostic): at the place px_layers queues the pull. 0: off, nothing created (the pulls as in tp106).
        unsigned px_bcs = 1;
        unsigned xll = 0; // OWN_XLL (xll-1, /home/steve/dsv41-work/xll): the pull exchanges in one PCIe round trip
                          // (ops41sycl::XchgPullL: the rows travel in units of 16 / 64 bytes that carry the exchange
                          // number, read as soon as they are there); 16 or 64 (unit bytes; OWN_XLL=1: XLL_DEFAULT_U), 0: off
        static constexpr unsigned XLL_DEFAULT_U = 64; // OWN_XLL=1: 64-byte units (15 row words + the number)
        unsigned xll_quick = 0; // OWN_XLL_QUICK: re-reads at once of a late peer's units before its flag is waited for
                                // (each one PCIe read round trip of the pending units; 0: the flag after the first read)
        bool dspark = false; // the DSpark draft's weights ("dsp." names) are loaded: draft buffers, feature capture
        // drlast-1 (OWN_DR_LAST=1, opt-in): a prompt block that ends before the prompt's last 128 positions skips the
        // draft's feature capture and injection (dr_keep_from): each window-ring row p % 128 is rewritten by every
        // later position and depends only on its own position's features, so after the prompt the rings hold the
        // same rows (the last 128 positions all run) and the draft guesses the same
        bool dr_last = false;
        bool norm_dots = true;  // tp: stream-mix dot rows ride in the pre-norm's launch (OWN_NORM_DOTS=0: in q_a / router)
        bool smallk = true;     // (default since tg89: traces identical, plain 96.4 -> 99.6 tok/s; OWN_SMALLK=0: off)
                                // one-work-group forms of the 5,120 norm, the q_a + kv norms, the
                                // compressor pool and the engram gate (sycl_v41.hpp "smallk"; the same bits)
        int smallk_dots = 8;    // OWN_SMALLK_DOTS=8 (default since tg89; 4: the block size K; 0: off): the pre-norm + the stream mix's dot
                                // rows as SkNormDotsW<K> (the finish's outputs the same bits; the partials differ)
        unsigned fl = 3;        // fl-1 (OWN_FL=bits, 3 by default since tp106 (tg105: +2 % plain); the same bits; sycl_v41_fl.hpp, bench
                                // /home/steve/dsv41-work/fl): one-token tp steps fold a launch into the next one.
                                // 1: the FFN pre-norm + the mix's dot rows (SkNormDotsW<8>) into the router launch
                                // (every router work-group forms the norm itself); 2: MoeCombineA into the shared
                                // expert's down rows. Each falls back to today's launches outside its shapes (fl_*)
        unsigned k7 = 0;        // OWN_K7 (off by default; the finish's outputs the same bits; sycl_v41_k7.hpp): one-token tp
                                // steps compute the stream mix's 25 dot partials over each card's own model rows before
                                // the h exchange (XchgPK7), the norm then runs alone (SkNormK7). Bits: 1 the FFN mix
                                // (output-b exchange), 2 the next attention mix (ffn-rows exchange); 3 both. Needs the
                                // push h exchange, OWN_SMALLK_DOTS=8, OWN_NORM_DOTS, no OWN_XTAIL / OWN_XWAIT
        bool mt_dsplit = true;  // OWN_MT_DSPLIT (default on since tg91; =0: off; prefill plan item C): in prompt blocks the stream mixes' dot rows
                                // are split across the cards by tokens and gathered with the output-a and expert-act
                                // pulls (backend_sycl_v41_mt.inc "OWN_MT_DSPLIT"); an option here because the arena
                                // grows by the two partial regions (mt_arena_floats, before the tp setup)
        int dsplit_wa[6] = {}, dsplit_wf[6] = {}; // OWN_MT_DSPLIT_WA / OWN_MT_DSPLIT_WF="w0,...,w5": the cards' token
                                // weights for the attention / FFN mix (all 0: the defaults, ds_split)
        unsigned xl2 = 0;       // tp one-token steps: while a card waits in an exchange, a separate prefetch launch on its
                                // second queue (cqs, released by the producer's event: both queued together, so they run
                                // side by side, xov 2026-11-11) pulls the next matrix's rows into the card's cache. Bits
                                // (OWN_XL2): 1 output-b rows at the output-a exchange, 2 router + shared gate / up at the
                                // output-b exchange, 4 shared down at the expert act exchange, 8 the next layer's q_a + kv
                                // at the ffn rows exchange. Reads weights only: values cannot change.
        size_t xl2_bytes = (size_t)8 << 20; // ... at most this many bytes per exchange (OWN_XL2_MB)
        unsigned xl2_wg = 32;   // ... work-groups of 256 items of the prefetch launch (OWN_XL2_WG)
        bool pf = false;        // tp: attention launches prefetch output-a/b rows into the cache (OWN_PF=1; slower: the
                                // launch ends only when its prefetch work-groups do)
        bool fin_move = false;  // tp: stream mix finishes ride in output-b / expert gate+up launches (OWN_FIN_MOVE=1; slower)
        bool exp_pair = true;   // tp: expert gate + up rows in one launch (OWN_EXP_PAIR=0: two launches)
        bool eng_split = true;  // tp: engram_kv rows split across the cards, pushed at step start (OWN_ENG_SPLIT=0: every card all rows)
        bool eng_dev = true;    // tp: the 24 hashed engram rows go to each card as raw Q5_K bytes (copied from ordinary
                                // host memory) and the card decodes them (EngRowsA: EmbedRowA's decode), not six host
                                // decodes (OWN_ENG_DEV=0: host decode)
        bool eng_cq = true;     // tp (default since tg88; OWN_ENG_CQ=0: off): the engram rows' host-to-card copies on a second in-order queue per card, the
                                // decode launch waiting for them by event (OWN_ENG_CQ=1, 2026-11-11): a small copy
                                // from host memory runs on the host only after the card's queue drains (the
                                // host thread waited for layer 0, then the card for the copy: tg87 timeline)
        bool head_cq = false;   // tp: a checked block's argmax readback on the copy queue after the draft's
                                // injection is queued (OWN_HEAD_CQ=1; needs the draft)
        bool pre_k = true;      // tp: the first pre-mix weights written by the broadcast launch (Broadcast4PA)
                                // instead of a 16-byte host copy (default since tg88; OWN_PRE_K=0: the copy)
        bool eng_early = true;  // tp: the engram rows' disk reads start sooner: the anchor's rows while the draft runs,
                                // a block's other rows split over the card threads (each its share, then reads),
                                // not 240 serial requests on the main thread; no read-around on the table (OWN_ENG_EARLY=0: off)
        long tp_spin_us = 0;    // tp: the main thread and the card threads poll for each other's hand-off for up to this
                                // many us before sleeping on the condition variable (OWN_TP_SPIN_US; 0 = sleep at once)
        // eng-gate-1 (OWN_ENG_GATE, 2026-11-16): after its engram row read each card thread waits on the host until every
        // card thread has read its rows, then launches past layer 0 (bit 1: blocks - prompt blocks / halves, checks; bit
        // 2: one-token steps). A card thread held up on the host (c118 x200k: 1.56 s, c118p x700k_off: 1.66 s with 0.001 s
        // in the copy calls; the other cards ~0.03 s) then holds every card's launches back instead of leaving its peers'
        // exchange spins (OWN41 XSPIN, ~0.9 s) to time out. Same launches in the same order, same values. 0: off
        unsigned eng_gate = 1;
        // eng-spread-1 (OWN_ENG_SPREAD, default 1 since ew1, 2026-11-16): one-token steps: each card thread asks the page cache
        // for its share of the step's 48 engram rows (row r of the 48 when r % tp == card) as its first act, instead of
        // the main thread asking for all 48 before it wakes the card threads (~2 us per cold row: ~90 us before any card
        // starts). Page-cache hints only: the values cannot change
        bool eng_spread = true; // default on since ew1 (with eng-warm-1: 94.15 -> 94.61 tok/s at 95K; alone no change)
        bool eng_late = true;   // tp: the engram rows are fetched and pushed after layer 0's launches (the card runs the
                                // embed and layer 0 meanwhile; layers 1 and 14 need them), not before the embed (OWN_ENG_LATE=0: before)
        bool dev_index = true;  // tp: past 512 rows every card picks its own top-512 on the card (TopKSelP), no host
                                // round trip (OWN_DEV_INDEX=0: the lead's host top-k, the others wait)
        bool dev_index_check = false; // dev_index lists checked against the host selection (OWN_DEV_INDEX_CHECK=1)
        bool score_b = true;    // dev_index: IndexerScoreB, keys read once, same sums (OWN_SCORE_B=0: IndexerScoreA)
        unsigned idx_r = 0;     // dev_index / tpm_index: IndexerScoreBMR with 2 or 4 rows per item, same sums (OWN_IDX_R)
        // idxrp-1 (2026-11-16): the prompt halves' (split) index scores only: IndexerScoreBMR with 2 or 4 rows per
        // item (OWN_IDX_RP; 0 = IndexerScoreBM), and the groups numbered row group first (OWN_IDX_RMAJ=1: the
        // tokens of a row group run together and share the key rows in the caches); the same sums either way
        unsigned idx_rp = 2; // default since tp124 (c123: identical, 705K read 571.6 -> 591.1 tok/s)
        // idxbc-1 (2026-11-17, OWN_IDX_BC; default on since tp127, =0: IndexerScoreBMR): idx_score_r's launches
        // (OWN_IDX_R / OWN_IDX_RP) on IndexerScoreBMS (the query values by sub-group broadcast instead of a shared-memory
        // read per product; the same products and sums in the same order). Bench test_index_score_px (c126 tsx3, card
        // 1, 43 tokens): PASS bit for bit in all 10 cases; at 993K rows 55.11 -> 43.46 ms (ratio 1), 27.37 -> 22.33
        // (ratio 2), -18..-21 % at 95K-993K
        bool idx_bc = true;
        bool idx_rmaj = true;
        bool att_trim = false;  // tp attention below 512 compressed rows: the window + the first rows rounded up to
                                // 32 instead of all 640 slots (the others are skipped ones), the same sums (on in own_run_v41; OWN_ATT_TRIM=0 off)
        bool topk_r = false;    // dev_index / tpm_index: the top-k selects' final walk by ranges (TopKSelR), the same
                                // lists (on in own_run_v41; OWN_TOPK_R=0 off)
        bool topk_m = false;    // topk-m (OWN_TOPK_M): dev_index's selects past the register forms' reach (rows > 98,304,
                                // blocks > 32,768: long contexts) in two launches, many work-groups then one (TopKSelM1 +
                                // TopKSelQ2, TopKSelMB1 + TopKSelQB2), the same lists, flags and block list (needs OWN_TOPK_Q)
        bool topk_q = false;    // dev_index / tpm_index: the selects with every key loaded once into registers
                                // (TopKSelQ / TopKSelBQ / TopKSelCQ; rows >= 4,096, blocks > 2,048), the same lists (OWN_TOPK_Q)
        int idx_cand = 0;       // dev_index, layers past 20 beyond 16,384 rows: score and select the layer-20 candidate
                                // rows only (IndexerScoreBC + TopKSelC), the same lists (OWN_IDX_CAND=1; 2 also runs the
                                // full score + select and compares scores and lists bitwise)
        unsigned idx_split = 1; // idxsplit-1 (OWN_IDX_SPLIT, default 1 since tp111: x95k read -15 %; backend_sycl_v41_mt.inc "idxsplit-1"): prompt blocks'
                                // index lists split across the cards by tokens and gathered (1: the indexer's q_b rows,
                                // rope, proj rows, scores and selects of the card's tokens only; 2: scores and selects
                                // only, the q_b / rope / proj rows of every token as before; 0: off, nothing changes)
        unsigned idx_split_min = 32; // ... for blocks (OWN_PX: halves) of at least this many tokens (OWN_IDX_SPLIT_MIN)
        int idx_split_w[6] = {};     // ... the cards' token weights (OWN_IDX_SPLIT_W="w0,...,w5"; all 0: equal shares)
        bool idx_split_check = false; // ... diagnostic (OWN_IDX_SPLIT_CHECK=1): also the full index of every token into
                                // separate lists, compared bitwise with the gathered ones (and the card's q / proj rows)
        unsigned rope_win = 1;  // ropewin-1 (OWN_ROPE_WIN, default 1; 0 = off): past 32,768 positions the cards keep a
                                // 16,384-position window of the rope tables (cos / sin, yarn / base), refilled from
                                // the host (the same float values) when a position nears its edge, not max_seq rows:
                                // 512 B less card memory per context position. Layout only; the same arithmetic.
        unsigned rope_dev = 1;  // default since tp126 (c125: 95K / 200K / 700K / 1M identical; =0: host copies). ropedev-1 (OWN_ROPE_DEV=1): the window refills computed on the card (RopeFillD, the
                                // host's double expression) instead of an 8 MiB copy from ordinary host memory (the
                                // runtime shares such a copy's temporary host allocation with the five other cards:
                                // dma-buf attaches and PCI config reads in the middle of a run)
        unsigned idx_rows = 2;  // idxrows-2 since tp126 (=2: also the two halves share one region of score rows, ~172 MB
                                // less per card at 1M; =1: idxrows-1 alone). idxrows-1 (OWN_IDX_ROWS, 0 = off): with idxsplit-1 the block index scores and
                                // candidate marks (max_seq + 64 per token row) hold only the rows a card can score - its
                                // token share of a half, or a whole small block / check - per half, not MTB rows: ~2.1 KB
                                // less card memory per context token (longer contexts). Layout only; the same arithmetic.
        // prt-1 (OWN_PRT=bits, opt-in; /home/steve/dsv41-work/prt/README.md; backend_sycl_v41_mt.inc "prt-1"): prompt
        // blocks' (OWN_PX: halves') work that every card repeated, split across the cards by tokens and gathered (bits
        // copied): 1 the router (logits + top-k; ids and weights move into the arena), 2 the q_a + kv rows of OWN_PX
        // halves (plain blocks: qkv-1's row split); diagnostic 4 / 8: bit 2's / bit 1's gather waited for right after
        // its push (px_layers' old phase order). 0: off, nothing changes (not even the arena). Default 3 since tp113
        // (prt ab1 / ab3 under the 200 W cap: 3K 5.24-5.31 -> 4.90-4.94 s, 10K 17.24 -> 15.81, x34k 56.06 -> 52.41, exact)
        unsigned prt = 3;
        unsigned prt_min = 64;               // ... blocks / halves of at least this many tokens (OWN_PRT_MIN, >= 8)
        int prt_w[6] = {3, 2, 2, 3, 3, 3};   // ... the cards' token weights over 16-token units (OWN_PRT_W)
        unsigned idx_dsplit = 3; // idxsplit-2 (OWN_IDX_DSPLIT, default 3 since tp115; 0 = off): one-token steps (dev_index), layers 2, 8, 14, 20 from
                                // idx_dsplit_min rows: each card scores rows [r0, r1) of the token (ixd_bounds), an XchgPull
                                // gathers them (arena offset xscD), the unchanged selects read every row there
        long idx_dsplit_min = 8192; // ... from this many rows (OWN_IDX_DSPLIT_MIN, at least 513)
        bool idx_dsplit_check = false; // ... diagnostic (OWN_IDX_DSPLIT_CHECK=1): also the full score, compared bitwise
        // dtopk-1 (OWN_IDX_DTOPK, opt-in, default 0 = off; /home/steve/dsv41-work/dtopk/README.md; "dtopk-1" below): the
        // one-token layers idxsplit-2 splits select by candidates instead of gathering every card's scores: each card
        // keeps the top 512 of its own rows (layer 20 also the top 2,048 blocks of 8 rows), the (value, row) pairs travel
        // through the arena (one XchgPull, xscK), every card merges them into the same list (block list, marks): the
        // same bits. 1 = on; 2 = on + check (idxsplit-2's gather and the unchanged selects as well, into shadow lists,
        // compared bitwise on the card; one line at exit). Needs OWN_IDX_DSPLIT bit 1 (off quietly without it).
        unsigned idx_dtopk = 1; // default on since c122 (exact: 49,050 lists 0 differ; 705K writing 64.4 -> 89.7 tok/s)
        long idx_dtopk_min = 32768; // ... from this many rows (OWN_IDX_DTOPK_MIN; below it idxsplit-2's gather + full selects,
                                    // which cost less there: an estimate, dtopk README; the check at 3K needs it at 513)
        // dtopk-2 (OWN_IDX_DTOPK_M, opt-in; backend_sycl_v41_mt.inc "dtopk-2"): the checks' index layers that idxsplit-2
        // splits (blocks of 1-6 tokens, layers 2 / 8 / 14 / 20) select by candidates as dtopk-1 does for one token, per
        // token with dtopk-1's kernels, instead of gathering every card's score rows of every token and selecting each
        // token's list in one work-group (at 993K: a 2-token check 23.4 ms against 13.4 at 3K; ck1m3 s1m spec log).
        // 1 = on; 2 = on + check (the gather and the unchanged selects as well, the candidates' results into shadows,
        // compared bitwise on the card; one line at exit). Needs dtopk-1 and OWN_IDX_DSPLIT bit 2 (off quietly without).
        unsigned idx_dtopk_m = 1; // default on since c127 (194K check mode: 32,610 lists, 0 differ; =0: off)
        bool idx_dtopk_mb = true; // ... with every token in one launch per kernel (OWN_IDX_DTOPK_MB; the same work per group; default since tp129: c128 check mode 95K / 194K 7,170 + 32,610 lists ALL SAME, 194K guessing 127.2 -> 130.0 tok/s; =0 off)
        // idxbc-2 (OWN_IDX_CK_R=2 / 4, opt-in; OWN_IDX_CK_RMAJ=1: row groups first): the checks' split index scores
        // (ixm_score: the card's share of every token's rows) in idx_score_r's R-row form (with idx_bc: idxbc-1's
        // sub-group broadcast) instead of IndexerScoreBM: the same sums, bit for bit (test_index_score_px)
        unsigned idx_ck_r = 0;
        bool idx_ck_rmaj = false;
        // kvdedup-2 (OWN_KV_DEDUP_CK=1, opt-in): kvshard's pulled blocks (checks, KvGather with 2-6 tokens) stage a row
        // that several tokens list once (the later entries' slots name the first one's staging row): fewer peer reads
        bool kv_dedup_ck = false;
        // idxfilt-0 (OWN_IDX_DUMP=prefix, diagnostic): card 0's index inputs of the first one-token step with at least
        // OWN_IDX_DUMP_MIN rows, per index layer (dev_index's idx_dump_layer); the run is otherwise unchanged
        const char *idx_dump = nullptr;
        long idx_dump_min = 0;
        // idxfilt-1 (OWN_IDX_FILT=1, opt-in; 2 = check): prompt halves' split index layers (2, 8, 14, 20) from
        // idx_filt_min rows: the matrix-engine pre-filter's lower bounds (sycl_v41_idxfilt.hpp, a proven bound), the
        // selects on them, exact scores for every row that can still be kept, the selects again: the same lists,
        // block lists and marks (2: also every row exact and the unchanged selects into shadows, compared)
        unsigned idx_filt = 0;
        long idx_filt_min = 32768;
        // idxfilt-3 (OWN_IDX_FILT_SEL=1, opt-in): after idxfilt-2's exact scores, the selects over only the rows (layer
        // 20: block keys) at or above the filter's thresholds (TopKSelF, sycl_v41_idxfilt.hpp): the same lists, block
        // lists and marks; one read of the scores in place of five. OWN_IDX_FILT=2 checks it
        bool idx_filt_sel = false;
        // idxfilt-4 (OWN_IDX_FILT_BC=1, opt-in): the index layers past 20 (24 / 28 / 32 / 36: each token's layer-20
        // candidate rows, OWN_IDX_CAND) by the same pre-filter (IdxFiltSC / IdxFiltTC / IdxFiltXC) from idx_filt_min
        // rows: the same lists; OWN_IDX_FILT=2 checks it (its own counts)
        bool idx_filt_bc = false;
        // ifldiag-1 (OWN_IFL_DIAG=1, diagnostic): with OWN_IDX_FILT=2, every layer-20 filter compare (the prompt's, and
        // with OWN_IDX_FILT_CK the checks') keeps the filtered pass's stored values on the host, and a new block-list /
        // marks difference prints the token, the thresholds, the stored-vs-exact rows by kind and the differing blocks
        // (slow: host copies of every token's rows per layer-20 call; host memory: tokens x rows x 4 bytes)
        bool ifl_diag = false;
        // obpad-1 (OWN_OB_PAD=floats, opt-in, default 0): the multi-token steps' query / attention-output / head-output
        // rows (q, of, obuf, the arena's head outputs) qh * hd + pad floats apart per token instead of qh * hd (= 32,768:
        // 128 KiB, every token's row on the same cache sets). Output-a reads 16 tokens' rows per weight decode: bench
        // (densews, c131) T16 R2 Q8 1,024 rows at 256 tokens 393.6 us at the 128 KiB stride vs 296.6 packed. Layout only:
        // every value and sum is the same
        unsigned ob_pad = 0;
        // klazy-1 (OWN_PREBUILD=0, opt-in): skip building every kernel image for every card before the first step; each
        // kernel's image loads at its first launch. With a build split per kernel (-fsycl-device-code-split=per_kernel)
        // only the launched kernels' code is loaded: the runtime keeps ~3 host copies of every loaded image per card
        // (hostmem/FINDINGS.md: ~18 MiB of host RAM per MiB of image) plus one on the card. A load takes ~1 ms per
        // kernel at its first launch, well inside the exchanges' ~0.9 s spin. Same code, same launches, same values
        bool prebuild = true;
        // idxfilt-2c (OWN_IDX_FILT_CK=1, opt-in): the same pre-filter in the checks' split index layers (dtopk-2), each
        // card over its own share of the rows (its thresholds from its share: a card's 512th largest is never above the
        // overall 512th), from idx_filt_ck_min rows per card (the longest row count / the cards); with OWN_IDX_FILT=2
        // also every share exact, dtopk-2 into shadows, compared
        unsigned idx_filt_ck = 0;
        long idx_filt_ck_min = 16384;
        // skip39-1 (OWN_SKIP39=1, opt-in; /home/steve/dsv41-work/skip39/README.md; backend_sycl_v41_mt.inc "skip39-1"):
        // a prompt block that does not hold the prompt's last token runs the model's last layer for the rows that
        // outlive the block only (the draft's capture, and the window ring's last 128 key rows), none of its other
        // work and none of its exchanges. OWN_SKIP39_CHECK=1 (diagnostic): the full layer runs as without the skip and
        // the skip's kept rows are computed again into shadow buffers and compared bitwise on the card (one count read
        // after the prompt)
        bool skip39 = true, skip39_check = false; // (default on since tp115; OWN_SKIP39=0 = off)
        // kvshard-1 (OWN_KV_SHARD, opt-in, default 0 = off; /home/steve/dsv41-work/kvshard/README.md; "kvshard-1" below):
        // the compressed KV rows stored by owner (rows of kv_shard_r per chunk, round robin over the six cards) plus the
        // newest kv_tail rows of each source on every card, instead of every row on every card; before the attention
        // the listed rows are copied into staging rows in list order (ops41sycl::KvGather; peers' rows pulled), the same
        // bits. 1 = on; 2 = on + check (the full mirrors kept as well, every staged row compared with its mirror row on
        // the card, counts printed at exit). Six cards, the whole model, the lists made on the cards; not with OWN_XLL
        // or a loaded state.
        unsigned kv_shard = 0;
        unsigned kv_shard_r = 2048; // OWN_KV_SHARD_R: rows per ownership chunk (a multiple of 8)
        unsigned kv_tail = 4096;    // OWN_KV_TAIL: newest rows of each source on every card (at least 2 x 512)
        // kvshard push (OWN_KV_PUSH, default 1 with OWN_KV_SHARD; /home/steve/dsv41-work/kvshard/README-push.md; "kvshard
        // push" below): in OWN_PX prompt halves the rows a card does not hold come as copy-engine PUSHES from their
        // owners (each owner's listed rows one run of the staging rows, pushed into every peer's staging rows on the
        // OWN_PX_BCS copy lists, the push number into the peers' copy flags after the rows) instead of KvGather's pulls;
        // one-token steps and blocks outside the halves (checks, a prompt's short last block) still pull. Needs OWN_PX=1
        // with OWN_PX_BCS=1 or 2 (refused otherwise). 0 = kvshard-1's pulls everywhere.
        unsigned kv_push = 1;
        // kvdedup-1 (OWN_KV_DEDUP=1, with the push form): a half's staging rows hold every distinct listed row once (the
        // tokens of a half list mostly the same rows: one staged + pushed copy instead of one per list entry); the slot
        // lists name that copy, so the attention reads the same bytes (kernels KvDd*). Needs OWN_KV_SHARD_R % 32 == 0
        unsigned kv_dedup = 1; // default since tp126 with the push form (c125: check mode 3K / 95K ALL SAME, 194K 563.3 -> 635.8
                               // tok/s, 10.1 x fewer rows, card 0 736 -> 61 GiB out); off by itself without the push form or
                               // with OWN_KV_SHARD_R % 32 != 0 (=0: one staging row per list entry)
    };
    struct DevPtr {
        void *p = nullptr;
        size_t bytes = 0;
        int tile = -1;
        bool packed = false; // rows are in the pack_v41.hpp layout
        unsigned r0 = 0, nrows = 0; // rows [r0, r0 + nrows) of each expert / of the matrix are on this card
    };

    Backend41(const flash41::Plan41 &plan, int max_seq, Options opt)
        : g(plan.g), max_seq(max_seq), o(std::move(opt)) {
        if (!o.px || o.tp < 2) o.px_bcs = 0; // OWN_PX_BCS (default 1) acts only with OWN_PX: without it nothing is created
        if (o.idx_split) { // idxsplit-1 (OWN_IDX_SPLIT): the lists travel through the arena (f32 build, several cards)
            if (o.idx_split > 2) throw std::invalid_argument("OWN_IDX_SPLIT: 0, 1 or 2");
            if (o.tp < 2) o.idx_split = 0;
            else if (o.xll || o.idx_cand == 2 || o.dev_index_check)
                throw std::invalid_argument("OWN_IDX_SPLIT: not with OWN_XLL, OWN_IDX_CAND=2 or OWN_DEV_INDEX_CHECK=1");
            if (o.idx_split_min < 2) o.idx_split_min = 2;
        }
        if (!o.idx_split) o.idx_split_check = false;
        if (o.prt) { // prt-1 (OWN_PRT): the router rows travel through the arena (f32 build, several cards)
            if (o.prt > 15) throw std::invalid_argument("OWN_PRT: bits 1 (router), 2 (q_a + kv of OWN_PX halves), 4 / 8");
#ifdef OWN41_ACT_BF16
            throw std::invalid_argument("OWN_PRT: F32 activations only");
#endif
            if (o.tp < 2 || !(o.prt & 3u)) o.prt = 0;
            else if (o.xll) throw std::invalid_argument("OWN_PRT: not with OWN_XLL");
            if (o.prt_min < 8) o.prt_min = 8; // (blocks of 2 tokens: OWN_CK2's router rows)
            int ws = 0;
            for (int d = 0; d < 6; ++d) {
                if (o.prt_w[d] < 0) throw std::invalid_argument("OWN_PRT_W: weights >= 0");
                ws += o.prt_w[d];
            }
            if (ws <= 0) throw std::invalid_argument("OWN_PRT_W: a positive weight");
        }
        if (o.idx_dsplit) { // idxsplit-2 (OWN_IDX_DSPLIT): the scores travel through the arena (f32 build, several cards)
            if (o.idx_dsplit > 3) throw std::invalid_argument("OWN_IDX_DSPLIT: 0..3 (bits 1 one-token steps, 2 blocks of <= 6)");
            if (o.tp < 2) o.idx_dsplit = 0;
            else if (o.xll || o.dev_index_check) { // (default on since tp115: off quietly in these diagnostic modes)
                std::fprintf(stderr, "OWN_IDX_DSPLIT: off (not with OWN_XLL or OWN_DEV_INDEX_CHECK=1)\n");
                o.idx_dsplit = 0;
            }
#ifdef OWN41_ACT_BF16
            o.idx_dsplit = 0;
#endif
        }
        if (!o.idx_dsplit) o.idx_dsplit_check = false;
        if (o.idx_dtopk) { // dtopk-1 (OWN_IDX_DTOPK): the selects of idxsplit-2's one-token layers by candidates
            if (o.idx_dtopk > 2) throw std::invalid_argument("OWN_IDX_DTOPK: 0 (off), 1 (on) or 2 (on + check)");
            if (!(o.idx_dsplit & 1u)) {
                std::fprintf(stderr, "OWN_IDX_DTOPK: off (needs OWN_IDX_DSPLIT bit 1: the one-token score split)\n");
                o.idx_dtopk = 0;
            }
        }
        if (o.idx_dtopk_m) { // dtopk-2 (OWN_IDX_DTOPK_M): the checks' split index layers by candidates
            if (o.idx_dtopk_m > 2) throw std::invalid_argument("OWN_IDX_DTOPK_M: 0 (off), 1 (on) or 2 (on + check)");
            if (!o.idx_dtopk || !(o.idx_dsplit & 2u)) {
                std::fprintf(stderr, "OWN_IDX_DTOPK_M: off (needs OWN_IDX_DTOPK and OWN_IDX_DSPLIT bit 2: the checks' score split)\n");
                o.idx_dtopk_m = 0;
            }
        }
        if (!o.kv_shard) o.kv_push = 0; // (kvshard push: nothing to push without the shard)
        if (o.kv_shard) { // kvshard-1 (OWN_KV_SHARD): the configurations the shard does not handle are refused
            if (o.kv_shard > 2) throw std::invalid_argument("OWN_KV_SHARD: 0 (off), 1 (on) or 2 (on + check)");
#ifdef OWN41_ACT_BF16
            throw std::invalid_argument("OWN_KV_SHARD: F32 activations only (tensor parallel)");
#endif
            if (o.tp != 6) throw std::invalid_argument("OWN_KV_SHARD: needs OWN_TP=6 (six owners)");
            if (o.xll) throw std::invalid_argument("OWN_KV_SHARD: not with OWN_XLL");
            if (!o.dev_index)
                throw std::invalid_argument("OWN_KV_SHARD: needs OWN_DEV_INDEX=1 (the lists made on every card)");
            if (o.layer_begin != 0 || o.layer_end != g.layers)
                throw std::invalid_argument("OWN_KV_SHARD: the whole model only (no OWN_LAYERS)");
            if (g.hd != 512) throw std::invalid_argument("OWN_KV_SHARD: compressed rows of 512 expected");
            if (o.kv_shard_r < 8 || o.kv_shard_r % 8)
                throw std::invalid_argument("OWN_KV_SHARD_R: rows per chunk, a multiple of 8 (a layer-20 block never spans two)");
            if (o.kv_tail < 2 * (unsigned)MTB)
                throw std::invalid_argument("OWN_KV_TAIL: at least " + std::to_string(2 * MTB) + " rows");
            // kvshard push (OWN_KV_PUSH): the halves' pushes ride the OWN_PX_BCS copy lists and copy flags (px_bcs is 0
            // here without OWN_PX or with one card: the first line above)
            if (o.kv_push > 1) throw std::invalid_argument("OWN_KV_PUSH: 0 (pulls everywhere) or 1 (prompt halves push)");
            if (o.kv_push && !o.px_bcs)
                throw std::invalid_argument("OWN_KV_PUSH=1 (the default with OWN_KV_SHARD): the prompt halves' rows go as "
                                            "copy-engine pushes, so it needs OWN_PX=1 with OWN_PX_BCS=1 or 2 (OWN_KV_PUSH=0: "
                                            "kvshard-1's pulls everywhere)");
            if (o.kv_push && (unsigned)o.tp + 1 > ops41sycl::KVP_K)
                throw std::invalid_argument("OWN_KV_PUSH: at most " + std::to_string(ops41sycl::KVP_K - 1) + " owners");
        }
        if (o.kv_dedup > 1) throw std::invalid_argument("OWN_KV_DEDUP: 0 (off) or 1 (on)");
        if (!o.kv_push || o.kv_shard_r % 32) o.kv_dedup = 0; // (tp126: the default needs the push form and whole bitmap words)
        if (o.layer_begin < 0 || o.layer_end > g.layers || o.layer_begin > o.layer_end)
            throw std::invalid_argument("layer range");
        if (o.tp > 1) { // the first tp cards hold every layer of the range (and the head)
#ifdef OWN41_ACT_BF16
            throw std::invalid_argument("tensor parallel (OWN_TP) needs the f32-activation build");
#endif
            if (o.tp > TILES) throw std::invalid_argument("tp > 6");
            for (int t = 0; t < o.tp; ++t) active[t] = true;
        } else {
            for (int L = o.layer_begin; L < o.layer_end; ++L) active[tile_of_layer(L)] = true;
            if (o.head) active[HEAD_TILE] = true;
        }
        int n_active = 0;
        for (bool a : active) n_active += a;
        if (!n_active) throw std::invalid_argument("nothing to run");

        auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (o.devices.empty())
            for (int i = 0; i < n_active; ++i) o.devices.push_back(i);
        if ((int)o.devices.size() != n_active)
            throw std::runtime_error("need " + std::to_string(n_active) + " cards for this layer range, got " +
                                     std::to_string(o.devices.size()));
        // Inactive tiles alias the first active card's context/queue objects so
        // no context is ever created on a card this run does not use.
        int k = 0, first = -1;
        std::vector<int> di_of(TILES, -1);
        for (int t = 0; t < TILES; ++t) {
            if (!active[t]) continue;
            int di = o.devices[k++];
            if (di < 0 || di >= (int)all.size())
                throw std::runtime_error("card index " + std::to_string(di) + " not present (" +
                                         std::to_string(all.size()) + " cards visible)");
            di_of[t] = di;
            if (first < 0) first = t;
        }
        for (int t = 0; t < TILES; ++t) devs.push_back(all[di_of[active[t] ? t : first]]);
        std::map<int, sycl::context> cm;
        for (int t = 0; t < TILES; ++t)
            if (active[t]) cm.emplace(t, sycl::context(devs[t])); // one context per card: see header
        for (int t = 0; t < TILES; ++t) {
            int a = active[t] ? t : first;
            ctxs.push_back(cm.at(a));
            if (opt.gprof || tl_path) // (OWN_TIMELINE: the launches' timestamps come from profiling events too)
                qs.emplace_back(cm.at(a), devs[a],
                                sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
            else
                qs.emplace_back(cm.at(a), devs[a], sycl::property::queue::in_order{});
            if (opt.eng_cq || opt.head_cq) cqs.emplace_back(cm.at(a), devs[a], sycl::property::queue::in_order{});
            if (opt.xl2) pfq.emplace_back(cm.at(a), devs[a], sycl::property::queue::in_order{});
            if (opt.px) { // OWN_PX: in order, profiled like qs (OWN_GPROF: the pulls' own times)
                if (opt.gprof || tl_path)
                    xqs.emplace_back(cm.at(a), devs[a],
                                     sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
                else
                    xqs.emplace_back(cm.at(a), devs[a], sycl::property::queue::in_order{});
            }
        }
        auto rss_mib = [] {
            long v = 0;
            if (FILE *f = std::fopen("/proc/self/status", "r")) {
                char ln[256];
                while (std::fgets(ln, sizeof ln, f))
                    if (std::sscanf(ln, "VmRSS: %ld", &v) == 1) break;
                std::fclose(f);
            }
            return v / 1024;
        };
        if (o.tp > 1 && !o.prebuild)
            std::printf("OWN_PREBUILD=0 (klazy-1): kernels load at their first launch; host RSS %ld MiB, MemAvailable %ld MiB\n",
                        rss_mib(), meminfo_kb("MemAvailable") / 1024);
        if (o.tp > 1 && o.prebuild) {
            // every kernel built for every card before the first step: a card still compiling a kernel at its
            // first launch while a peer already waits in an exchange times that exchange out (a new binary
            // with a cold compiler cache). One card at a time: the first fills the driver's cache.
            const double t0 = now_s();
            for (int t = 0; t < o.tp; ++t)
                (void)sycl::get_kernel_bundle<sycl::bundle_state::executable>(ctxs[t], {devs[t]});
            std::printf("kernels built for %d cards in %.1fs (host RSS %ld MiB, MemAvailable %ld MiB)\n", o.tp, now_s() - t0,
                        rss_mib(), meminfo_kb("MemAvailable") / 1024);
        }
        for (int t = 0; t < TILES; ++t) {
            if (!active[t]) continue;
            int di = di_of[t];
            pci[t] = devs[t].has(sycl::aspect::ext_intel_pci_address)
                         ? devs[t].get_info<sycl::ext::intel::info::device::pci_address>()
                         : std::string("card") + std::to_string(di);
            // early refusal: a card someone else filled would be evicted into host RAM
            size_t fr = free_bytes(t);
            if (fr != SIZE_MAX && fr < ((size_t)4 << 30))
                throw std::runtime_error("card " + pci[t] + " has only " + gib(fr) +
                                         " GiB free: another process is using it. Refusing to load "
                                         "(overcommitted card memory spills into host RAM).");
        }

        const size_t rows_c2 = (size_t)max_seq / 2 + 2, rows_c1 = (size_t)max_seq + 2;
        for (int t = 0; t < TILES; ++t) {
            if (!active[t]) continue;
            streams[t] = dalloc<act_t>(t, 4 * (size_t)g.h);
            for (int s = 0; s < 4; ++s) {
                size_t rows = s == 3 ? rows_c1 : rows_c2; // layer 20 publishes at ratio 1
                if (o.kv_shard != 1) ckv_mirror[t][s] = dalloc<uint16_t>(t, rows * g.hd); // (OWN_KV_SHARD=1: no full copy)
                ik_mirror[t][s] = dalloc<uint16_t>(t, rows * 128);
            }
            if (o.kv_shard) kvs_alloc(t); // kvshard-1: the card's chunks, tails, staging rows
            for (int s = 0; s < 8; ++s) {
                cidx_mirror[t][s] = dalloc<int32_t>(t, 512);
                std::vector<int32_t> neg(512, -1);
                qs[t].memcpy(cidx_mirror[t][s], neg.data(), 512 * 4).wait();
            }
            scratch_alloc(t);
        }
        for (int L = o.layer_begin; L < o.layer_end; ++L) {
            if (o.tp > 1)
                for (int t = 0; t < o.tp; ++t) // + a block area of MTX rows (multi-token steps; RingCommitM)
                    ring[t][L] = dalloc<uint16_t>(t, (size_t)(128 + MTX) * g.hd);
            else
                ring[tile_of_layer(L)][L] = dalloc<uint16_t>(tile_of_layer(L), (size_t)128 * g.hd);
        }
        if (o.head && o.tp <= 1) {
            logits_ = dalloc<float>(HEAD_TILE, g.vocab);
            tok_out_ = dalloc<int32_t>(HEAD_TILE, 1);
            am_v_ = dalloc<float>(HEAD_TILE, (size_t)g.vocab / AM_CH + 1);
            am_i_ = dalloc<int32_t>(HEAD_TILE, (size_t)g.vocab / AM_CH + 1);
        }
        h_streams.resize(4 * (size_t)g.h);
        for (int s = 0; s < 4; ++s) {
            size_t rows = s == 3 ? rows_c1 : rows_c2;
            if (!o.kv_shard) h_ckv[s].reserve(rows * g.hd); // (kvshard-1: no host rows: load_state / segments refused)
            h_ik[s].reserve(rows * 128);
        }
        for (auto &slot : h_cidx)
            for (auto &v : slot) v.assign(512, -1);
        for (auto &card : h_eng)
            for (auto &layer : card)
                for (auto &v : layer) v.resize((size_t)24 * g.engram_dim);
        build_rope_tables();
        for (int t = 0; t < TILES; ++t)
            if (active[t]) qs[t].wait();
        cur = o.layer_begin < g.layers ? tile_of_layer(o.layer_begin) : HEAD_TILE;
        if (o.tp > 1) {
            cur = 0;
            tp_setup();
        }
    }

    ~Backend41() {
        if (!tp_th.empty()) {
            {
                std::lock_guard<std::mutex> lk(tp_mu);
                tp_quit = true;
            }
            tp_cv.notify_all();
            // (a spinning worker sees tp_quit too)
            for (auto &x : tp_th) x.join();
        }
        for (int t = 0; t < TILES; ++t) {
            if (!active[t]) continue;
            try { qs[t].wait(); } catch (...) {}
        }
        try { // OWN_TIMELINE / OWN_XWAIT: what is still in memory (a window cut short by the end of the answer)
            for (int c = 0; c < TILES; ++c) {
                if (tl_path && !tl_done[c] && !tl_rec[c].empty()) tl_flush(c);
                if (xw_f && !xw_buf[c].empty()) xw_flush_card(c);
            }
        } catch (...) {}
        if (tl_f) std::fclose(tl_f);
        if (xw_f) std::fclose(xw_f);
#ifndef OWN41_ACT_BF16
        if (o.idx_split_check) // OWN_IDX_SPLIT_CHECK: the totals
            for (int c = 0; c < o.tp; ++c)
                std::fprintf(stderr, "OWN_IDX_SPLIT_CHECK total: card %d: %ld exchanges, %ld lists compared, %ld differ; "
                                     "%ld own q/proj rows, %ld differ\n", c, ixc_n[c], ixc_lists[c], ixc_bad[c], ixc_qrows[c], ixc_qbad[c]);
#endif
        if (o.idx_dsplit) // idxsplit-2 (OWN_IDX_DSPLIT): how many index layers ran split (and the check's totals)
            for (int c = 0; c < o.tp; ++c) {
                if (ixd_cnt[c]) { // OWN_IDX_DSPLIT_CHECK: the differing rows, counted on the card (queues drained above)
                    uint32_t h = 0;
                    try { qs[c].memcpy(&h, ixd_cnt[c], 4).wait(); ixd_bad[c] = (long)h; } catch (...) { ixd_bad[c] = -1; }
                }
                std::fprintf(stderr, "OWN_IDX_DSPLIT=%u: card %d: %ld one-token / %ld block index layers split (from %ld rows); "
                                     "check: %ld score rows compared (%ld token-layers), %ld differ\n", o.idx_dsplit, c,
                             ixd_calls[c], ixm_calls[c], o.idx_dsplit_min, ixd_rows[c], ixd_chk[c], ixd_bad[c]);
            }
        if (o.idx_dtopk) dtk_report(); // dtopk-1: layers by candidates (OWN_IDX_DTOPK=2: the check's counts, read once here)
        if (o.idx_dtopk_m) dtkm_report(); // dtopk-2: the checks' layers by candidates (and the check's counts)
        if (o.idx_filt || o.idx_filt_ck) ifl_report(); // idxfilt: the pre-filter's layers (and the check's counts)
        if (o.kv_shard) kvs_report(); // kvshard-1: the fetch counts (OWN_KV_SHARD=2: the check's, read once here)
        if (o.px_bcs) { // OWN_PX_BCS: every copy list idle before the arenas they write are closed and freed
            try { bcs_drain(); } catch (...) {}
            for (int c = 0; c < TILES; ++c) {
                for (auto &e : bcs_ev[c]) if (e) zeEventDestroy(e);
                if (bcs_pool[c]) zeEventPoolDestroy(bcs_pool[c]);
                if (bcs_cl[c]) zeCommandListDestroy(bcs_cl[c]);
                if (bcs_rl[c]) zeCommandListDestroy(bcs_rl[c]);
            }
        }
        for (int c = 0; c < TILES; ++c) // peers' arenas opened in this card's context
            for (int d = 0; d < TILES; ++d)
                if (c != d && xpeer[c][d])
                    zeMemCloseIpcHandle(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctxs[c]), xpeer[c][d]);
        for (int c = 0; c < TILES; ++c) // kvshard-1: peers' chunks opened in this card's context
            for (int d = 0; d < TILES; ++d)
                if (c != d && kvs_peer[c][d])
                    zeMemCloseIpcHandle(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctxs[c]), kvs_peer[c][d]);
        for (int c = 0; c < TILES; ++c) // kvshard push: peers' staging rows opened in this card's context (copy lists
            for (int d = 0; d < TILES; ++d) // drained above: bcs_drain)
                if (c != d && kvs_speer[c][d])
                    zeMemCloseIpcHandle(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctxs[c]), kvs_speer[c][d]);
        for (int t = 0; t < TILES; ++t) {
            if (!active[t]) continue;
            if (xerr[t]) sycl::free(xerr[t], ctxs[t]);
            for (void *p : owned[t]) sycl::free(p, ctxs[t]);
        }
        if (trace_f) fclose(trace_f);
    }
    Backend41(const Backend41 &) = delete;
    Backend41 &operator=(const Backend41 &) = delete;

    bool tile_active(int t) const { return active[t]; }
    const std::string &tile_pci(int t) const { return pci[t]; }

    // Free VRAM on the tile's card as the driver reports it (needs
    // ZES_ENABLE_SYSMAN=1 before SYCL starts). SIZE_MAX if unavailable.
    size_t free_bytes(int t) const {
        if (!devs[t].has(sycl::aspect::ext_intel_free_memory)) return SIZE_MAX;
        return devs[t].get_info<sycl::ext::intel::info::device::free_memory>();
    }

    // ---- weight upload ------------------------------------------------------
    bool wanted(const std::string &n) const {
        if (n == "per_layer_token_embd.weight") return false; // NVMe engram store
        if (n.find("exp_probs_b_vl") != std::string::npos) return false; // vision router bias
        int L = layer_of_name(n);
        if (L >= 0) return L >= o.layer_begin && L < o.layer_end;
        if (n == "token_embd.weight") return o.layer_begin == 0;
        return o.head; // output.weight, output_norm.weight
    }
    int tile_of(const std::string &n) const {
        int L = layer_of_name(n);
        if (L >= 0) return tile_of_layer(L);
        return n == "token_embd.weight" ? 0 : HEAD_TILE;
    }

    // Upload the selected weights (raw GGUF bytes) to their cards.
    void upload(const WeightTab &wt) {
        W = &wt;
        static constexpr size_t CHUNK = (size_t)2 << 30, PIECE = (size_t)32 << 20;
        struct Item {
            const std::string *name;
            const WeightTab::E *e;
            size_t bytes, chunk, off;
            bool packed;
            size_t rb, prb;   // raw / packed row bytes
            unsigned sr0, sr1; // rows of each expert (of the matrix) on this card: all unless tp splits it
            size_t fbytes;     // bytes read from the file
        };
        std::vector<Item> items[TILES];
        std::vector<size_t> chunk_sz[TILES];
        size_t need[TILES] = {}, total = 0;
        for (const auto &kv : wt.w) {
            if (!wanted(kv.first)) continue;
            const auto &e = kv.second;
            auto add = [&](int t) {
                const auto [a, b] = tp_rows(kv.first, e, t);
                Item it{&kv.first, &e, wt.bytes(e), 0, 0, false, wt.row_bytes(e), 0, a, b, wt.bytes(e)};
                const size_t nr = (size_t)(b - a) * (size_t)(e.experts ? e.experts : 1);
                if ((long)(b - a) != e.rows) it.bytes = it.fbytes = it.rb * nr;
                if (pack_wanted(kv.first, e)) {
                    it.packed = true;
                    it.prb = pk41::packed_row_bytes(e.type, (size_t)e.cols);
                    it.bytes = it.prb * nr;
                }
                items[t].push_back(it);
                // OWN_QB_OFF: a helper's copy of the heavy neighbour's query-b rows it computes (when its own
                // slice does not hold them): the same file rows, packed the same way
                if (const std::string *xn = qbo_extra(kv.first, t)) {
                    Item x = it;
                    x.name = xn;
                    x.sr0 = (unsigned)(qbo[t].hx0 * g.hd), x.sr1 = (unsigned)(qbo[t].hx1 * g.hd);
                    const size_t nx = (size_t)(x.sr1 - x.sr0);
                    if (!x.packed || e.experts || (long)x.sr1 > e.rows)
                        throw std::runtime_error("OWN_QB_OFF: query-b rows must be packed: " + kv.first);
                    x.fbytes = x.rb * nx;
                    x.bytes = x.prb * nx;
                    items[t].push_back(x);
                }
            };
            if (o.tp > 1)
                for (int t = 0; t < o.tp; ++t) add(t);
            else
                add(tile_of(kv.first));
        }
        for (int t = 0; t < TILES; ++t) {
            auto &v = items[t];
            std::sort(v.begin(), v.end(), [](const Item &a, const Item &b) {
                return a.e->shard != b.e->shard ? a.e->shard < b.e->shard : a.e->off < b.e->off;
            });
            for (auto &it : v) {
                size_t padded = (it.bytes + 255) & ~(size_t)255; // device bytes (packed size if packed)
                if (chunk_sz[t].empty() || chunk_sz[t].back() + padded > CHUNK) chunk_sz[t].push_back(0);
                it.chunk = chunk_sz[t].size() - 1;
                it.off = chunk_sz[t].back();
                chunk_sz[t].back() += padded;
                need[t] += padded;
                total += it.fbytes; // file bytes (progress counter)
            }
        }
        // preflight: every card must already have room (see header: no overcommit)
        const size_t margin = (size_t)384 << 20;
        std::string refuse;
        for (int t = 0; t < TILES; ++t) {
            if (!active[t]) continue;
            size_t fr = free_bytes(t);
            if (o.debug)
                std::fprintf(stderr, "  card %s (tile %d): need %s GiB, free %s GiB\n", pci[t].c_str(), t,
                             gib(need[t]).c_str(), fr == SIZE_MAX ? "?" : gib(fr).c_str());
            if (fr != SIZE_MAX && need[t] + margin > fr)
                refuse += " " + pci[t] + " needs " + gib(need[t] + margin) + " GiB, has " + gib(fr) + ";";
        }
        if (!refuse.empty())
            throw std::runtime_error("not enough free card memory:" + refuse +
                                     " refusing to load (overcommit would spill into host RAM)");
        const long floor_kb = o.host_floor_mib * 1024;
        auto host_low = [&] { return meminfo_kb("MemAvailable") < floor_kb; };
        if (host_low()) {
            // hostfloor-1 (2026-11-16): the runtime holds ~2.2 GB of system memory for a second or two after the six
            // contexts' kernels are built (driver counters: 2,173 -> 671 MiB); a 1M start met the floor inside that
            // spike (ck1m 20:39). Wait up to 15 s for it to pass before refusing.
            const auto w0 = std::chrono::steady_clock::now();
            const long a0 = meminfo_kb("MemAvailable") / 1024;
            while (host_low() && std::chrono::steady_clock::now() - w0 < std::chrono::seconds(15))
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
            const double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
            if (host_low())
                throw std::runtime_error("host MemAvailable is already below the " +
                                         std::to_string(o.host_floor_mib) + " MiB floor (waited 15 s)");
            std::fprintf(stderr, "hostfloor-1: host MemAvailable %ld MiB under the %ld MiB floor before the upload; "
                                 "%ld MiB after waiting %.1f s\n", a0, o.host_floor_mib,
                         meminfo_kb("MemAvailable") / 1024, ws);
        }
        // allocate the arenas (exact sizes), checking host memory between chunks
        std::vector<uint8_t *> chunks[TILES];
        for (int t = 0; t < TILES; ++t)
            for (size_t sz : chunk_sz[t]) {
                chunks[t].push_back(dalloc<uint8_t>(t, sz, false));
                if (host_low())
                    throw std::runtime_error("host memory fell below the floor while allocating on card " +
                                             pci[t] + " (card memory is spilling into host RAM)");
            }
        // copy: one thread per card, disk -> bounded staging -> card
        std::vector<int> dfd(wt.paths.size(), -1), bfd(wt.paths.size(), -1);
        for (size_t i = 0; i < wt.paths.size(); ++i) {
            dfd[i] = open(wt.paths[i].c_str(), O_RDONLY | O_DIRECT);
            bfd[i] = open(wt.paths[i].c_str(), O_RDONLY);
            if (bfd[i] < 0) throw std::runtime_error("open " + wt.paths[i]);
        }
        std::atomic<size_t> done{0};
        std::atomic<bool> stop{false};
        std::mutex err_mu;
        std::string err;
        int up_pauses = 0;       // hostfloor-2: copies paused for a host-memory dip (all cards)
        double up_pause_max = 0; // the longest pause (s)
        auto fail = [&](const std::string &m) {
            std::lock_guard<std::mutex> lk(err_mu);
            if (err.empty()) err = m;
            stop = true;
        };
        // uppar-1 (OWN_UP_PAR): at most up_par cards copy at once. Every card's copies hold ~0.2 GB of runtime staging
        // in host memory while they run (Shmem +1.1 GB with six; t135c), the low point of a 1M load; fewer cards at a
        // time keep it lower. The bytes on the cards are the same.
        std::mutex up_mu;
        std::condition_variable up_cv;
        int up_running = 0;
        const int up_max = std::clamp(o.up_par, 1, TILES);
        auto worker = [&](int t) {
            {
                std::unique_lock<std::mutex> lk(up_mu);
                up_cv.wait(lk, [&] { return up_running < up_max || stop; });
                ++up_running;
            }
            struct UpRelease {
                std::mutex &m; std::condition_variable &cv; int &n;
                ~UpRelease() { { std::lock_guard<std::mutex> lk(m); --n; } cv.notify_all(); }
            } up_release{up_mu, up_cv, up_running};
            uint8_t *stage = (uint8_t *)aligned_alloc(4096, PIECE + 8192);
            uint8_t *pstage = (uint8_t *)aligned_alloc(4096, PIECE + PIECE / 8 + 65536); // packed rows
            if (!stage || !pstage) { free(stage); free(pstage); return fail("staging alloc"); }
            try {
                for (const auto &it : items[t]) {
                  // a row slice (tp) is one file segment per expert: rows [sr0, sr1) of each
                  const bool whole = (long)(it.sr1 - it.sr0) == it.e->rows;
                  const size_t nseg = whole ? 1 : (size_t)(it.e->experts ? it.e->experts : 1);
                  const size_t raw = whole ? wt.bytes(*it.e) : (size_t)(it.sr1 - it.sr0) * it.rb; // file bytes per segment
                  const size_t seg_dev = it.packed ? raw / it.rb * it.prb : raw;
                  for (size_t sg = 0; sg < nseg && !stop; ++sg) {
                    uint8_t *dst = chunks[t][it.chunk] + it.off + sg * seg_dev;
                    const off_t fbase =
                        it.e->off + (off_t)(whole ? 0 : (sg * (size_t)it.e->rows + it.sr0) * it.rb);
                    for (size_t d = 0; d < raw && !stop;) {
                        // packed tensors move whole rows per piece
                        size_t n = it.packed ? std::min(PIECE / it.rb * it.rb, raw - d) : std::min(PIECE, raw - d);
                        off_t fo = fbase + (off_t)d, a0 = fo & ~(off_t)4095;
                        size_t lead = (size_t)(fo - a0), want = (lead + n + 4095) & ~(size_t)4095;
                        ssize_t got = dfd[it.e->shard] >= 0 ? pread(dfd[it.e->shard], stage, want, a0) : -1;
                        if (got < (ssize_t)(lead + n)) { // no O_DIRECT here: plain read
                            lead = 0;
                            for (size_t r = 0; r < n;) {
                                ssize_t k = pread(bfd[it.e->shard], stage + r, n - r, fo + (off_t)r);
                                if (k <= 0) throw std::runtime_error("short read " + *it.name);
                                r += (size_t)k;
                            }
                        }
                        if (it.packed) {
                            const size_t nr = n / it.rb;
                            for (size_t r = 0; r < nr; ++r)
                                pk41::pack_row(it.e->type, stage + lead + r * it.rb, pstage + r * it.prb,
                                               (size_t)it.e->cols);
                            qs[t].memcpy(dst + d / it.rb * it.prb, pstage, nr * it.prb).wait();
                        } else {
                            qs[t].memcpy(dst + d, stage + lead, n).wait();
                        }
                        d += n;
                        done += n;
                        // hostfloor-2 (2026-11-17): a dip pauses this card's copies (up to 15 s) instead of ending
                        // the load at once. The runtime's ~2 GB for a second or two after the kernel build can fall
                        // inside the upload's first seconds (ck1m2 x1m_b 00:36:40: 13.7 GB -> 1.64 GB in 6 s, back
                        // within ~1 s in the starts that passed). Nothing is allocated while paused; a dip that
                        // does not pass still ends the load.
                        if (host_low()) {
                            const auto w0 = std::chrono::steady_clock::now();
                            while (host_low() && !stop && std::chrono::steady_clock::now() - w0 < std::chrono::seconds(15))
                                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                            const double ws = std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count();
                            if (host_low()) fail("host MemAvailable fell below the floor during upload (waited " +
                                                 std::to_string((int)ws) + " s)");
                            std::lock_guard<std::mutex> lk(err_mu);
                            ++up_pauses;
                            up_pause_max = std::max(up_pause_max, ws);
                        }
                    }
                  }
                  if (stop) break;
                }
            } catch (const std::exception &ex) {
                fail(std::string("upload tile ") + std::to_string(t) + ": " + ex.what());
            }
            free(stage);
            free(pstage);
        };
        std::vector<std::thread> th;
        auto t0 = std::chrono::steady_clock::now();
        for (int t = 0; t < TILES; ++t)
            if (active[t] && !items[t].empty()) th.emplace_back(worker, t);
        size_t last_print = 0;
        while (done < total && !stop) {
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
            if (o.debug && done - last_print >= ((size_t)8 << 30)) {
                last_print = done;
                double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                std::fprintf(stderr, "  upload %.1f/%.1f GB  %.2f GB/s  host avail %ld MiB\n", done / 1e9,
                             total / 1e9, done / 1e9 / s, meminfo_kb("MemAvailable") / 1024);
            }
        }
        for (auto &x : th) x.join();
        for (int fd : dfd) if (fd >= 0) close(fd);
        for (int fd : bfd) if (fd >= 0) close(fd);
        if (!err.empty()) throw std::runtime_error(err);
        if (up_pauses)
            std::fprintf(stderr, "hostfloor-2: the upload's copies paused %d times for host MemAvailable under the %ld MiB "
                                 "floor (longest %.1f s)\n", up_pauses, o.host_floor_mib, up_pause_max);
        for (int t = 0; t < TILES; ++t)
            for (const auto &it : items[t]) {
                wgt[t][*it.name] = {chunks[t][it.chunk] + it.off, it.bytes, t, it.packed, it.sr0, it.sr1 - it.sr0};
                if (it.packed) { ++packed_tensors; packed_bytes += it.bytes; }
            }
        uploaded_bytes = total;
        if (getenv("OWN_ALLOC_LOG") && atoi(getenv("OWN_ALLOC_LOG")) != 0) { // allocmap-1: weight bytes per card by kind
            std::map<std::string, std::vector<size_t>> by; // kind (the name without its blk.N.) -> bytes per card
            for (int t = 0; t < TILES; ++t)
                for (const auto &it : items[t]) {
                    std::string k = *it.name;
                    const size_t b = k.find("blk."), e = b == std::string::npos ? b : k.find('.', b + 4);
                    if (e != std::string::npos) k = k.substr(0, b) + k.substr(e + 1);
                    auto &v = by[k];
                    v.resize(TILES);
                    v[t] += it.bytes;
                }
            std::string r;
            char s[64];
            for (const auto &[k, v] : by) {
                size_t lo = SIZE_MAX, hi = 0;
                for (int t = 0; t < TILES; ++t)
                    if (active[t]) lo = std::min(lo, v[t]), hi = std::max(hi, v[t]);
                if (hi < ((size_t)16 << 20) && hi - lo < ((size_t)4 << 20)) continue; // (small and even)
                r += " " + k + ":";
                for (int t = 0; t < TILES; ++t)
                    if (active[t]) { std::snprintf(s, sizeof s, "%s%.0f", r.back() == ':' ? "" : "/", v[t] / 1048576.0); r += s; }
            }
            std::fprintf(stderr, "alloc weights MiB per card by kind (16 MiB or more, or uneven by 4 MiB):%s\n", r.c_str());
        }
    }
    size_t uploaded_bytes = 0;
    size_t packed_tensors = 0, packed_bytes = 0;
    // Weights read only by gemv / gemv_grouped / routed_gemv may be packed;
    // the token embedding is read row-by-row by EmbedRow and stays raw.
    bool pack_wanted(const std::string &n, const WeightTab::E &e) const {
#ifdef OWN41_ACT_BF16
        (void)n; (void)e;
        return false; // packed kernels take f32 activations
#else
        if (!o.packed || n == "token_embd.weight") return false;
        if (e.type == iq3::Type::F32 && n.rfind("dsp.", 0) == 0) return false; // the draft's router stays F32
        if (e.type == iq3::Type::MXFP4) // only the draft's routed experts (dr_routed reads the packed form)
            return o.dr_mxp && n.rfind("dsp.", 0) == 0 && e.experts > 0 && (e.cols == 5120 || e.cols == 2304);
        if (e.type == iq3::Type::F32) { // the router: upload refuses (pack_row) if a value is not exact in 16 bits
            static const std::string rn = "ffn_gate_inp.weight";
            return o.router16 && e.cols == 5120 && e.experts == 0 && n.size() > rn.size() &&
                   n.compare(n.size() - rn.size(), rn.size(), rn) == 0;
        }
        return pk41::packable(e.type, (size_t)e.cols, e.experts > 0);
#endif
    }

    // ---- public decode state -----------------------------------------------
    long pos = 0;
    long src_len[4] = {0, 0, 0, 0};
    std::vector<int64_t> comp_ids; // mapped ids history (driver-maintained)
    const uint8_t *eng_base[2] = {}; // Q5_K tables for layers 1/14
    int64_t eng_primes[2][3][8];
    int64_t eng_off[2][24];
    int64_t eng_mult[2][4];
    int64_t eng_pad = 0;

    // profile (OWN_PROF): wall time per op group, with a queue wait at every
    // mark. The waits change the totals; use it for shares, not for tok/s.
    bool prof_on = false;
    std::map<std::string, double> prof_t;
    double prof_last = 0;
    static double now_s() {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void prof_begin(int t) {
        if (o.tp > 1 && !o.gprof) return;
        if (o.gprof) {
            gmarks.clear();
            kevs.clear(); // steps without a collect (prompt reading) leave theirs behind
            gmark("begin", t);
            return;
        }
        if (!prof_on) return;
        qs[t].wait();
        prof_last = now_s();
    }
    // GPU-time profile (Options::gprof): a barrier at every mark; per card, the
    // device time between consecutive marks of one step goes to the later
    // mark's name. Includes idle time on the card while the host had not yet
    // submitted (host-bound gaps), excludes everything before a card's first
    // mark in the step (hand-over from the previous card).
    struct GMark { const char *name; int t; sycl::event e; };
    std::vector<GMark> gmarks;
    std::map<std::string, double> gprof_t; // seconds, summed over steps
    std::map<std::string, long> gprof_n;
    void gmark(const char *name, int t) { gmarks.push_back({name, t, qs[t].ext_oneapi_submit_barrier()}); }
    // kernel-type profile (Options::kprof): start-to-end time of every launch
    struct KEv { const char *name; sycl::event e; };
    std::vector<KEv> kevs;
    std::map<std::string, double> kprof_t;
    std::map<std::string, long> kprof_n;
    template <typename K> static const char *kname() {
        static const std::string n = [] {
            int st = 0;
            char *d = abi::__cxa_demangle(typeid(K).name(), nullptr, nullptr, &st);
            std::string r = st == 0 && d ? d : typeid(K).name();
            std::free(d);
            for (const char *pre : {"ops41sycl::", "own41::"})
                for (size_t q; (q = r.find(pre)) != std::string::npos;) r.erase(q, std::strlen(pre));
            return r;
        }();
        return n.c_str();
    }
    void kev(int tile, const char *name, const sycl::event &e) {
        if (o.xl2) qlast[tile] = e; // OWN_XL2: the prefetch launch is released by the exchange's producer
        if (o.kprof && (o.tp <= 1 || tile == o.prof_card)) kevs.push_back({name, e}); // tp: one card's kernels
        if (tl_on[tile]) tl_add(tile, name, e); // OWN_TIMELINE window
    }
    void gprof_collect() {
        if (!o.gprof) return;
        for (auto &k : kevs) {
            k.e.wait();
            const long long a = (long long)k.e.get_profiling_info<sycl::info::event_profiling::command_start>();
            const long long b = (long long)k.e.get_profiling_info<sycl::info::event_profiling::command_end>();
            kprof_t[k.name] += (b - a) * 1e-9;
            kprof_n[k.name] += 1;
        }
        kevs.clear();
        std::vector<long long> last(TILES, -1);
        for (auto &m : gmarks) {
            m.e.wait();
            const long long e = (long long)m.e.get_profiling_info<sycl::info::event_profiling::command_end>();
            if (last[m.t] >= 0) { gprof_t[m.name] += (e - last[m.t]) * 1e-9; gprof_n[m.name] += 1; }
            last[m.t] = e;
        }
        gmarks.clear();
    }
    // pace: 0 = never wait between operators, 1 = wait at the end of each
    // layer, 2 = wait at every operator-group mark (OWN_PACE)
    int pace = 0;
    // keep_warm (OWN_KEEP_WARM): 0 off; 1 = after each layer, run a tiny kernel
    // on every OTHER active card and wait for it; 2 = only on the next card in
    // line. An idle card clocks down within a fraction of a second and then
    // runs its whole slice of layers ~40 % slower. No power setting is changed.
    int keep_warm = 1;
    void warm(int t) {
        if (!keep_warm) return;
        int next = -1;
        for (int k = 1; k <= TILES; ++k) {
            int t2 = (t + k) % TILES;
            if (active[t2] && t2 != t) { next = t2; break; }
        }
        for (int t2 = 0; t2 < TILES; ++t2) {
            if (!active[t2] || t2 == t) continue;
            if (keep_warm == 2 && t2 != next) continue;
            float *p = sc[t2].warm;
            qs[t2].submit([&](sycl::handler &hh) {
                hh.parallel_for(sycl::nd_range<1>(warm_items, 32), [=](sycl::nd_item<1> it) {
                    size_t g = it.get_global_linear_id();
                    p[g & 1023] = float(g);
                });
            });
        }
        for (int t2 = 0; t2 < TILES; ++t2) {
            if (!active[t2] || t2 == t) continue;
            if (keep_warm == 2 && t2 != next) continue;
            qs[t2].wait();
        }
    }
    size_t warm_items = 32;
    // wait right after every host->card copy (OWN_H2D_WAIT, default on): on this
    // stack a host-pointer copy left pending slows every launch behind it
    int hc_fin_form = 0; // OWN_HC_FIN=1: the stream mix's finish by constant-lane broadcasts (HcMixFinishSG::run_bc)
    bool h2d_wait = true;
    // tp: the step's head (final norm, output rows, argmax) is skipped; a prompt token whose
    // next word nobody reads (every prompt token but the last). decode_step returns -1 then.
    bool skip_head = false;
    // drlast-1: the first position whose draft window rows survive the prompt (the driver's prompt loop sets it to the
    // prompt's end - 128; -1 = every block runs the draft's capture and injection)
    long dr_keep_from = -1;
    // tp: token index inside a multi-token step (0 in one-token steps); the card's position is pos + tokoff
    // tokens per multi-token step, at most (OWN41_MTX, default 256; 16 until 2026-11-11, then 64). Only capacities
    // follow it: block buffers, exchange regions, the ring's block area, the kernels' per-token tables.
    static constexpr int MTX = (int)ops41sycl::MT_MAX;
    // blocks of up to MTF tokens run the one-sub-group dense forms (DenseRowsM / GemvTM / HcDotsRowsM) built at
    // MTF tokens, as before; larger blocks run the same per-token groups (rowg<G> of the same G) spread over
    // sub-groups or launches. The block buffers hold MTA tokens (8 spare: token groups of G <= 9 read up to
    // ceil(mt / G) * G tokens' inputs and store only t < mt).
    static constexpr int MTF = 16, MTA = MTX + 8;
    // px-512 (OWN_PX_BIG): blocks of up to MTB tokens (two OWN_PX halves of at most MTX); the block buffers and the
    // exchange regions hold mtb_n() tokens (+ 8 spare: mtba_n()); without it MTX (+ 8) as before. The kernels' token
    // capacities (MTX, MTA: the ring's block area, ws_rows' x capacity, the index tables) do not change.
    static constexpr int MTB = 2 * MTX;
    int mtb_n() const { return o.px_big ? MTB : MTX; }
    size_t mtba_n() const { return (size_t)mtb_n() + 8; }
    long tokoff[TILES] = {};
    long cpos(int c) const { return pos + tokoff[c]; }
    void prof(const char *name, int t) {
        if (o.tp > 1) { // card 0's marks only; never a host wait (a card may be waiting for a peer not yet submitted)
            if (o.gprof && t == o.prof_card) gmark(name, t);
            return;
        }
        if (o.gprof) {
            gmark(name, t);
            return;
        }
        if (!prof_on) {
            if (pace >= 2) qs[t].wait();
            return;
        }
        qs[t].wait();
        double n = now_s();
        prof_t[name] += n - prof_last;
        prof_last = n;
    }

    // trace (same record format and tags as cpu_run_v41; OWN_TRACE)
    FILE *trace_f = nullptr;
    bool trace_on = false;
    int trace_step = 0;

    // segment mode: reference streams + pre-mix enter at the first layer
    void set_streams(const float *s4h, const float *pre4) {
        int t = o.layer_begin < o.layer_end ? tile_of_layer(o.layer_begin) : HEAD_TILE;
        for (size_t i = 0; i < 4 * (size_t)g.h; ++i) h_streams[i] = Act::wr(s4h[i]);
        if (o.tp > 1) {
            for (int c = 0; c < o.tp; ++c) {
                qs[c].memcpy(streams[c], h_streams.data(), sizeof(act_t) * 4 * (size_t)g.h);
                qs[c].memcpy(sc[c].cur_pre, pre4, 16);
                qs[c].wait();
            }
            return;
        }
        qs[t].memcpy(streams[t], h_streams.data(), sizeof(act_t) * 4 * (size_t)g.h);
        qs[t].memcpy(sc[t].cur_pre, pre4, 16);
        qs[t].wait();
        cur = t;
    }
    // segment mode: a row published by a source layer outside the range
    void append_published(int si, const float *ckv_row, const float *ik_row) {
        if (o.kv_shard) throw std::runtime_error("OWN_KV_SHARD: not with host-published rows (segment mode)");
        std::vector<uint16_t> kvr(g.hd), ikr(128);
        for (int i = 0; i < g.hd; ++i) kvr[i] = ops41::bf16b(ckv_row[i]);
        for (int i = 0; i < 128; ++i) ikr[i] = ops41::bf16b(ik_row[i]);
        append_row_host(si, kvr.data(), ikr.data());
        if (o.tp > 1) // host rows reach the cards through sync_rows; the cards' row counts follow
            for (int c = 0; c < o.tp; ++c) ++tlen[c][si];
    }

    // The 24 hashed engram rows per engram layer are cold 4 KiB reads from the
    // 135 GB table (about 2 ms per layer when taken inline). Their ids depend
    // only on the token history, so ask the kernel for them at step start.
    void engram_prefetch() {
        static const long page = sysconf(_SC_PAGESIZE);
        auto l = iq3::layout(iq3::Type::Q5_K);
        for (int li = 0; li < 2; ++li) {
            int L = li == 0 ? 1 : 14;
            if (L < o.layer_begin || L >= o.layer_end || !eng_base[li]) continue;
            if ((long)comp_ids.size() <= pos) continue;
            int64_t ids[24];
            engram_hash((int)pos, li, ids);
            for (int c = 0; c < 24; ++c) {
                uintptr_t a = (uintptr_t)(eng_base[li] + (size_t)ids[c] * l.bytes);
                uintptr_t a0 = a & ~(uintptr_t)(page - 1);
                madvise((void *)a0, (size_t)(a + l.bytes - a0), MADV_WILLNEED);
            }
        }
    }

    // eng-spread-1: card c's share (r % tp == c of the 48 rows, both engram layers) of engram_prefetch's requests
    void engram_ask_share(int c) {
        static const long page = sysconf(_SC_PAGESIZE);
        auto l = iq3::layout(iq3::Type::Q5_K);
        const long p_ = cpos(c);
        if ((long)comp_ids.size() <= p_) return;
        for (int li = 0, r = 0; li < 2; ++li) {
            const int L = li == 0 ? 1 : 14;
            if (L < o.layer_begin || L >= o.layer_end || !eng_base[li]) { r += 24; continue; }
            int64_t ids[24];
            engram_hash((int)p_, li, ids);
            for (int k = 0; k < 24; ++k, ++r) {
                if (r % o.tp != c) continue;
                const uintptr_t a = (uintptr_t)(eng_base[li] + (size_t)ids[k] * l.bytes), a0 = a & ~(uintptr_t)(page - 1);
                madvise((void *)a0, (size_t)(a + l.bytes - a0), MADV_WILLNEED);
            }
        }
    }
    // decode one token; returns the next token id (-1 when the head is not loaded)
    int32_t decode_step(int32_t token) {
        if (o.tp > 1) return decode_step_tp(token);
        const int H_ = g.h;
        engram_prefetch();
        if (o.layer_begin == 0) {
            const auto &te = we("token_embd.weight");
            const uint8_t *row = (const uint8_t *)wgt[0].at("token_embd.weight").p + (size_t)token * wrb(te);
            launch(0, H_, 32, ops41sycl::EmbedRowA<Act>{te.type, H_}, row, sc[0].x);
            launch(0, H_, 32, ops41sycl::Broadcast4A<Act>{H_}, (const act_t *)sc[0].x, streams[0]);
            float pm[4] = {1, 0, 0, 0};
            qs[0].memcpy(sc[0].cur_pre, pm, 16);
            qs[0].wait();
            cur = 0;
            tra(0, TT_EMBED, 0, streams[0], 4 * (size_t)H_);
        }
        prof_begin(cur);
        for (int L = o.layer_begin; L < o.layer_end; ++L) {
            int t = tile_of_layer(L);
            if (t != cur) { migrate(t); prof("migrate", t); }
            layer(L, t);
        }
        int32_t next = -1;
        if (o.head) {
            if (cur != HEAD_TILE) migrate(HEAD_TILE);
            auto &s = sc[HEAD_TILE];
            launch(HEAD_TILE, H_, 32, ops41sycl::HcPreA<Act>{H_}, (const act_t *)streams[HEAD_TILE],
                   (const float *)s.cur_pre, s.x);
            rmsnorm(HEAD_TILE, s.x, "output_norm.weight", H_, s.xn);
            gemv(HEAD_TILE, "output.weight", s.xn, logits_, true);
            if (o.small_fast) { // same result as Argmax (order-free definition), test_small_v41_device.cpp
                const int G = (g.vocab + AM_CH - 1) / AM_CH;
                launch_sg(HEAD_TILE, G, ops41sycl::ArgmaxP1{g.vocab, AM_CH}, (const float *)logits_, am_v_, am_i_);
                launch_sg(HEAD_TILE, 1, ops41sycl::ArgmaxP2{G}, (const float *)am_v_, (const int32_t *)am_i_, tok_out_);
            } else {
                launch_sg(HEAD_TILE, 1, ops41sycl::Argmax{g.vocab}, (const float *)logits_, tok_out_,
                          (float *)nullptr);
            }
            qs[HEAD_TILE].memcpy(&next, tok_out_, 4).wait();
            prof("head", HEAD_TILE);
            tra(40, TT_FINAL_N, HEAD_TILE, s.xn, H_);
            trf(40, TT_LOGITS, HEAD_TILE, logits_, g.vocab);
        } else {
            qs[cur].wait();
        }
        ++pos;
        return next;
    }

    // top-5 of the last logits (debug print; D2H of the whole vector)
    std::vector<std::pair<int, float>> top5() {
        std::vector<float> lg(g.vocab);
        if (o.tp > 1)
            for (int c = 0; c < o.tp; ++c)
                qs[c].memcpy(lg.data() + tv0[c], tlog[c], (size_t)(tv1[c] - tv0[c]) * 4).wait();
        else
            qs[HEAD_TILE].memcpy(lg.data(), logits_, (size_t)g.vocab * 4).wait();
        std::vector<int> ord(g.vocab);
        for (int i = 0; i < g.vocab; ++i) ord[i] = i;
        std::partial_sort(ord.begin(), ord.begin() + 5, ord.end(),
                          [&](int a, int b) { return lg[a] > lg[b]; });
        std::vector<std::pair<int, float>> r;
        for (int i = 0; i < 5; ++i) r.push_back({ord[i], lg[ord[i]]});
        return r;
    }

    // state handoff: upload rings + caches from the CPU runner's dump.
    void load_state(long pos_, const long lens[4],
                    const std::vector<std::vector<float>> &rings, // [40][128*512]
                    const std::vector<std::vector<float>> &ckv,   // [4][rows*512]
                    const std::vector<std::vector<float>> &ik,    // [4][rows*128]
                    const float kv_state[4][1024], const float score_state[4][1024]) {
        if (o.kv_shard) // kvshard-1: the hand-off's rows are not split by owner (no shard of a loaded state yet)
            throw std::runtime_error("OWN_KV_SHARD: not with a loaded state (load_state)");
        pos = pos_;
        std::vector<uint16_t> tmp;
        auto up16 = [&](void *dst, const float *src, size_t n, int t) {
            if (!n) return;
            tmp.resize(n);
            for (size_t i = 0; i < n; ++i) tmp[i] = ops41::bf16b(src[i]);
            qs[t].memcpy(dst, tmp.data(), n * 2).wait(); // tmp is reused: wait
        };
        for (int L = o.layer_begin; L < o.layer_end; ++L) {
            if (o.tp > 1)
                for (int c = 0; c < o.tp; ++c) up16(ring[c][L], rings[L].data(), rings[L].size(), c);
            else
                up16(ring[tile_of_layer(L)][L], rings[L].data(), rings[L].size(), tile_of_layer(L));
        }
        static const int srcs[4] = {2, 8, 14, 20};
        for (int i = 0; i < 4; ++i) {
            src_len[i] = lens[i];
            size_t cap = (i == 3 ? (size_t)max_seq + 2 : (size_t)max_seq / 2 + 2);
            if ((size_t)lens[i] > cap) throw std::runtime_error("state exceeds max_seq");
            h_ckv[i].resize(ckv[i].size());
            h_ik[i].resize(ik[i].size());
            for (size_t k = 0; k < ckv[i].size(); ++k) h_ckv[i][k] = ops41::bf16b(ckv[i][k]);
            for (size_t k = 0; k < ik[i].size(); ++k) h_ik[i][k] = ops41::bf16b(ik[i][k]);
            for (int t = 0; t < TILES; ++t) synced[t][i] = 0; // cards catch up on first use
            int st = o.tp > 1 ? 0 : tile_of_layer(srcs[i]); // tp: kv_state goes to every card below
            if (o.tp > 1) {
                for (int c = 0; c < o.tp; ++c) {
                    tlen[c][i] = lens[i];
                    if (srcs[i] >= o.layer_begin && srcs[i] < o.layer_end) {
                        qs[c].memcpy(sc[c].kv_state + (size_t)i * 2 * g.hd, kv_state[i], 1024 * 4);
                        qs[c].memcpy(sc[c].score_state + (size_t)i * 2 * g.hd, score_state[i], 1024 * 4);
                        qs[c].wait();
                    }
                }
                continue;
            }
            if (srcs[i] >= o.layer_begin && srcs[i] < o.layer_end) {
                qs[st].memcpy(sc[st].kv_state + (size_t)i * 2 * g.hd, kv_state[i], 1024 * 4);
                qs[st].memcpy(sc[st].score_state + (size_t)i * 2 * g.hd, score_state[i], 1024 * 4);
                qs[st].wait();
            }
        }
    }

    flash41::GeometryV41 g;
    int max_seq;
    Options o;

private:
    // ---- device resources ----------------------------------------------------
    bool active[TILES] = {};
    std::string pci[TILES];
    std::vector<sycl::context> ctxs;
    std::vector<sycl::device> devs;
    std::vector<sycl::queue> qs;
    std::vector<sycl::queue> cqs; // OWN_ENG_CQ: one more in-order queue per card (same context), copies only
    std::vector<sycl::queue> pfq; // OWN_XL2: the prefetch launches' own queue per card (tg89: on cqs they held the
                                  // engram copies back, 80 -> 257 us per step, and plain answers lost 14 %)
    std::vector<sycl::queue> xqs; // OWN_PX: the exchange queue per card (same context; px_submit)
    std::vector<void *> owned[TILES];
    std::unordered_map<std::string, DevPtr> wgt[TILES]; // per card (tp: every card holds its slice)
    const WeightTab *W = nullptr;
    act_t *streams[TILES] = {};
    uint16_t *ckv_mirror[TILES][4] = {}; // (OWN_KV_SHARD=1: not allocated)
    uint16_t *ik_mirror[TILES][4] = {};
    int32_t *cidx_mirror[TILES][8] = {};
    // kvshard-1 (OWN_KV_SHARD): card c's chunks of the four sources in one allocation (source s from row kvs_coff[s],
    // kvs_nloc[s] rows), mapped into every peer's context (kvs_peer[c][d]: card d's allocation as card c reads it;
    // [c][c] its own); the newest kv_tail rows of each source (slot r % kv_tail); the staging rows (mtb_n() tokens x 512
    // rows: token t's list entry j at row t * 512 + j; one-token steps use token 0's) and their slot lists (same index);
    // OWN_KV_SHARD=2: one mark word per row (distinct rows per list), the check's per-launch words and 64-bit totals
    // ([0..15] one-token steps, [16..31] blocks: KvStageFold's layout)
    uint16_t *kvs_chunk[TILES] = {}, *kvs_tail[TILES][4] = {}, *kvs_stg[TILES] = {};
    void *kvs_peer[TILES][TILES] = {};
    int32_t *kvs_sl[TILES] = {};
    uint32_t *kvs_mark[TILES] = {}, *kvs_cw[TILES] = {};
    uint64_t *kvs_ct[TILES] = {};
    uint32_t kvs_stamp[TILES] = {};
    size_t kvs_coff[4] = {}, kvs_nloc[4] = {};
    long kvs_n1[TILES] = {}, kvs_nm[TILES] = {}; // fetch launches: one-token steps, blocks pulled (KvGather)
    // kvshard push (OWN_KV_PUSH): every card's staging rows mapped into every peer's context (kvs_speer[c][d]: card d's
    // staging as card c's copy engine writes it; [c][c] its own); per card the class words of a half's tokens (kvp_tb:
    // mtb_n() x KVP_K) and the half's class bases + counts (kvp_hb on the card, 2 x KVP_K words; kvp_h the host's copy,
    // read once per half and index layer); host counts: halves pushed, rows staged (all / from the tail / own chunk),
    // rows this card pushed to each peer and the largest such run
    void *kvs_speer[TILES][TILES] = {};
    uint32_t *kvp_tb[TILES] = {}, *kvp_hb[TILES] = {};
    uint32_t kvp_h[TILES][2 * ops41sycl::KVP_K + 2] = {}; // (+ [2 K]: kvdedup-1's list entries with a row)
    // kvdedup-1 (OWN_KV_DEDUP) per card: the half's row bitmap (kvd_nw words: every source's rows), per word the
    // chunk's earlier words' counts below / at or past tail0, per chunk (kvd_nq) the totals and the bases, the entry
    // counter, rowof (staging row -> row, mtb_n() x 512); kvd_ent / kvd_all: entries and distinct rows staged
    uint32_t *kvd_bm[TILES] = {}, *kvd_wpc[TILES] = {}, *kvd_wpt[TILES] = {}, *kvd_cc[TILES] = {}, *kvd_ct[TILES] = {},
             *kvd_cb[TILES] = {}, *kvd_tq[TILES] = {}, *kvd_en[TILES] = {}, *kvd_row[TILES] = {};
    unsigned kvd_nw = 0, kvd_nq = 0;
    unsigned long long kvd_ent[TILES] = {};
    long kvs_np[TILES] = {};
    unsigned long long kvp_all[TILES] = {}, kvp_tl[TILES] = {}, kvp_own[TILES] = {}, kvp_max[TILES] = {};
    uint16_t *ring[TILES][40] = {}; // window ring per card per layer
    float *cos_yarn[TILES] = {}, *sin_yarn[TILES] = {}, *cos_base[TILES] = {}, *sin_base[TILES] = {};
    // ropewin-1 (OWN_ROPE_WIN): the window [rw0[c], rw0[c] + RW) of every table on card c (rwin). When a position
    // comes within RW_NEED of the window's edge, the next window (start: the position - RW_BACK) is filled into the
    // card's OTHER device copy (two per card, k = rwh[c]) on its in-order queue and becomes current: a row pointer
    // taken from the old window earlier in the same step still reads the old copy, untouched until the refill after
    // next (>= RW - RW_BACK - RW_NEED = 10,240 positions on), by then long done. A pointer's rows (its position + up
    // to RW_NEED) lie inside the window it was taken from. Each device copy has its host buffer, reused only after
    // that copy's previous upload finished.
    static constexpr long RW = 16384, RW_BACK = 4096, RW_NEED = 2048;
    bool rwin = false;
    long rw0[TILES] = {};
    int rwh[TILES] = {};
    float *rwdev[TILES][2] = {}; // 4 tables x RW x 32 floats each: cos yarn, sin yarn, cos base, sin base
    std::vector<float> rwbuf[TILES][2];
    sycl::event rwev[TILES][2];
    bool rwev_on[TILES][2] = {};
    std::vector<double> rwf[2]; // the 32 frequencies, [0] base, [1] yarn (build_rope_tables)
    double *rwfd[TILES] = {};   // ropedev-1: 32 yarn then 32 base frequencies on card c
    uint32_t *rfx_pos[TILES] = {}, *rfx_idx[TILES] = {}; // ropedev-1 fix-ups (RopeFixD), the same list on every card
    float *rfx_val[TILES] = {};
    unsigned rfx_n = 0;
    std::atomic<long> rw_fills{0}; // (card threads)
    void rope_fill(float *c, float *sn, int yarn, long p0, long n) const { // positions p0 .. p0 + n - 1
        const std::vector<double> &f = rwf[yarn ? 1 : 0];
        for (long q = 0; q < n; ++q) {
            const int p = (int)(p0 + q);
            for (int i = 0; i < 32; ++i) {
                c[(size_t)q * 32 + i] = (float)std::cos(p * f[i]);
                sn[(size_t)q * 32 + i] = (float)std::sin(p * f[i]);
            }
        }
    }
    void rope_ensure(int c, long p) {
        if (!rwin) return;
        const long lo = std::max(0L, p - RW_NEED), hi = std::min((long)max_seq, p + RW_NEED);
        if (rw0[c] >= 0 && lo >= rw0[c] && hi <= rw0[c] + RW) return;
        long w0 = std::max(0L, p - RW_BACK);
        if (w0 + RW > (long)max_seq) w0 = (long)max_seq - RW;
        const int k = rw0[c] < 0 ? 0 : rwh[c] ^ 1;
        if (o.rope_dev) { // ropedev-1: filled by a launch on the in-order queue, after every launch that reads the old copy
            float *d = rwdev[c][k];
            launch(c, (size_t)RW * 32, 256, ops41sycl::RopeFillD{(int)w0, (unsigned)RW}, (const double *)rwfd[c], d);
            if (rfx_n)
                launch(c, rfx_n, 64, ops41sycl::RopeFixD{(int)w0, (unsigned)RW, rfx_n}, (const uint32_t *)rfx_pos[c],
                       (const uint32_t *)rfx_idx[c], (const float *)rfx_val[c], d);
            cos_yarn[c] = d, sin_yarn[c] = d + (size_t)RW * 32, cos_base[c] = d + (size_t)2 * RW * 32;
            sin_base[c] = d + (size_t)3 * RW * 32;
            rw0[c] = w0, rwh[c] = k;
            ++rw_fills;
            return;
        }
        if (rwev_on[c][k]) rwev[c][k].wait(); // (that copy's last upload: >= 10,240 positions ago)
        std::vector<float> &b = rwbuf[c][k];
        b.resize((size_t)4 * RW * 32);
        float *cy = b.data(), *sy = cy + (size_t)RW * 32, *cbs = sy + (size_t)RW * 32, *sbs = cbs + (size_t)RW * 32;
        rope_fill(cy, sy, 1, w0, RW);
        rope_fill(cbs, sbs, 0, w0, RW);
        float *d = rwdev[c][k];
        rwev[c][k] = qs[c].memcpy(d, b.data(), b.size() * 4); // (in order after every launch already on the queue)
        rwev_on[c][k] = true;
        cos_yarn[c] = d, sin_yarn[c] = d + (size_t)RW * 32, cos_base[c] = d + (size_t)2 * RW * 32;
        sin_base[c] = d + (size_t)3 * RW * 32;
        rw0[c] = w0, rwh[c] = k;
        ++rw_fills;
    }
    // position p's row of a rope table on card c (sn: sine; yarn: the yarn tables); a kernel reads it and up to
    // RW_NEED positions on
    const float *rope_t(int c, bool yarn, bool sn, long p) {
        if (p < 0 || p >= (long)max_seq) throw std::runtime_error("rope: position beyond max_seq");
        rope_ensure(c, p);
        const float *t = sn ? (yarn ? sin_yarn[c] : sin_base[c]) : (yarn ? cos_yarn[c] : cos_base[c]);
        return t + (size_t)(rwin ? p - rw0[c] : p) * 32;
    }
    float *logits_ = nullptr;
    int32_t *tok_out_ = nullptr;
    static constexpr int AM_CH = 512; // argmax pass-1 span per sub-group
    float *am_v_ = nullptr;
    int32_t *am_i_ = nullptr;
    int cur = 0;
    std::vector<act_t> h_streams;
    // Host copies of the state every card mirrors (KV rows are BF16 in both
    // activation modes). A card is brought up to date only when a layer on
    // it is about to read the state, with non-blocking uploads: the old
    // design copied every new row and index list to all six cards and waited
    // on each queue, about 80 blocking round trips per token.
    std::vector<uint16_t> h_ckv[4], h_ik[4]; // append-only; capacity reserved, so pointers stay valid
    long synced[TILES][4] = {};              // rows already on each card
    std::vector<int32_t> h_cidx[8][4];       // 4-deep ring per slot: a pending upload never sees a rewrite
    unsigned cidx_ver[8] = {}, tile_cidx_ver[TILES][8] = {};
    std::vector<act_t> h_eng[TILES][2][2];   // engram rows per card, two alternating buffers per engram layer
    unsigned eng_flip[TILES][2] = {};
    std::vector<uint8_t> h_engr[TILES][2][2]; // eng_dev: the raw rows (ordinary host memory, copied like h_eng;
                                              // pinned host buffers were in the run that faulted, e72), same alternation
    uint8_t *tengr[TILES][2] = {};           // eng_dev: the raw rows on the card
  public:
    double eng_t[TILES] = {};                // host time in the engram row upload per card (seconds; the caller resets)
    long eng_n[TILES] = {};
    double eng_tq[TILES] = {};               // of which OWN_ENG_DEV's copy + decode launch calls
    double eng_tsh[TILES] = {};              // tpd-3: of eng_t, OWN_ENG_EARLY's share (the madvise calls + the touch)
    long eng_ru[TILES][4] = {};              // tpd-3: during the engram reads, the card thread's major / minor page faults,
                                             // voluntary / forced context switches (getrusage RUSAGE_THREAD)
    void eng_ru_add(int c, const rusage &a, const rusage &b) {
        eng_ru[c][0] += b.ru_majflt - a.ru_majflt;
        eng_ru[c][1] += b.ru_minflt - a.ru_minflt;
        eng_ru[c][2] += b.ru_nvcsw - a.ru_nvcsw;
        eng_ru[c][3] += b.ru_nivcsw - a.ru_nivcsw;
    }
  private:
    std::vector<uint8_t> cand_host; // layer-20 candidate mask of the current step
    bool cand_valid = false;

    static std::string gib(size_t b) {
        char s[32];
        std::snprintf(s, sizeof s, "%.2f", b / 1073741824.0);
        return s;
    }
    // allocmap-1 (OWN_ALLOC_LOG=1): every dalloc's bytes summed per card and source line (alloc_report prints them)
    std::map<std::string, std::pair<size_t, long>> dal_line[TILES]; // key: file tail + line (hpp:1234, mt:567, draft:89)
    size_t dal_all[TILES] = {};
    template <typename T>
    T *dalloc(int t, size_t count, bool zero = true, std::source_location sl = std::source_location::current()) {
        T *p = sycl::malloc_device<T>(count, qs[t]);
        if (!p)
            throw std::runtime_error("device allocation of " + gib(count * sizeof(T)) + " GiB failed on card " +
                                     pci[t]);
        static const bool alog = getenv("OWN_ALLOC_LOG") && atoi(getenv("OWN_ALLOC_LOG")) != 0;
        if (alog) {
            const std::string f = sl.file_name();
            const char *k = f.find("_mt.inc") != std::string::npos ? "mt" : f.find("_draft.inc") != std::string::npos ? "draft" : "hpp";
            auto &e = dal_line[t][std::string(k) + ":" + std::to_string(sl.line())];
            e.first += count * sizeof(T), ++e.second;
            dal_all[t] += count * sizeof(T);
        }
        owned[t].push_back(p);
        if (zero) qs[t].memset(p, 0, count * sizeof(T));
        touch(t, p);
        return p;
    }
    // One launch with p as a direct pointer argument, so the driver makes p's allocation resident on
    // card t. own_run sets DisableIndirectAccess=1: the driver then stops re-registering every
    // allocation on each launch of a kernel its compiler marks "indirect" (any data-dependent
    // address, a pointer in a by-value struct, a program-scope table). That bookkeeping ran under a
    // lock shared by all cards' host threads (six threads: ~52 -> ~60 tok/s without it). Every
    // allocation the engine owns or opens (dalloc, the error words, the peers' arenas) passes
    // through here once, so none depends on some later kernel taking it as a direct argument.
    int touch_zero = 0;
    void touch(int t, void *p) {
        uint8_t *b = (uint8_t *)p;
        const int z = touch_zero; // 0 at run time; the device compiler cannot drop the argument
        qs[t].single_task([=] {
            if (z) b[0] = 0;
        });
    }

    struct Scratch {
        act_t *x, *xn;               // sublayer input, normalized
        act_t *qa, *qn, *q;          // q LoRA
        act_t *kv, *kvn;             // latent kv row
        act_t *qi, *wv;              // indexer query / head weights
        float *score;
        int64_t *lens;
        float *router;                  // f32 router logits
        uint32_t *ids;
        float *prob;
        act_t *expg, *expu, *act, *expd;
        act_t *shg, *shu, *sha, *shd;
        float *of;                      // attention output, f32
        float *attn_w;                  // [heads][640] attention scores -> weights
        act_t *obuf, *oa, *ob;       // bf16 attn out, o_a out, sublayer output
        act_t *cw, *scg, *latent, *kk;
        float *kv_state, *score_state;  // [4 sources][2 slots][hd]
        float *pre_a, *post_a, *comb_a, *pre_f, *post_f, *comb_f, *cur_pre;
        double *d25;                    // hc_mix: (24 dots + sum of squares) x HC_SEG segments
        float *rs, *rsb;                // router scores, scores + bias
        float *warm;                    // keep-warm scribble buffer
        int32_t *idxs_cat, *widx;
        act_t *old, *eng_rows, *kvbuf;
        uint8_t *cand;                  // dev_index: layer-20 candidate mask of the current step
        int32_t *blist = nullptr;       // OWN_IDX_CAND: [0] = flagged layer-20 blocks, [1 + i] = the blocks in order
        uint32_t *tkm_k = nullptr;      // topk-m (OWN_TOPK_M): the first launch's candidates, order keys ...
        int32_t *tkm_i = nullptr;       // ... and positions (tkm_cap each)
        size_t tkm_cap = 0;
        float *score2 = nullptr;        // OWN_IDX_CAND=2: the full score for the comparison
        int32_t *list2 = nullptr;       // OWN_IDX_CAND=2: the full select's list
    };
    Scratch sc[TILES] = {};

    void scratch_alloc(int t) {
        auto &s = sc[t];
        auto md = [&](size_t n) { return dalloc<act_t>(t, n); };
        auto mf = [&](size_t n) { return dalloc<float>(t, n); };
        s.x = md(g.h); s.xn = md(g.h);
        s.qa = md(g.qrank); s.qn = md(g.qrank);
        s.q = md((size_t)g.qh * g.hd);
        s.kv = md(g.hd); s.kvn = md(g.hd);
        s.qi = md(32 * 128); s.wv = md(32);
        s.score = mf((size_t)max_seq + 64);
        s.lens = dalloc<int64_t>(t, 1);
        s.router = mf(g.experts);
        s.ids = dalloc<uint32_t>(t, 6);
        s.prob = mf(6);
        s.expg = md((size_t)6 * g.mid); s.expu = md((size_t)6 * g.mid);
        s.act = md((size_t)6 * g.mid); s.expd = md((size_t)6 * g.h);
        s.shg = md(g.mid); s.shu = md(g.mid); s.sha = md(g.mid); s.shd = md(g.h);
        s.of = mf((size_t)g.qh * g.hd);
        s.attn_w = mf((size_t)g.qh * 640);
        s.obuf = md((size_t)g.qh * g.hd);
        s.oa = md(g.ototal); s.ob = md(g.h);
        s.cw = md(g.hd); s.scg = md(g.hd); s.latent = md(g.hd); s.kk = md(128);
        s.kv_state = mf((size_t)4 * 2 * g.hd); s.score_state = mf((size_t)4 * 2 * g.hd);
        s.pre_a = mf(4); s.post_a = mf(4); s.comb_a = mf(16);
        s.pre_f = mf(4); s.post_f = mf(4); s.comb_f = mf(16);
        s.d25 = dalloc<double>(t, 25 * HC_SEG); s.cur_pre = mf(4);
        s.rs = mf(g.experts); s.rsb = mf(g.experts);
        s.warm = mf(1024);
        s.idxs_cat = dalloc<int32_t>(t, 640); s.widx = dalloc<int32_t>(t, 128);
        s.old = md((size_t)4 * g.h);
        s.eng_rows = md((size_t)24 * g.engram_dim); s.kvbuf = md((size_t)5 * g.h);
        s.cand = dalloc<uint8_t>(t, (size_t)max_seq + 64);
        if (o.idx_cand) s.blist = dalloc<int32_t>(t, 2048 + 64);
        if (o.topk_m) { // topk-m: G k candidates, rows (C 16: 16,384 positions per group, k 512) or blocks (C 8, k 2048)
            const size_t nr = (size_t)max_seq + 64, nb = (nr + 7) / 8;
            s.tkm_cap = std::max((nr + 16383) / 16384 * 512, (nb + 8191) / 8192 * 2048) + 64;
            s.tkm_k = dalloc<uint32_t>(t, s.tkm_cap);
            s.tkm_i = dalloc<int32_t>(t, s.tkm_cap);
        }
        if (o.idx_cand == 2) { s.score2 = mf((size_t)max_seq + 64); s.list2 = dalloc<int32_t>(t, 512); }
    }

    const WeightTab::E &we(const std::string &n) const { return W->at(n); }
    size_t wrb(const WeightTab::E &e) const { return W->row_bytes(e); }
    template <typename T = uint8_t> const T *wp(int t, const std::string &n) const {
        auto it = wgt[t].find(n);
        if (it == wgt[t].end()) throw std::invalid_argument("weight not uploaded " + n);
        return (const T *)it->second.p;
    }

    // ---- launch helpers -----------------------------------------------------
    // arm_xtail(exchange) before the producer's launch, end_xtail() after it: with xtail the producer's launch
    // (launch / launch_rows without local memory) ends with the exchange (ops41sycl::xchg_tail); otherwise, or
    // when no such launch took it, end_xtail() runs it as its own launch after the producer
    struct XTail {
        bool on = false;      // the next launch takes the exchange
        bool pending = false; // armed and not yet run
        unsigned off = 0, stride = 0, nslot = 0, r0 = 0, r1 = 0;
        int part = -1;
    };
    XTail xt[TILES];
    // pace-1 (OWN_MT_PACE): the card's compute units (the persistent launches' sub-group count), read once
    unsigned pace_cu_[TILES] = {};
    unsigned pace_cu(int c) {
        if (!pace_cu_[c]) pace_cu_[c] = qs[c].get_device().get_info<sycl::info::device::max_compute_units>();
        return pace_cu_[c];
    }
    uint32_t *xcnt[TILES] = {};
    uint32_t *x2cnt[TILES] = {}; // OWN_XPUSH2: XchgQ's counters (words 0 and 16; every launch leaves them 0)
    uint32_t *xlcnt[TILES] = {}; // OWN_XLL: the exchange's work-groups whose units are out (device counter, zeroed)
    size_t xlb = 0;              // OWN_XLL: the outboxes' start in the arena (floats; the same on every card)
    // OWN_XLL: the outbox of the region at arena offset off: a 17/16 margin over the units' own growth (W / D words
    // per row word), so outboxes of disjoint regions never meet (xll_fit checks it per exchange)
    size_t xll_ob(size_t off) const {
        const size_t W = o.xll / 4, D = W - 1;
        return xlb + (off * W * 17 + 256 * D - 1) / (256 * D) * 16;
    }
    // OWN_ATT_T one launch (SparseOutF): per card, the score tiles finished (device counter, zeroed at start) and
    // the count the next launch's output work-groups wait for (every earlier launch's tiles + its own; the card's
    // launches run in order on its queue)
    uint32_t *attc[TILES] = {};
    uint32_t attseq[TILES] = {};
    void arm_xtail(int c, unsigned off, unsigned stride, unsigned nslot, unsigned r0, unsigned r1, int part) {
        xt[c] = {o.xtail && !use_pull(part, nslot), true, off, stride, nslot, r0, r1, part};
    }
#ifndef OWN41_ACT_BF16
    void end_xtail(int c) {
        const XTail t = xt[c];
        xt[c].on = xt[c].pending = false;
        if (t.pending) xchg(c, t.off, t.stride, t.nslot, t.r0, t.r1, 0, 0, t.part);
        xl2n[c] = 0; // (an exchange that ran inside its producer: no prefetch)
    }
#endif
    template <bool SG32, typename K, typename... A> void launch_xt(int c, sycl::nd_range<1> nr, K k, A... args) {
        const XTail t = xt[c];
        xt[c].on = xt[c].pending = false;
        float *P[6] = {};
        for (int d = 0; d < o.tp; ++d) P[d] = (float *)xpeer[c][d];
        float *p0 = P[0], *p1 = P[1], *p2 = P[2], *p3 = P[3], *p4 = P[4], *p5 = P[5];
        const uint32_t seq = ++xseq[c];
        const ops41sycl::XchgP x{o.tp, c, t.off, t.stride, t.nslot, t.r0, t.r1, seq, XSPIN, 0};
        uint32_t *cnt = xcnt[c], *err = xerr[c];
        auto e = qs[c].submit([&](sycl::handler &hh) {
            if constexpr (SG32)
                hh.parallel_for(nr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    k(it, args...);
                    ops41sycl::xchg_tail(it, x, cnt, p0, p1, p2, p3, p4, p5, err);
                });
            else
                hh.parallel_for(nr, [=](sycl::nd_item<1> it) {
                    k(it, args...);
                    ops41sycl::xchg_tail(it, x, cnt, p0, p1, p2, p3, p4, p5, err);
                });
        });
        kev(c, kname<K>(), e);
    }
    template <typename K, typename... A>
    void launch(int tile, size_t nwork, size_t lwork, K k, A... args) {
        size_t n = (nwork + lwork - 1) / lwork * lwork; // B70 rejects non-uniform groups
        if (xt[tile].on) return launch_xt<false>(tile, sycl::nd_range<1>(n, lwork), k, args...);
        auto e = qs[tile].submit([&](sycl::handler &hh) {
            hh.parallel_for(sycl::nd_range<1>(n, lwork), [=](sycl::nd_item<1> it) { k(it, args...); });
        });
        kev(tile, kname<K>(), e);
    }
    // kernels built on 32-lane sub-group reductions: one work-group == one sub-group
    template <typename K, typename... A> void launch_sg(int tile, size_t groups, K k, A... args) {
        auto e = qs[tile].submit([&](sycl::handler &hh) {
            hh.parallel_for(sycl::nd_range<1>(groups * 32, 32),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] { k(it, args...); });
        });
        kev(tile, kname<K>(), e);
    }
    // launch_sg plus work-groups that prefetch [p, p + bytes) into the card's cache (WithPf); plain launch_sg
    // when there is nothing to prefetch
    struct Pf {
        const void *p = nullptr;
        size_t bytes = 0;
    };
    // (ra, rb: only the packed rows [ra, rb); rb == 0: the whole matrix)
    Pf pf_of(int tile, const std::string &wn, unsigned ra = 0, unsigned rb = 0) {
        if (!o.pf) return {};
        const auto &dp = wgt[tile].at(wn);
        if (!rb || !dp.packed) return {dp.p, dp.bytes};
        const size_t prb = pk41::packed_row_bytes(we(wn).type, (size_t)we(wn).cols);
        return {(const uint8_t *)dp.p + (size_t)ra * prb, (size_t)(rb - ra) * prb};
    }
    // OWN_XL2: rows armed for the next exchange of card c (xl2_arm before it; xchg() launches the prefetch)
    sycl::event qlast[TILES];
    // ---- OWN_PX (px-1): the exchange queue xqs[c]. While px_q[c] (backend_sycl_v41_mt.inc px_layers) every exchange
    // launch of card c goes to xqs[c] (xchg's pulls, xchg_pull2, pair_x), each after everything queued on qs[c] so far
    // (a barrier event of qs[c]); qs[c] waits for one only by a barrier on its event (px_wait) before its consumer.
    // One in-order queue holds all of a card's exchanges, in the host's order: the flags are published in number order
    // as before. No exchange kernel, flag or number changes; no compute launch waits inside a kernel.
    bool px_q[TILES] = {};
    sycl::event px_last[TILES];  // the last launch queued on xqs[c]
    unsigned px_g[TILES] = {};   // register mode of the next pull on xqs[c] (128 / 256; 0: as OWN_XPULL_GRF)
    unsigned px_n[TILES] = {};   // work-groups of the next pull on xqs[c] (0: xchg's count)
    int px_pend[TILES] = {};     // OWN_PX_MOVE bit 1: the pull queued before the routed gate / up (2 * site + half + 1)
    unsigned px_pend_g[TILES] = {}; // ... in this register mode
    long px_xn[TILES] = {};      // launches queued on xqs[c]
    static inline thread_local int px_tok = 0; // OWN_PX: the running half's first token in the block (its card thread;
                                               // 0 outside a half): the block's per-token views and regions move by it
    template <typename F> sycl::event px_submit(int c, F &&f) {
        const sycl::event dep = qs[c].ext_oneapi_submit_barrier();
        sycl::event e = xqs[c].submit([&](sycl::handler &hh) {
            hh.depends_on(dep);
            f(hh);
        });
        px_last[c] = e;
        ++px_xn[c];
        if (tl_on[c]) tl_xq[c] = (int16_t)(px_g[c] ? px_g[c] : 1); // OWN_TIMELINE: on xqs[c] (its mode; 1: default)
        return e;
    }
    void px_wait(int c, const sycl::event &e) { (void)qs[c].ext_oneapi_submit_barrier({e}); }
    // a pull (XchgPull, xchg's form) on xqs[c] in px_g[c]'s register mode with px_n[c] work-groups (mode 1: one)
    uint32_t px_pull(int c, const ops41sycl::XchgPull &x, size_t nwg, int mode, float *const *P) {
        if (mode != 1 && px_n[c]) nwg = px_n[c];
        const unsigned gr = px_g[c] ? px_g[c] : o.xpull_grf == 128 ? 128u : 256u;
        const sycl::nd_range<1> xr(nwg * 256, 256);
        float *p0 = P[0], *p1 = P[1], *p2 = P[2], *p3 = P[3], *p4 = P[4], *p5 = P[5];
        uint32_t *err = xerr[c];
        const sycl::event e = px_submit(c, [&](sycl::handler &hh) {
            if (gr == 256) hh.parallel_for(xr, XPullK256{x, p0, p1, p2, p3, p4, p5, err});
            else hh.parallel_for(xr, XPullK128{x, p0, p1, p2, p3, p4, p5, err});
        });
        kev(c, kname<ops41sycl::XchgPull>(), e);
        px_note(c, x.seq, 0, mode);
        return x.seq;
    }
    std::vector<uint64_t> px_log[TILES]; // OWN_PX_CHECK: (number << 8 | kind << 2 | mode) of every launch on xqs[c]
    void px_note(int c, uint32_t seq, int kind, int mode) { // kind: 0 XchgPull, 1 XchgPull2, 2 XchgPair, 3 bcs push
        if (o.px_check) px_log[c].push_back((uint64_t)seq << 8 | (uint64_t)kind << 2 | (uint64_t)mode);
    }
    // ---- bcs-1 (OWN_PX_BCS; /home/steve/dsv41-work/bcs/README.md): the halves' exchanges as copy-engine pushes ----
    // Per card: bcs_cl, an in-order immediate command list on the copy-only queue group (the copy engine); bcs_ql, qs[c]'s
    // own native immediate list (the SYCL in-order queue's; own events are signalled on it in queue order); bcs_rl, a
    // compute-engine list used only to unblock a stuck copy list at the end (bcs_drain); BNE own events reused round
    // robin; bcs_tbl[i] = i (the copy engine fills only 1-byte patterns, so a push number is copied from this table).
    // Push numbers bseq[c] count the pushes (the same on every card: every card pushes at the same host-order places);
    // they restart at 1 when the table would run out, at a block start with every card idle (bcs_block_start).
    // The copy flags: arena words xbf + 16 d (sender d), one 64-byte line each, written only by d's copy engine.
    static constexpr int BNE = 64;
    static constexpr uint32_t BTBL = 1u << 20;
    ze_command_list_handle_t bcs_cl[TILES] = {}, bcs_ql[TILES] = {}, bcs_rl[TILES] = {};
    ze_event_pool_handle_t bcs_pool[TILES] = {};
    ze_event_handle_t bcs_ev[TILES][BNE] = {};
    unsigned bcs_ei[TILES] = {};
    uint32_t *bcs_tbl[TILES] = {};
    uint32_t bseq[TILES] = {};
    long bcs_pushes[TILES] = {};
    size_t xbf = 0; // arena word of the copy flags (OWN_PX_BCS)
    static void zcheck(ze_result_t r, const char *what) {
        if (r != ZE_RESULT_SUCCESS) {
            char b[96];
            std::snprintf(b, sizeof b, "OWN_PX_BCS: %s failed (0x%x)", what, (unsigned)r);
            throw std::runtime_error(b);
        }
    }
    void bcs_setup() {
#ifdef OWN41_ACT_BF16
        throw std::runtime_error("OWN_PX_BCS: written for F32 activations (the pushes copy 4-byte elements)");
#endif
        for (int c = 0; c < o.tp; ++c) {
            auto zx = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctxs[c]);
            auto zd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[c]);
            uint32_t ng = 0;
            zcheck(zeDeviceGetCommandQueueGroupProperties(zd, &ng, nullptr), "queue groups");
            std::vector<ze_command_queue_group_properties_t> gp(ng);
            for (auto &x : gp) x = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES};
            zcheck(zeDeviceGetCommandQueueGroupProperties(zd, &ng, gp.data()), "queue groups");
            int co = -1, cc = -1;
            for (uint32_t i = 0; i < ng; ++i) {
                const bool comp = gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE,
                           cp = gp[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY;
                if (cp && !comp && co < 0) co = (int)i;
                if (comp && cc < 0) cc = (int)i;
            }
            if (co < 0 || cc < 0) throw std::runtime_error("OWN_PX_BCS: card " + pci[c] + " has no copy-only queue group");
            ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, nullptr, (uint32_t)co, 0, ZE_COMMAND_QUEUE_FLAG_IN_ORDER,
                                          ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
            zcheck(zeCommandListCreateImmediate(zx, zd, &qd, &bcs_cl[c]), "copy list");
            ze_command_queue_desc_t rd = qd;
            rd.ordinal = (uint32_t)cc, rd.flags = 0;
            zcheck(zeCommandListCreateImmediate(zx, zd, &rd, &bcs_rl[c]), "rescue list");
            auto nq = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(qs[c]);
            if (!std::holds_alternative<ze_command_list_handle_t>(nq))
                throw std::runtime_error("OWN_PX_BCS: the SYCL queue is not an immediate command list");
            bcs_ql[c] = std::get<ze_command_list_handle_t>(nq);
            ze_event_pool_desc_t pd = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, nullptr, 0, (uint32_t)BNE};
            zcheck(zeEventPoolCreate(zx, &pd, 1, &zd, &bcs_pool[c]), "event pool");
            for (int i = 0; i < BNE; ++i) {
                ze_event_desc_t ed = {ZE_STRUCTURE_TYPE_EVENT_DESC, nullptr, (uint32_t)i, ZE_EVENT_SCOPE_FLAG_DEVICE,
                                      ZE_EVENT_SCOPE_FLAG_DEVICE};
                zcheck(zeEventCreate(bcs_pool[c], &ed, &bcs_ev[c][i]), "event");
            }
            bcs_tbl[c] = dalloc<uint32_t>(c, BTBL);
            uint32_t *tb = bcs_tbl[c];
            qs[c].parallel_for(sycl::range<1>(BTBL), [=](sycl::id<1> i) { tb[i] = (uint32_t)i[0]; });
            if ((uintptr_t)xarena[c] % 64) throw std::runtime_error("OWN_PX_BCS: arena not 64-byte aligned");
            qs[c].wait();
        }
        // every pushed row range starts and ends on a 64-byte line (16 floats): a line of a region is written by one card
        bool ok = xbf % 16 == 0 && g.ototal % 16 == 0 && g.h % 16 == 0 && g.mid % 16 == 0 && (5 * g.h) % 16 == 0;
#ifndef OWN41_ACT_BF16
        for (unsigned v : {xoaM, xobM, xactM, xengM, xdsA, xdsF, xidxM}) ok &= v % 16 == 0; // (xidxM: OWN_IDX_SPLIT, 0 when off)
        ok &= xrtM % 16 == 0 && prt_rs() % 16 == 0 && xqk % 16 == 0; // (OWN_PRT's router region; qkv-1 / OWN_PRT bit 2's xqk)
        ok &= (50u * (unsigned)HC_SEG) % 16 == 0;
#endif
        for (int d = 0; d < o.tp; ++d) {
            ok &= td0[d] % 16 == 0 && td1[d] % 16 == 0 && tm0[d] % 16 == 0 && tm1[d] % 16 == 0 && te0[d] % 16 == 0 &&
                  te1[d] % 16 == 0;
            for (const HeadLay &h : hl) ok &= h.oa0[d] % 16 == 0 && h.oa1[d] % 16 == 0;
        }
        if (!ok) throw std::runtime_error("OWN_PX_BCS: an exchange region or row range is not 64-byte aligned");
        std::fprintf(stderr, "OWN_PX_BCS: copy-engine pushes for the halves' exchanges (flags at arena word %zu)\n", xbf);
    }
    // (main thread, every card idle) restart the push numbers before the table runs out: every card's copy flags to 0
    void bcs_block_start() {
        if (bseq[0] + 4096u < BTBL) return;
        for (int c = 0; c < o.tp; ++c) zcheck(zeCommandListHostSynchronize(bcs_cl[c], 5000000000ull), "copy list idle");
        for (int c = 0; c < o.tp; ++c) {
            qs[c].memset(xarena[c] + xbf, 0, 16 * 6 * sizeof(float)).wait();
            bseq[c] = 0;
        }
    }
    // card c's rows [r0, r1) of nslot slots (stride floats apart) at arena offset off, and (r2) its tokens [c0[c], c1[c])
    // of a second region (nslot 1), into every peer's arena at the same offsets on c's copy engine, after everything
    // queued on qs[c] so far (own event signalled in qs's order); then the push number into each peer's copy flag word
    // (after the rows: one in-order list); then the event is reset for its next use. Returns the number.
    template <typename R2> uint32_t bcs_push(int c, unsigned off, unsigned stride, unsigned nslot, unsigned r0, unsigned r1,
                                             const R2 *r2) {
        const uint32_t seq = ++bseq[c];
        if (seq >= BTBL) throw std::runtime_error("OWN_PX_BCS: push numbers past the table");
        ze_event_handle_t ev = bcs_ev[c][bcs_ei[c]++ % BNE];
        ze_command_list_handle_t cl = bcs_cl[c];
        zcheck(zeCommandListAppendSignalEvent(bcs_ql[c], ev), "signal on the queue");
        zcheck(zeCommandListAppendWaitOnEvents(cl, 1, &ev), "copy list wait");
        const uint32_t w = (r1 - r0) * 4, pitch = stride * 4;
        const bool two = r2 && r2->on && r2->c1[c] > r2->c0[c];
        for (int k = 1; k < o.tp; ++k) {
            const int d = (c + k) % o.tp; // (each card starts with a different peer)
            float *P = (float *)xpeer[c][d];
            if (w) {
                if (nslot == 1) {
                    zcheck(zeCommandListAppendMemoryCopy(cl, P + off + r0, xarena[c] + off + r0, w, nullptr, 0, nullptr), "copy");
                } else {
                    const ze_copy_region_t rg = {0, 0, 0, w, nslot, 1};
                    zcheck(zeCommandListAppendMemoryCopyRegion(cl, P + off + r0, &rg, pitch, pitch * nslot, xarena[c] + off + r0,
                                                               &rg, pitch, pitch * nslot, nullptr, 0, nullptr),
                           "region copy");
                }
            }
            if (two)
                zcheck(zeCommandListAppendMemoryCopy(cl, P + r2->off + r2->c0[c], xarena[c] + r2->off + r2->c0[c],
                                                     (size_t)(r2->c1[c] - r2->c0[c]) * 4, nullptr, 0, nullptr),
                       "second region copy");
        }
        for (int k = 1; k < o.tp; ++k) {
            const int d = (c + k) % o.tp;
            zcheck(zeCommandListAppendMemoryCopy(cl, (uint32_t *)xpeer[c][d] + xbf + 16 * c, bcs_tbl[c] + seq, 4, nullptr, 0,
                                                 nullptr),
                   "flag copy");
        }
        zcheck(zeCommandListAppendEventReset(cl, ev), "event reset");
        ++bcs_pushes[c];
        px_note(c, seq, 3, 0);
        return seq;
    }
    // qs[c] waits (one 32-item launch) until every peer's copy flag holds >= seq; the rows are read by the launches after
    void bcs_wait(int c, uint32_t seq) {
        const XWaitBK128 k{ops41sycl::XchgWaitB{o.tp, c, (unsigned)xbf, seq, XSPIN}, xarena[c], xerr[c]};
        auto e = qs[c].parallel_for(sycl::nd_range<1>(32, 32), k);
        kev(c, kname<ops41sycl::XchgWaitB>(), e);
    }
    // every copy list idle (end of the run): a list still busy after 3 s gets every own event signalled and every card
    // poisoned from the rescue lists (each spinning wait stops at once), then 5 s more
    void bcs_drain() {
        bool stuck = false;
        for (int c = 0; c < o.tp; ++c)
            if (bcs_cl[c] && zeCommandListHostSynchronize(bcs_cl[c], 3000000000ull) != ZE_RESULT_SUCCESS) stuck = true;
        if (!stuck) return;
        std::fprintf(stderr, "OWN_PX_BCS: a copy list still busy after 3 s: signalling its events, poisoning every card\n");
        const uint32_t one = 1;
        for (int c = 0; c < o.tp; ++c) {
            if (!bcs_rl[c]) continue;
            zeCommandListAppendMemoryFill(bcs_rl[c], (uint32_t *)xarena[c] + 96, &one, 4, 4, nullptr, 0, nullptr);
            for (int i = 0; i < BNE; ++i) zeCommandListAppendSignalEvent(bcs_rl[c], bcs_ev[c][i]);
        }
        for (int c = 0; c < o.tp; ++c) {
            if (bcs_rl[c]) zeCommandListHostSynchronize(bcs_rl[c], 5000000000ull);
            if (bcs_cl[c] && zeCommandListHostSynchronize(bcs_cl[c], 5000000000ull) != ZE_RESULT_SUCCESS)
                std::fprintf(stderr, "OWN_PX_BCS: card %d's copy list STILL busy\n", c);
        }
    }
    Pf xl2p[TILES][3];
    int xl2n[TILES] = {};
    void xl2_arm(int c, unsigned bit, const std::string &wn, unsigned ra = 0, unsigned rb = 0) {
        if (!(o.xl2 & bit) || xl2n[c] >= 3) return;
        const auto it = wgt[c].find(wn);
        if (it == wgt[c].end() || !it->second.p) return;
        const auto &dp = it->second;
        if (!rb || !dp.packed) xl2p[c][xl2n[c]++] = {dp.p, dp.bytes};
        else {
            const size_t prb = pk41::packed_row_bytes(we(wn).type, (size_t)we(wn).cols);
            xl2p[c][xl2n[c]++] = {(const uint8_t *)dp.p + (size_t)ra * prb, (size_t)(rb - ra) * prb};
        }
    }
    void xl2_fire(int c) {
        const int n = xl2n[c];
        xl2n[c] = 0;
        const uint8_t *a[3] = {};
        unsigned l[3] = {};
        size_t left = o.xl2_bytes;
        for (int i = 0; i < n && left; ++i) {
            const size_t b = std::min(xl2p[c][i].bytes, left);
            left -= b;
            const uintptr_t a0 = (uintptr_t)xl2p[c][i].p & ~(uintptr_t)63;
            a[i] = (const uint8_t *)a0;
            l[i] = (unsigned)(((uintptr_t)xl2p[c][i].p + b - a0 + 63) / 64);
        }
        if (!l[0] && !l[1] && !l[2]) return;
        const L2PfK128 k{a[0], a[1], a[2], l[0], l[1], l[2]};
        const sycl::event dep = qlast[c];
        const sycl::nd_range<1> nr((size_t)o.xl2_wg * 256, 256);
        pfq[c].submit([&](sycl::handler &hh) {
            hh.depends_on(dep);
            hh.parallel_for(nr, k);
        });
    }
    template <typename K, typename... A> void launch_sg_pf(int tile, size_t groups, Pf pf, K k, A... args) {
        if (!pf.p || !pf.bytes) return launch_sg(tile, groups, k, args...);
        const uintptr_t a = (uintptr_t)pf.p & ~(uintptr_t)63;
        const unsigned lines = (unsigned)(((uintptr_t)pf.p + pf.bytes - a + 63) / 64);
        const size_t npg = std::min<size_t>(1024, (lines + 127) / 128);
        launch_sg(tile, groups + npg, ops41sycl::WithPf<K>{k, (unsigned)groups, (const uint8_t *)a, lines}, args...);
    }
    // work-groups of `wg` items (32-lane sub-groups), SLM 32-bit words of local memory each
    template <size_t SLM, typename K, typename... A> void launch_wgl(int tile, size_t groups, size_t wg, K k, A... args) {
        auto e = qs[tile].submit([&](sycl::handler &hh) {
            sycl::local_accessor<uint32_t, 1> lt(SLM, hh);
            hh.parallel_for(sycl::nd_range<1>(groups * wg, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                k(it, args..., &lt[0]);
            });
        });
        kev(tile, kname<K>(), e);
    }
    // one work-group of `items` (a multiple of 32), 32-lane sub-groups, no local memory
    template <typename K, typename... A> void launch_wg(int tile, size_t items, K k, A... args) {
        auto e = qs[tile].submit([&](sycl::handler &hh) {
            hh.parallel_for(sycl::nd_range<1>(items, items),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] { k(it, args...); });
        });
        kev(tile, kname<K>(), e);
    }
    // one work-group of `items` (a multiple of 32) with SLM floats of local
    // memory passed as the last argument
    // (topk-m) groups work-groups of wg items, SLM floats of local memory each
    template <size_t SLM, typename K, typename... A> void launch_local_g(int tile, size_t groups, size_t wg, K k, A... args) {
        auto e = qs[tile].submit([&](sycl::handler &hh) {
            sycl::local_accessor<float, 1> lt(SLM, hh);
            hh.parallel_for(sycl::nd_range<1>(groups * wg, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                k(it, args..., &lt[0]);
            });
        });
        kev(tile, kname<K>(), e);
    }
    template <size_t SLM, typename K, typename... A> void launch_local(int tile, size_t items, K k, A... args) {
        auto e = qs[tile].submit([&](sycl::handler &hh) {
            sycl::local_accessor<float, 1> lt(SLM, hh);
            hh.parallel_for(sycl::nd_range<1>(items, items), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                k(it, args..., &lt[0]);
            });
        });
        kev(tile, kname<K>(), e);
    }
    // rux-1: a packed-row kernel with a local table whose register mode is pinned (K::GRF = 128 or 256; the
    // row-tiled routed forms, ops41sycl::RoutedUT) instead of the build's automatic choice. Same launch as the
    // lambda below; the arguments are this functor's own fields (direct kernel arguments).
    template <typename K> static constexpr unsigned pinned_grf() {
        if constexpr (requires { K::GRF; }) return K::GRF;
        else return 0;
    }
    template <unsigned G, typename K, typename... A> struct RowsGrfK {
        K k;
        std::tuple<A...> a;
        sycl::local_accessor<float, 1> lt;
        void operator()(sycl::nd_item<1> it) const {
            std::apply([&](auto... v) { k(it, v..., &lt[0]); }, a);
        }
        auto get(sycl::ext::oneapi::experimental::properties_tag) const {
            return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<G>,
                                                               sycl::ext::oneapi::experimental::sub_group_size<32>};
        }
    };
    // packed-row kernels: 16 sub-groups (rows) per work-group, optional local
    // table; max_wg > 0 caps the work-groups (the routed kernels loop over rows)
    template <size_t SLM, size_t WG = 512, typename K, typename... A>
    void launch_rows(int tile, size_t rows, size_t max_wg, K k, A... args) {
        constexpr size_t PER = WG / 32;
        size_t nwg = (rows + PER - 1) / PER;
        if (max_wg && nwg > max_wg) nwg = max_wg;
        const size_t n = nwg * WG;
        if constexpr (SLM == 0)
            if (xt[tile].on) return launch_xt<true>(tile, sycl::nd_range<1>(n, WG), k, args...);
        auto e = qs[tile].submit([&](sycl::handler &hh) {
            if constexpr (SLM > 0 && pinned_grf<K>() != 0) {
                sycl::local_accessor<float, 1> lt(SLM, hh);
                hh.parallel_for(sycl::nd_range<1>(n, WG), RowsGrfK<pinned_grf<K>(), K, A...>{k, {args...}, lt});
            } else if constexpr (SLM > 0) {
                sycl::local_accessor<float, 1> lt(SLM, hh);
                hh.parallel_for(sycl::nd_range<1>(n, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    k(it, args..., &lt[0]);
                });
            } else {
                hh.parallel_for(sycl::nd_range<1>(n, WG),
                                [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] { k(it, args...); });
            }
        });
        kev(tile, kname<K>(), e);
    }
#ifndef OWN41_ACT_BF16
    // dense Q8_0 over packed rows; xn > 0 = grouped (row r reads x + (r / xn) * cols)
    void gemv_q8p(int tile, const WeightTab::E &e, const void *w, const act_t *x, act_t *y, unsigned rows,
                  unsigned xn, unsigned cols) {
        switch (cols) {
#define X(COLS) \
    case COLS: launch_rows<0>(tile, rows, 0, ops41sycl::GemvQ8P<COLS / 32, Act>{rows, xn}, (const uint8_t *)w, x, y); break;
            X(1280) X(2304) X(4096) X(5120) X(8192)
#undef X
        default: throw std::runtime_error("no packed Q8_0 kernel for cols " + std::to_string(cols));
        }
        (void)e;
    }
    // any packed dense format (pk41::packable); xn as gemv_q8p
    void gemv_kp(int tile, const WeightTab::E &e, const void *w, const act_t *x, act_t *y, unsigned rows, unsigned xn,
                 unsigned cols, const std::string &wn) {
        const auto *wb = (const uint8_t *)w;
        // OWN_MT_SW & 2 (opt-in): the 16-head cards' one-token output-a rows (2,048 x 4,096, two groups) in a
        // 128-register pace launch (ops41sycl::pace1_rows; bit for bit GemvQ8P / GemvQ6KP's rows)
        if constexpr (std::is_same_v<act_t, float>)
            if ((ops41sycl::g_pace_sw & 2u) && cols == 4096 && rows == 2048 && !dr_step && !xt[tile].on) {
                auto f = [&](const auto &k, size_t nwg) {
                    using K = std::decay_t<decltype(k)>;
                    auto ev = qs[tile].parallel_for(sycl::nd_range<1>(nwg * 512, 512), k);
                    kev(tile, kname<K>(), ev);
                };
                if (e.type == iq3::Type::Q8_0 &&
                    ops41sycl::pace1_rows(ops41sycl::GemvQ8P<128, Act>{rows, xn}, wb, x, y, ops41sycl::NoRows{}, pace_cu(tile), f))
                    return;
                if (e.type == iq3::Type::Q6_K &&
                    ops41sycl::pace1_rows(ops41sycl::GemvQ6KP<16, Act>{rows, xn}, wb, x, y, ops41sycl::NoRows{}, pace_cu(tile), f))
                    return;
            }
#define X(KERN, NB)                                                                                        \
    if (cols == NB * 256) {                                                                                \
        launch_rows<0>(tile, rows, 0, ops41sycl::KERN<NB, Act>{rows, xn}, wb, x, y);                       \
        return;                                                                                            \
    }
        if (e.type == iq3::Type::Q8_0) return gemv_q8p(tile, e, w, x, y, rows, xn, cols);
        if (e.type == iq3::Type::Q6_K) { X(GemvQ6KP, 5) X(GemvQ6KP, 16) X(GemvQ6KP, 20) X(GemvQ6KP, 24) X(GemvQ6KP, 32) }
        if (e.type == iq3::Type::Q5_K) { X(GemvQ5KP, 9) X(GemvQ5KP, 20) }
        if (e.type == iq3::Type::F32 && cols == 5120 && !xn) {
            launch_rows<0>(tile, rows, 0, ops41sycl::GemvH16P<160, Act>{rows}, wb, x, y);
            return;
        }
#undef X
        throw std::runtime_error("packed dense kernel missing: " + wn);
    }
    // gemv_kp plus the extra rows EX (sub-group rows, see HcDotsRows) in the same launch; the extra rows
    // come first so a long one starts at once. Every row runs the same per-row code as alone.
    template <typename DK, typename EX>
    void launch_dense_ex(int tile, DK dk, const uint8_t *w, const act_t *x, act_t *y, EX ex) {
        // OWN_MT_SW & 2 (opt-in): the 16-head cards' one-token q_b rows with their riders in a 128-register pace
        // launch (ops41sycl::pace1_rows; bit for bit DK's rows). Not in the draft's steps, not with an exchange tail.
        if constexpr (std::is_same_v<act_t, float>)
            if ((ops41sycl::g_pace_sw & 2u) && !dr_step && !xt[tile].on &&
                ops41sycl::pace1_rows(dk, w, x, y, ex, pace_cu(tile), [&](const auto &k, size_t nwg) {
                    using K = std::decay_t<decltype(k)>;
                    auto e = qs[tile].parallel_for(sycl::nd_range<1>(nwg * 512, 512), k);
                    kev(tile, kname<K>(), e);
                }))
                return;
        using R = ops41sycl::RowsPair<EX, ops41sycl::DenseRows<DK>>;
        launch_rows<0>(tile, ex.n() + dk.rows, 0, ops41sycl::RowsP<R>{R{ex, ops41sycl::DenseRows<DK>{dk, w, x, y}}});
    }
    template <typename EX>
    void gemv_kp_ex(int tile, const WeightTab::E &e, const void *w, const act_t *x, act_t *y, unsigned rows,
                    unsigned xn, unsigned cols, const std::string &wn, EX ex) {
        const auto *wb = (const uint8_t *)w;
#define X(KERN, NB)                                                                                        \
    if (cols == NB * 256) return launch_dense_ex(tile, ops41sycl::KERN<NB, Act>{rows, xn}, wb, x, y, ex);
#define XQ(COLS)                                                                                           \
    if (cols == COLS) return launch_dense_ex(tile, ops41sycl::GemvQ8P<COLS / 32, Act>{rows, xn}, wb, x, y, ex);
        if (e.type == iq3::Type::Q8_0) { XQ(1280) XQ(2304) XQ(4096) XQ(5120) XQ(8192) }
        if (e.type == iq3::Type::Q6_K) { X(GemvQ6KP, 5) X(GemvQ6KP, 16) X(GemvQ6KP, 20) X(GemvQ6KP, 24) X(GemvQ6KP, 32) }
        if (e.type == iq3::Type::Q5_K) { X(GemvQ5KP, 9) X(GemvQ5KP, 20) }
        if (e.type == iq3::Type::F32 && cols == 5120 && !xn)
            return launch_dense_ex(tile, ops41sycl::GemvH16P<160, Act>{rows}, wb, x, y, ex);
#undef XQ
#undef X
        throw std::runtime_error("packed dense kernel missing: " + wn);
    }
    // gemv() / gemv_part() with extra rows (packed weights, or the F32 router rows)
    template <typename EX> void gemv_ex(int tile, const std::string &wn, const act_t *x, act_t *y, EX ex) {
        const auto &e = we(wn);
        const auto &dp = wgt[tile].at(wn);
        if (dp.packed) return gemv_kp_ex(tile, e, dp.p, x, y, (unsigned)e.rows, 0, (unsigned)e.cols, wn, ex);
        if (o.packed && e.type == iq3::Type::F32 && e.cols == 5120)
            return launch_dense_ex(tile, ops41sycl::GemvF32P<160, Act>{(unsigned)e.rows}, (const uint8_t *)dp.p, x, y, ex);
        throw std::runtime_error("no fused-row kernel for " + wn);
    }
    template <typename EX>
    void gemv_part_ex(int t, const std::string &wn, const act_t *x, act_t *y, EX ex, unsigned ra = 0, unsigned rb = 0) {
        const auto &e = we(wn);
        const auto &dp = wgt[t].at(wn);
        if (!dp.packed) throw std::runtime_error("tensor-parallel slice needs packed rows: " + wn);
        if (!rb) rb = dp.nrows;
        if (ra >= rb || rb > dp.nrows) throw std::runtime_error("gemv_part_ex rows: " + wn);
        const uint8_t *w = (const uint8_t *)dp.p + (size_t)ra * pk41::packed_row_bytes(e.type, (size_t)e.cols);
        gemv_kp_ex(t, e, w, x, y, rb - ra, 0, (unsigned)e.cols, wn, ex);
    }
    // stream mix riding in later launches (see HcDotsRows); false: the mix runs as its own two launches
    bool hc_rides(int t, const std::string &prefix) const {
        return o.hc_ride && o.small_fast && !o.hc_legacy && g.h == 5120 && HC_SEG == 8 && al16(streams[t]) &&
               al16(wp<float>(t, prefix + "fn.weight"));
    }
    // two packed matrices of one format, 5120 wide, reading the same x (query-a and key/value), plus the
    // extra rows EX, in one launch; false (nothing launched) for any other shape
    template <typename EX>
    bool gemv_pair_ex(int t, const std::string &wa, act_t *ya, const std::string &wb, act_t *yb, const act_t *x, EX ex) {
        const auto &ea = we(wa), &eb = we(wb);
        const auto &da = wgt[t].at(wa), &db = wgt[t].at(wb);
        if (!da.packed || !db.packed || ea.type != eb.type || ea.cols != 5120 || eb.cols != 5120) return false;
        auto go = [&](auto dka, auto dkb) {
            using DK = decltype(dka);
            using D = ops41sycl::DenseRows<DK>;
            using R = ops41sycl::RowsPair<EX, ops41sycl::RowsPair<D, D>>;
            const R r{ex, {D{dka, (const uint8_t *)da.p, x, ya}, D{dkb, (const uint8_t *)db.p, x, yb}}};
            launch_rows<0>(t, r.n(), 0, ops41sycl::RowsP<R>{r});
        };
        if (ea.type == iq3::Type::Q8_0)
            go(ops41sycl::GemvQ8P<160, Act>{da.nrows, 0}, ops41sycl::GemvQ8P<160, Act>{db.nrows, 0});
        else if (ea.type == iq3::Type::Q6_K)
            go(ops41sycl::GemvQ6KP<20, Act>{da.nrows, 0}, ops41sycl::GemvQ6KP<20, Act>{db.nrows, 0});
        else if (ea.type == iq3::Type::Q5_K)
            go(ops41sycl::GemvQ5KP<20, Act>{da.nrows, 0}, ops41sycl::GemvQ5KP<20, Act>{db.nrows, 0});
        else
            return false;
        return true;
    }
    // qkv-1 (OWN_QKV_SPLIT): whether this step's q_a + kv rows are split by card (bit 2 one-token steps, bit 4 blocks
    // of 2-6 tokens, bit 8 larger blocks up to the arena's qk_slots; the same answer on every card: options, shapes
    // and uploads only)
    bool qkv_on(int c, const std::string &p, unsigned mt) const {
        if (!o.qkv_split || o.tp < 2 || !xqk || !mt || mt > qk_slots) return false;
        if (!(o.qkv_split & (mt == 1 ? 2u : mt <= 6 ? 4u : 8u))) return false;
        const auto &ea = we(p + "attn_q_a.weight"), &eb = we(p + "attn_kv.weight");
        const auto &da = wgt[c].at(p + "attn_q_a.weight"), &db = wgt[c].at(p + "attn_kv.weight");
        return da.packed && db.packed && ea.type == eb.type && ea.cols == 5120 && eb.cols == 5120 &&
               da.nrows == (unsigned)g.qrank && db.nrows == (unsigned)g.hd &&
               (ea.type == iq3::Type::Q8_0 || ea.type == iq3::Type::Q6_K);
    }
    // this card's rows of the 1,792 as (q_a rows [a0, a1), kv rows [b0, b1)): the matrices' row ranges inside its share
    void qkv_rows(int c, unsigned &a0, unsigned &a1, unsigned &b0, unsigned &b1) const {
        const unsigned R = (unsigned)g.qrank;
        a0 = std::min(qkr0[c], R), a1 = std::min(qkr1[c], R);
        b0 = std::max(qkr0[c], R) - R, b1 = std::max(qkr1[c], R) - R;
    }
    template <size_t WG, typename K> void qkv_launch(int c, size_t rows, const K &k) { launch_rows<0, WG>(c, rows, 0, k); }
    template <typename K> void qkv_launch_wg(int c, size_t rows, const K &k) {
        if (o.qkv_wg == 128) qkv_launch<128>(c, rows, k);
        else qkv_launch<512>(c, rows, k);
    }
#ifndef OWN41_ACT_BF16
    // qkv-1, one-token step: the card's q_a rows [a0, a1) and kv rows [b0, b1) in gemv_pair_ex's launch form (rider
    // first, then RowsPair<DenseRows<DK>, DenseRows<DK>>: each row one sub-group running DK::row over the same packed
    // row bytes and the same x as gemv_pair_ex's full launch, so the same bits), its outputs at the arena slot xqk
    // (q_a row r at xqk + r, kv row r at xqk + 1,280 + r), where the exchange gathers every card's rows
    template <typename EX> void qkv_share1(int c, const std::string &p, const act_t *x, EX ex) {
        const auto &ea = we(p + "attn_q_a.weight");
        const auto &da = wgt[c].at(p + "attn_q_a.weight"), &db = wgt[c].at(p + "attn_kv.weight");
        unsigned a0, a1, b0, b1;
        qkv_rows(c, a0, a1, b0, b1);
        const size_t RB = pk41::packed_row_bytes(ea.type, (size_t)ea.cols);
        const uint8_t *wa = (const uint8_t *)da.p + (size_t)a0 * RB, *wb = (const uint8_t *)db.p + (size_t)b0 * RB;
        float *ya = xarena[c] + xqk + a0, *yb = xarena[c] + xqk + g.qrank + b0;
        auto go = [&](auto dka, auto dkb) {
            using D = ops41sycl::DenseRows<decltype(dka)>;
            using R = ops41sycl::RowsPair<EX, ops41sycl::RowsPair<D, D>>;
            const R r{ex, {D{dka, wa, x, ya}, D{dkb, wb, x, yb}}};
            qkv_launch_wg(c, r.n(), ops41sycl::RowsP<R>{r});
        };
        if (ea.type == iq3::Type::Q8_0) go(ops41sycl::GemvQ8P<160, Act>{a1 - a0, 0}, ops41sycl::GemvQ8P<160, Act>{b1 - b0, 0});
        else go(ops41sycl::GemvQ6KP<20, Act>{a1 - a0, 0}, ops41sycl::GemvQ6KP<20, Act>{b1 - b0, 0}); // (qkv_on: Q6_K)
    }
#endif
    // a one-token norm launch in work-groups of o.norm_wg items (OWN_NORM_WG; the rows are sub-groups either way)
    template <typename K> void norm_rows_launch(int c, K k, size_t rows) {
        if (o.norm_wg == 64) launch_rows<0, 64>(c, rows, 0, k);
        else if (o.norm_wg == 128) launch_rows<0, 128>(c, rows, 0, k);
        else launch_rows<0>(c, rows, 0, k);
    }
    // the 5,120-wide norm (four sub-group parts, RmsNormPS) with extra rows EX in one launch: the norm is a
    // serial chain on four sub-groups, so rows that do not need its output fill the card meanwhile
    template <typename EX> bool norm_ex(int c, const act_t *x, const std::string &wn, act_t *y, EX ex) {
        const float *w = wp<float>(c, wn);
        if (g.h != 5120 || !o.small_fast || !al16(x) || !al16(w) || !al16(y) || x == y) return false;
        using R = ops41sycl::RowsPair<ops41sycl::NormRows<5120, 4>, EX>;
        const R r{{x, w, y}, ex};
        norm_rows_launch(c, ops41sycl::RowsP<R>{r}, r.n());
        return true;
    }
    // smallk: the 5,120 pre-norm + the stream mix's 25 dot rows in one launch of 26 work-groups of 512 (the norm on
    // one work-group, a dot row per work-group by a proven fast sum); norm_ex's conditions
    bool norm_dots_sk(int c, const act_t *x, const std::string &wn, act_t *y, const std::string &prefix) {
        const float *w = wp<float>(c, wn);
        if (g.h != 5120 || HC_SEG != 8 || !o.small_fast || !al16(x) || !al16(w) || !al16(y) || x == y) return false;
        const auto d = hc_dots(c, prefix);
        if (o.smallk_dots == 4)
            launch_wgl<64>(c, 26, 512, ops41sycl::SkNormDotsW<4>{}, (const float *)x, w, (float *)y, d.streams, d.fn, d.out);
        else
            launch_wgl<64>(c, 26, 512, ops41sycl::SkNormDotsW<8>{}, (const float *)x, w, (float *)y, d.streams, d.fn, d.out);
        return true;
    }
    // ---- fl-1 (OWN_FL, sycl_v41_fl.hpp; bench /home/steve/dsv41-work/fl/bench_fl.cpp, every output word compared,
    // forced chain fallbacks included): one-token launches folded into the launch that reads their output. Each
    // fl_* launches nothing and returns false outside the benched shapes and options; the caller then runs today's
    // launches. Every condition depends on options, shapes and uploads only (the same choice on every card).
    template <typename K> void fl_norm_launch(int c, const K &k, size_t xsn) {
        const size_t ng = k.groups();
        auto e = qs[c].submit([&](sycl::handler &hh) {
            sycl::local_accessor<uint32_t, 1> lm(64, hh);
            sycl::local_accessor<float, 1> xs(xsn ? xsn : 1, hh);
            hh.parallel_for(sycl::nd_range<1>(ng * 512, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                k(it, &lm[0], xs.template get_multi_ptr<sycl::access::decorated::yes>());
            });
        });
        kev(c, kname<K>(), e);
    }
    // FlNormK<N, S, ND dot work-groups, K = 8, MODE 0> over x (norm weight w, normalized vector y), riders ri, rows rw
    template <unsigned N, unsigned S, unsigned ND, typename RI, typename RW>
    void fl_norm(int c, const float *x, const float *w, float *y, const ops41sycl::HcDotsRows<5120, HC_SEG> *d, RI ri,
                 RW rw) {
        using K = ops41sycl::FlNormK<N, S, ND, 8, 0, RI, RW>;
        const K k{x, w, y, d ? d->streams : nullptr, d ? d->fn : nullptr, d ? d->out : nullptr, ri, rw};
        fl_norm_launch(c, k, N);
    }
    bool fl_ok(int c, unsigned bit) const {
        return (o.fl & bit) && !xt[c].on && o.small_fast && g.h == 5120 && HC_SEG == 8;
    }
    // bit 1 (case 3, in norm_dots_sk's place): the FFN pre-norm + the mix's 25 dot rows (SkNormDotsW<8>'s work-groups
    // 1..25 as work-groups 0..24) + the router rows (gemv's packed F32 launch, GemvH16P<160>'s row body), the norm
    // formed by every router work-group
    bool fl_f1(int c, const std::string &p) {
        auto &s = sc[c];
        if (!fl_ok(c, 1u) || !o.norm_dots || o.smallk_dots != 8) return false;
        const float *w = wp<float>(c, p + "ffn_norm.weight");
        if (!al16(s.x) || !al16(w) || !al16(s.xn) || s.x == s.xn) return false;
        const std::string wn = p + "ffn_gate_inp.weight";
        const auto &e = we(wn);
        const auto &dp = wgt[c].at(wn);
        if (!dp.packed || e.type != iq3::Type::F32 || e.cols != 5120) return false;
        const auto d = hc_dots(c, p + "hc_ffn_");
        fl_norm<5120, 16, 25>(c, (const float *)s.x, w, (float *)s.xn, &d, ops41sycl::NoRows{},
                              ops41sycl::FlH16Rows<160>{(unsigned)e.rows, (const uint8_t *)dp.p, s.router});
        return true;
    }
    // bit 2 (case 4, without OWN_DOWN_EX's form): the shared expert's down rows (gemv_part's launch: Q8_0 or Q5_K,
    // 2,304 columns) with MoeCombineA's output after each row; fl_d1 launches through launch_rows (an armed xtail
    // rides it as it rode MoeCombineA)
    bool fl_d1_ok(int c, const std::string &p, int nd) {
        if (!(o.fl & 2u) || o.xtail || nd <= 0) return false; // (OWN_XTAIL: not benched)
        const std::string wn = p + "ffn_down_shexp.weight";
        const auto &e = we(wn);
        const auto &dp = wgt[c].at(wn);
        return dp.packed && e.cols == 2304 && (int)dp.nrows == nd && g.mid == 2304 &&
               (e.type == iq3::Type::Q8_0 || e.type == iq3::Type::Q5_K);
    }
    void fl_d1(int c, const std::string &p, int nd, act_t *out) {
        auto &s = sc[c];
        const std::string wn = p + "ffn_down_shexp.weight";
        const auto &e = we(wn);
        const auto &dp = wgt[c].at(wn);
        const auto *w = (const uint8_t *)dp.p;
        const act_t *xs = s.act + (size_t)6 * g.mid;
        if (e.type == iq3::Type::Q8_0)
            launch_rows<0>(c, (size_t)nd, 0, ops41sycl::FlDownComb<ops41sycl::GemvQ8P<72, Act>, 6>{{(unsigned)nd, 0}}, w,
                           xs, s.shd, (const act_t *)s.expd, out);
        else
            launch_rows<0>(c, (size_t)nd, 0, ops41sycl::FlDownComb<ops41sycl::GemvQ5KP<9, Act>, 6>{{(unsigned)nd, 0}}, w,
                           xs, s.shd, (const act_t *)s.expd, out);
    }
    // ---- K7 (OWN_K7, sycl_v41_k7.hpp): the stream mix's dot partials over each card's own model rows ride the h
    // exchange (XchgPK7 in place of XchgP); the receiving card's HcPostPreP launch waits for them (HcPostPreK7: one
    // extra work-group), then the pre-norm runs alone beside the partials' sum and SkDotsFF's check (SkNormK7 in
    // place of SkNormDotsW<8>, the launch after the wait). Site 1: layer L's FFN mix (output-b exchange, cases
    // 2 -> 3); site 2: layer L + 1's attention mix (layer L's ffn-rows exchange, cases 4 -> 5 -> L + 1's case 0).
    // Every condition below depends on options, shapes and identically made uploads only, so every card makes the
    // same choice (a card waiting for a K7 flag its peer never raises would time out).
    struct K7Arm {
        bool on = false;
        int site = 0, layer = -1;
        const float *fn = nullptr, *post = nullptr, *comb = nullptr;
    };
    K7Arm k7a[TILES];   // the next h push exchange carries the partials of this mix
    struct K7Pend {
        int site = 0, layer = -1;
        uint32_t seq = 0;    // the K7 exchange's number: the flags HcPostPreK7 waits for
        bool waited = false; // HcPostPreK7 ran (SkNormK7 reads the slots only after it)
    };
    K7Pend k7p[TILES];  // a K7 exchange ran; its consumer (site, layer) takes SkNormK7
    static_assert(ops41sycl::K7_OFF >= 128 + 16 * 6 && ops41sycl::K7_FLAG == ops41sycl::K7_OFF + 6 * ops41sycl::K7_SLOT &&
                      ops41sycl::K7_FLAG + 16 * 6 <= 1024 && ops41sycl::K7_SLOT >= 4 * ops41sycl::K7_ROWS &&
                      ops41sycl::K7_OFF % 16 == 0 && ops41sycl::K7_SLOT % 16 == 0 && ops41sycl::K7_FLAG % 16 == 0,
                  "K7 slots and flags inside the arena's flags block, past the exchange flags (16 d), the poison word "
                  "(96) and OWN_QB_OFF's flags (128 + 16 d + g); every slot and every K7 flag on whole 64-byte lines");
    bool k7_x_ok() const {
        return o.k7 && std::is_same_v<act_t, float> && o.tp >= 2 && o.tp <= 6 && !o.xtail && !use_pull(XP_H, 1) &&
               !xw_path && o.smallk_dots == 8 && o.norm_dots && o.small_fast && g.h == 5120 && HC_SEG == 8;
    }
    bool k7_norm_ok(int c, const act_t *x, const std::string &wn, const act_t *y) const { // norm_dots_sk's conditions
        const float *w = wp<float>(c, wn);
        return g.h == 5120 && HC_SEG == 8 && o.small_fast && al16(x) && al16(w) && al16(y) && x != y;
    }
    bool k7_site1(int c, int L) const { // case 3's norm_dots_sk path
        if (!(o.k7 & 1u) || !k7_x_ok() || !post_pre_ok()) return false;
        const std::string p = "blk." + std::to_string(L) + ".";
        return hc_rides(c, p + "hc_ffn_") && k7_norm_ok(c, sc[c].x, p + "ffn_norm.weight", sc[c].xn);
    }
    bool k7_site2(int c, int L) const { // case 5's HcPostPreP and the next layer's case 0 norm_dots_sk path
        const int Ln = L + 1;
        if (!(o.k7 & 2u) || !k7_x_ok() || !post_pre_ok() || Ln == 1 || Ln == 14 || Ln >= o.layer_end) return false;
        const std::string pn = "blk." + std::to_string(Ln) + ".";
        return hc_rides(c, pn + "hc_attn_") && wgt[c].at(pn + "attn_q_a.weight").packed && attn_in_diet(c, pn) &&
               k7_norm_ok(c, sc[c].x, pn + "attn_norm.weight", sc[c].xn);
    }
    // the h push exchange with the armed mix's partials (xchg's push branch; mode 0, one slot)
    uint32_t k7_xchg(int c, const ops41sycl::XchgP &xp, int part, float *const *P) {
        const K7Arm a = k7a[c];
        k7a[c].on = false;
        if (part != XP_H || xp.mode != 0 || xp.nslot != 1 || xp.r1 <= xp.r0 || xp.r1 - xp.r0 > 4 * 256 ||
            (xp.r1 - xp.r0) % 4 || xp.r0 % 4)
            throw std::runtime_error("OWN_K7: the armed exchange is not the one-token h push exchange");
        const int xk = xw_arm(c, xp.mode, part); // (-1: K7 is off with OWN_XWAIT)
        if (tl_on[c]) tl_x[c] = {(int16_t)part, (int16_t)xk, (int8_t)xp.mode};
        float *p0 = P[0], *p1 = P[1], *p2 = P[2], *p3 = P[3], *p4 = P[4], *p5 = P[5];
        uint32_t *err = xerr[c];
        const float *st = (const float *)streams[c];
        auto e = qs[c].submit([&](sycl::handler &hh) {
            sycl::local_accessor<uint32_t, 1> lt(32, hh);
            hh.parallel_for(sycl::nd_range<1>((size_t)(1 + ops41sycl::K7_ROWS) * 256, 256),
                            ops41sycl::XchgPK7{xp, p0, p1, p2, p3, p4, p5, err, st, a.post, a.comb, a.fn, lt});
        });
        kev(c, kname<ops41sycl::XchgPK7>(), e);
        k7p[c] = {a.site, a.layer, xp.seq, false};
        return xp.seq;
    }
    // the receiving card's HcPostPreP at a K7 site (cases 3 and 5): HcPostPreP's work-groups + one waiting for every
    // peer's K7 flag of exchange k7p[c].seq (HcPostPreK7)
    template <typename... A> void k7_post_pre(int c, A... args) {
        const unsigned nm = (unsigned)((g.h + 63) / 64);
        launch(c, (size_t)(nm + 1) * 64, 64,
               ops41sycl::HcPostPreK7<Act>{ops41sycl::HcPostPreP<Act>{g.h}, nm, o.tp, c, k7p[c].seq, XSPIN}, args...,
               xarena[c], xerr[c]);
        k7p[c].waited = true;
    }
    // the pre-norm alone + the mix's rows from the gathered partials (in place of norm_dots_sk); after HcPostPreP
    bool k7_norm(int c, const act_t *x, const std::string &wn, act_t *y, const std::string &prefix) {
        if (!k7p[c].waited) throw std::runtime_error("OWN_K7: the partials' slots read before HcPostPreK7's wait");
        const float *w = wp<float>(c, wn), *fn = wp<float>(c, prefix + "fn.weight");
        const float *st = (const float *)streams[c];
        double *d25 = sc[c].d25;
        const float *mine = xarena[c];
        const int n = o.tp;
        auto e = qs[c].submit([&](sycl::handler &hh) {
            sycl::local_accessor<uint32_t, 1> lt(64, hh);
            hh.parallel_for(sycl::nd_range<1>(2 * 512, 512),
                            ops41sycl::SkNormK7{n, 0u, (const float *)x, w, (float *)y, st, fn, d25, mine, lt});
        });
        kev(c, kname<ops41sycl::SkNormK7>(), e);
        return true;
    }
    // tp phase 0 in four launches (see tp_phase): shapes the fused forms are written for
    bool attn_in_diet(int c, const std::string &p) const {
        const auto &s = sc[c];
        if (!o.diet || !o.small_fast || g.qrank != 1280 || g.hd != 512) return false;
        const auto &ea = we(p + "attn_q_a.weight"), &eb = we(p + "attn_kv.weight");
        const auto &da = wgt[c].at(p + "attn_q_a.weight"), &db = wgt[c].at(p + "attn_kv.weight");
        if (!da.packed || !db.packed || ea.type != eb.type || ea.cols != 5120 || eb.cols != 5120) return false;
        if (ea.type != iq3::Type::Q8_0 && ea.type != iq3::Type::Q6_K && ea.type != iq3::Type::Q5_K) return false;
        return al16(s.qa) && al16(s.qn) && al16(s.kv) && al16(s.kvn) && s.qa != s.qn && s.kv != s.kvn &&
               al16(wp<float>(c, p + "attn_q_a_norm.weight")) && al16(wp<float>(c, p + "attn_kv_a_norm.weight"));
    }
    // HcPostPreP may stand in for hc_post + the next sublayer's HcPreA
    bool post_pre_ok() const { return o.diet && o.small_fast && !o.hc_legacy; }
    bool x_ready[TILES] = {}; // s.x holds the next pre-norm's input (HcPostPreP ran)
    ops41sycl::HcDotsRows<5120, HC_SEG> hc_dots(int t, const std::string &prefix) {
        return {(const float *)streams[t], wp<float>(t, prefix + "fn.weight"), sc[t].d25};
    }
    ops41sycl::HcMixFinishSG hc_fin_k() const {
        ops41sycl::HcMixFinishSG k{g.h, HC_SEG};
        k.form = hc_fin_form;
        return k;
    }
    ops41sycl::HcFinishRows hc_finish(int t, const std::string &prefix, float *pre, float *post, float *comb) {
        return {hc_fin_k(), (const double *)sc[t].d25, wp<float>(t, prefix + "scale.weight"),
                wp<float>(t, prefix + "base.weight"), pre, post, comb};
    }
#endif
    // One kernel per weight format (OWN_GENERIC_KERNELS=1 selects the
    // runtime-type kernels instead; outputs are bit-identical either way).
    void gemv(int tile, const std::string &wn, const act_t *x, void *y, bool f32out = false) {
        const auto &e = we(wn);
        const unsigned rows = (unsigned)e.rows, cols = (unsigned)e.cols;
#ifndef OWN41_ACT_BF16
        if (const auto &dp = wgt[tile].at(wn); dp.packed) { // f32 activations: f32out is the same store
            gemv_kp(tile, e, dp.p, x, (act_t *)y, rows, 0, cols, wn);
            return;
        }
        // F32 rows need no packing: block-read kernel (the router logits, 5120 columns)
        if (o.packed && e.type == iq3::Type::F32 && cols == 5120) {
            launch_rows<0>(tile, rows, 0, ops41sycl::GemvF32P<160, Act>{rows}, (const uint8_t *)wp(tile, wn), x, (act_t *)y);
            return;
        }
        // BF16 rows are GemvH16P's layout as stored (the upper halves of the floats): block reads, GemvT's lane
        // order and tree, so the same sums bit for bit (a NaN weight would differ in its payload only)
        if (bf16_h16(e, wp(tile, wn))) {
            h16_rows(cols, rows, [&](auto dk) { launch_rows<0>(tile, rows, 0, dk, (const uint8_t *)wp(tile, wn), x, (act_t *)y); });
            return;
        }
#endif
#ifdef OWN41_ACT_BF16
        if (o.generic_kernels) {
            launch_sg(tile, (size_t)rows, ops41sycl::Gemv{e.type, rows, cols, f32out}, wp(tile, wn), wrb(e), x, y);
            return;
        }
#else
        if (o.generic_kernels) throw std::runtime_error("runtime-type kernels exist only in the BF16-activation build");
#endif
        switch (e.type) {
#define X(TY)                                                                                              \
    case iq3::Type::TY:                                                                                    \
        launch_sg(tile, (size_t)rows, ops41sycl::GemvT<iq3::Type::TY, Act>{rows, cols, f32out}, wp(tile, wn), x, y); \
        break;
            OWN41_WEIGHT_TYPES(X)
#undef X
        default: throw std::runtime_error("unsupported weight format: " + wn);
        }
    }
    void gemv_grouped(int tile, const std::string &wn, const act_t *x, act_t *y) {
        const auto &e = we(wn);
        if (e.rows != g.ototal || e.cols != g.oin) throw std::runtime_error("attn_output_a shape");
        const unsigned n = (unsigned)(g.ototal / 8), k = (unsigned)g.oin;
#ifndef OWN41_ACT_BF16
        if (const auto &dp = wgt[tile].at(wn); dp.packed) {
            gemv_kp(tile, e, dp.p, x, y, (unsigned)e.rows, n, k, wn);
            return;
        }
#endif
#ifdef OWN41_ACT_BF16
        if (o.generic_kernels) {
            launch_sg(tile, (size_t)e.rows, ops41sycl::GemvGroupedQ{e.type, n, k}, wp(tile, wn), wrb(e), x, y);
            return;
        }
#else
        if (o.generic_kernels) throw std::runtime_error("runtime-type kernels exist only in the BF16-activation build");
#endif
        switch (e.type) {
#define X(TY)                                                                                              \
    case iq3::Type::TY:                                                                                    \
        launch_sg(tile, (size_t)e.rows, ops41sycl::GemvGroupedQT<iq3::Type::TY, Act>{n, k}, wp(tile, wn), x, y); \
        break;
            OWN41_WEIGHT_TYPES(X)
#undef X
        default: throw std::runtime_error("unsupported weight format: " + wn);
        }
    }
    void routed_gemv(int tile, const std::string &wn, const act_t *x, const uint32_t *ids, act_t *y,
                     bool per_slot) {
        const auto &e = we(wn);
        const unsigned rows = wgt[tile].at(wn).nrows, cols = (unsigned)e.cols; // tp: this card's rows of each expert
#ifndef OWN41_ACT_BF16
        if (const auto &dp = wgt[tile].at(wn); dp.packed) {
            const auto *w = (const uint8_t *)dp.p;
            // 128 work-groups (2,048 sub-groups): best for every format and shape in
            // the 2026-11-09 kernel bench (each fills its local table once); o.down_wg for the down rows
            const size_t MAXWG = per_slot ? o.down_wg : 128;
            if (rux5) { // OWN_RUX5: one-token down rows on the pipelined forms (Rux5Pick1; R = 0: today's kernel below)
#define X5(TY, NB)                                                                                         \
    if constexpr (ops41sycl::Rux5Pick1<iq3::Type::TY, NB>::R != 0)                                         \
        if (e.type == iq3::Type::TY && cols == NB * 256) {                                                 \
            using K = ops41sycl::Rux5Q1<iq3::Type::TY, NB>;                                                \
            const size_t mw = K::WGCAP && (!MAXWG || MAXWG > K::WGCAP) ? K::WGCAP : MAXWG;                 \
            launch_rows<K::TAB>(tile, (size_t)6 * rows, mw, K{rows, per_slot}, w, x, ids, y);              \
            return;                                                                                        \
        }
                X5(IQ2_XXS, 9) X5(IQ2_S, 9) X5(IQ3_XXS, 9) X5(IQ2_XS, 9) X5(IQ1_S, 9)
#undef X5
            }
#define X(TY, KERN, NB)                                                                                    \
    if (e.type == iq3::Type::TY && cols == NB * 256) {                                                     \
        using K = ops41sycl::KERN<NB, Act>;                                                                \
        launch_rows<K::TAB>(tile, (size_t)6 * rows, MAXWG, K{rows, per_slot}, w, x, ids, y);               \
        return;                                                                                            \
    }
            X(IQ2_XXS, RoutedIQ2XXSPx, 20) X(IQ2_XXS, RoutedIQ2XXSPx, 9)
            X(IQ2_S, RoutedIQ2SPx, 20) X(IQ2_S, RoutedIQ2SPx, 9)
            X(IQ3_XXS, RoutedIQ3XXSPx, 20) X(IQ3_XXS, RoutedIQ3XXSPx, 9)
            X(IQ2_XS, RoutedIQ2XSPx, 20) X(IQ2_XS, RoutedIQ2XSPx, 9)
            X(IQ1_S, RoutedIQ1SPx, 20) X(IQ1_S, RoutedIQ1SPx, 9)
#undef X
            throw std::runtime_error("packed routed kernel missing: " + wn);
        }
#endif
#ifdef OWN41_ACT_BF16
        if (o.generic_kernels) {
            launch_sg(tile, (size_t)6 * rows, ops41sycl::RoutedGemv{e.type, rows, cols, per_slot}, wp(tile, wn), x, ids, y);
            return;
        }
#else
        if (o.generic_kernels) throw std::runtime_error("runtime-type kernels exist only in the BF16-activation build");
#endif
#ifndef OWN41_ACT_BF16
        // block-loaded form of RoutedGemvT<Q2_K> (same sums bit for bit; tools/bench/bench_routed_m1.cpp)
        if (o.q2k_fast && e.type == iq3::Type::Q2_K && (cols == 9 * 256 || cols == 20 * 256)) {
            if (cols == 9 * 256)
                launch_sg(tile, (size_t)6 * rows, ops41sycl::RoutedQ2KF<9>{rows, cols, per_slot}, wp(tile, wn), x, ids, y);
            else
                launch_sg(tile, (size_t)6 * rows, ops41sycl::RoutedQ2KF<20>{rows, cols, per_slot}, wp(tile, wn), x, ids, y);
            return;
        }
#endif
        switch (e.type) {
#define X(TY)                                                                                              \
    case iq3::Type::TY:                                                                                    \
        launch_sg(tile, (size_t)6 * rows, ops41sycl::RoutedGemvT<iq3::Type::TY, Act>{rows, cols, per_slot}, \
                  wp(tile, wn), x, ids, y);                                                                      \
        break;
            OWN41_WEIGHT_TYPES(X)
#undef X
        default: throw std::runtime_error("unsupported weight format: " + wn);
        }
    }
#ifndef OWN41_ACT_BF16
    // two routed matrices of the same format and shape on the same x (expert gate + up) in one launch: rows
    // 6 * rows .. 12 * rows - 1 of the launch are the second matrix's (same per-row code); false when unfit
    bool routed_pair_fits(int tile, const std::string &wa, const std::string &wb) {
        const auto &ea = we(wa), &eb = we(wb);
        const auto &da = wgt[tile].at(wa), &db = wgt[tile].at(wb);
        if (!da.packed || !db.packed || ea.type != eb.type || ea.cols != eb.cols || da.nrows != db.nrows) return false;
        if (ea.cols != 20 * 256) return false;
        const auto t = ea.type;
        return t == iq3::Type::IQ2_XXS || t == iq3::Type::IQ2_S || t == iq3::Type::IQ3_XXS || t == iq3::Type::IQ2_XS ||
               t == iq3::Type::IQ1_S;
    }
    // ... plus extra rows EX (placed first: a long one starts at once)
    template <typename EX = ops41sycl::NoRows>
    bool routed_pair(int tile, const std::string &wa, const std::string &wb, const act_t *x, const uint32_t *ids,
                     act_t *ya, act_t *yb, EX ex = {}) {
        if (!routed_pair_fits(tile, wa, wb)) return false;
        const auto &ea = we(wa);
        const auto &da = wgt[tile].at(wa), &db = wgt[tile].at(wb);
        const unsigned rows = da.nrows;
        const auto *w = (const uint8_t *)da.p;
        const size_t MAXWG = ea.type == iq3::Type::IQ1_S && o.pair_wg_iq1 > 0 ? o.pair_wg_iq1 : o.pair_wg;
        auto go = [&](auto kt) {
            using K = typename decltype(kt)::type;
            K k{rows, false, ex};
            k.w2 = (const uint8_t *)db.p;
            k.out2 = yb;
            size_t mw = MAXWG; // OWN_RUX5: a pipelined form's own work-group cap (RoutedUQ::WGCAP, 0: none)
            if constexpr (requires { K::WGCAP; })
                if (K::WGCAP && (!mw || mw > K::WGCAP)) mw = K::WGCAP;
            launch_rows<K::TAB>(tile, (size_t)12 * rows + ex.n(), mw, k, w, x, ids, ya);
            return true;
        };
        using namespace ops41sycl;
        if constexpr (std::is_same_v<EX, NoRows>)
            if (rux5) { // OWN_RUX5: one-token gate + up on the pipelined forms (Rux5Pick1; R = 0: today's kernel below)
#define X5(TY)                                                                                             \
    if constexpr (Rux5Pick1<iq3::Type::TY, 20>::R != 0)                                                    \
        if (ea.type == iq3::Type::TY) return go(std::type_identity<Rux5Q1<iq3::Type::TY, 20>>{});
                X5(IQ2_XXS) X5(IQ2_S) X5(IQ3_XXS) X5(IQ2_XS) X5(IQ1_S)
#undef X5
            }
        switch (ea.type) {
        case iq3::Type::IQ2_XXS: return go(std::type_identity<RoutedIQ2XXSPx<20, Act, EX>>{});
        case iq3::Type::IQ2_S:
            if constexpr (std::is_same_v<EX, NoRows>)
                if (o.pair_g128) return go(std::type_identity<RoutedIQ2SPe128<20, Act, EX>>{});
            return go(std::type_identity<RoutedIQ2SPx<20, Act, EX>>{});
        case iq3::Type::IQ3_XXS: return go(std::type_identity<RoutedIQ3XXSPx<20, Act, EX>>{});
        case iq3::Type::IQ2_XS: return go(std::type_identity<RoutedIQ2XSPx<20, Act, EX>>{});
        case iq3::Type::IQ1_S: return go(std::type_identity<RoutedIQ1SPx<20, Act, EX>>{});
        default: return false;
        }
    }
    // routed_gemv (packed rows) with extra rows EX spread through the same launch; false when unfit
    template <typename EX>
    bool routed_gemv_ex(int tile, const std::string &wn, const act_t *x, const uint32_t *ids, act_t *y, bool per_slot,
                        EX ex) {
        const auto &e = we(wn);
        const auto &dp = wgt[tile].at(wn);
        if (!dp.packed) return false;
        const unsigned rows = dp.nrows, cols = (unsigned)e.cols;
        const auto *w = (const uint8_t *)dp.p;
        constexpr size_t MAXWG = 128;
        if (cols != 9 * 256) return false;
        auto go = [&](auto kt) {
            using K = typename decltype(kt)::type;
            launch_rows<K::TAB>(tile, (size_t)6 * rows + ex.n(), MAXWG, K{rows, per_slot, ex}, w, x, ids, y);
            return true;
        };
        using namespace ops41sycl;
        if (e.type == iq3::Type::IQ2_XXS) return go(std::type_identity<RoutedIQ2XXSPx<9, Act, EX>>{});
        if (e.type == iq3::Type::IQ2_S) return go(std::type_identity<RoutedIQ2SPx<9, Act, EX>>{});
        if (e.type == iq3::Type::IQ3_XXS) return go(std::type_identity<RoutedIQ3XXSPx<9, Act, EX>>{});
        if (e.type == iq3::Type::IQ2_XS) return go(std::type_identity<RoutedIQ2XSPx<9, Act, EX>>{});
        if (e.type == iq3::Type::IQ1_S) return go(std::type_identity<RoutedIQ1SPx<9, Act, EX>>{});
        return false;
    }
    // expert down rows with the shared expert's down rows in the same launch
    bool down_with_shared(int c, const std::string &p) {
        auto &s = sc[c];
        const std::string wn = p + "ffn_down_shexp.weight";
        const auto &es = we(wn);
        const auto &ds = wgt[c].at(wn);
        if (!ds.packed || es.cols != 2304) return false;
        const act_t *xs = s.act + (size_t)6 * g.mid;
        if (es.type == iq3::Type::Q8_0)
            return routed_gemv_ex(c, p + "ffn_down_exps.weight", s.act, s.ids, s.expd, true,
                                  ops41sycl::DenseRows<ops41sycl::GemvQ8P<72, Act>>{{ds.nrows, 0}, (const uint8_t *)ds.p, xs, s.shd});
        if (es.type == iq3::Type::Q5_K)
            return routed_gemv_ex(c, p + "ffn_down_exps.weight", s.act, s.ids, s.expd, true,
                                  ops41sycl::DenseRows<ops41sycl::GemvQ5KP<9, Act>>{{ds.nrows, 0}, (const uint8_t *)ds.p, xs, s.shd});
        return false;
    }
#endif
    static bool al16(const void *p) { return ((uintptr_t)p & 15u) == 0; }
    // BF16 rows of these widths through GemvH16P<cols / 32> (OWN_BF16_ROWS)
    static bool h16_width(long cols) { return cols == 256 || cols == 512 || cols == 1280 || cols == 5120; }
    bool bf16_h16(const WeightTab::E &e, const void *w) const {
#ifdef OWN41_ACT_BF16
        (void)e; (void)w;
        return false;
#else
        return o.bf16_rows && e.type == iq3::Type::BF16 && e.experts == 0 && h16_width(e.cols) && al16(w);
#endif
    }
    template <typename F> static void h16_rows(unsigned cols, unsigned rows, F &&f) {
        switch (cols) {
        case 256: return f(ops41sycl::GemvH16P<8, Act>{rows});
        case 512: return f(ops41sycl::GemvH16P<16, Act>{rows});
        case 1280: return f(ops41sycl::GemvH16P<40, Act>{rows});
        case 5120: return f(ops41sycl::GemvH16P<160, Act>{rows});
        default: throw std::runtime_error("h16_rows: width");
        }
    }
    void rmsnorm(int tile, const act_t *x, const std::string &wn, int n, act_t *y) {
        const float *w = wp<float>(tile, wn);
#ifndef OWN41_ACT_BF16
        if (o.small_fast && al16(x) && al16(w) && al16(y) && x != y) { // several sub-groups: not in place
            if (o.smallk && n == 5120) { // the bracket split over one work-group of 16 sub-groups (the same scale)
                launch_wgl<32>(tile, 1, 512, ops41sycl::SkNormW<5120, 16>{}, (const float *)x, w, (float *)y);
                return;
            }
            switch (n) {
            case 512: launch_wg(tile, 64, ops41sycl::RmsNormPS<512, 2>{}, x, w, y); return;
            case 1280: launch_wg(tile, 128, ops41sycl::RmsNormPS<1280, 4>{}, x, w, y); return;
            case 5120: launch_wg(tile, 128, ops41sycl::RmsNormPS<5120, 4>{}, x, w, y); return;
            default: break;
            }
        }
        if (o.small_fast && al16(x) && al16(w)) {
            switch (n) {
            case 512: launch_sg(tile, 1, ops41sycl::RmsNormP<512>{}, x, w, y); return;
            case 1280: launch_sg(tile, 1, ops41sycl::RmsNormP<1280>{}, x, w, y); return;
            case 5120: launch_sg(tile, 1, ops41sycl::RmsNormP<5120>{}, x, w, y); return;
            default: break;
            }
        }
#endif
        launch_sg(tile, 1, ops41sycl::RmsNormA<Act>{n}, x, w, y);
    }
    void rope(int tile, act_t *x, int rows, int d, long p_, bool yarn, bool inv) {
        if (p_ < 0 || p_ >= max_seq) throw std::runtime_error("position beyond max_seq");
        const float *cb = rope_t(tile, yarn, false, p_), *sb = rope_t(tile, yarn, true, p_);
        launch(tile, (size_t)rows * 32, 32, ops41sycl::RopePairsA<Act>{(unsigned)rows, (unsigned)d, 64u, inv}, x, cb, sb);
    }

    // ---- trace --------------------------------------------------------------
    void trw(int layer, int tag, const float *v, size_t n) {
        uint32_t h[4] = {(uint32_t)trace_step, (uint32_t)layer, (uint32_t)tag, (uint32_t)n};
        fwrite(h, 4, 4, trace_f);
        fwrite(v, 4, n, trace_f);
    }
    bool tracing() const { return trace_f && trace_on; }
    void tra(int layer, int tag, int t, const act_t *p, size_t n) { // activation buffer
        if (!tracing()) return;
        std::vector<act_t> b(n);
        qs[t].memcpy(b.data(), p, n * sizeof(act_t)).wait();
        std::vector<float> f(n);
        for (size_t i = 0; i < n; ++i) f[i] = Act::rd(b[i]);
        trw(layer, tag, f.data(), n);
    }
    void trf(int layer, int tag, int t, const float *p, size_t n) {
        if (!tracing()) return;
        std::vector<float> f(n);
        qs[t].memcpy(f.data(), p, n * 4).wait();
        trw(layer, tag, f.data(), n);
    }
    template <typename I> void tri(int layer, int tag, int t, const I *p, size_t n) {
        if (!tracing()) return;
        std::vector<I> b(n);
        qs[t].memcpy(b.data(), p, n * sizeof(I)).wait();
        std::vector<float> f(n);
        for (size_t i = 0; i < n; ++i) f[i] = (float)b[i];
        trw(layer, tag, f.data(), n);
    }

    // ---- decode step pieces -------------------------------------------------
    void migrate(int t) {
        const size_t nb = sizeof(act_t) * 4 * (size_t)g.h;
        float pre[4];
        qs[cur].memcpy(h_streams.data(), streams[cur], nb);
        qs[cur].memcpy(pre, sc[cur].cur_pre, 16);
        qs[cur].wait();
        qs[t].memcpy(streams[t], h_streams.data(), nb);
        qs[t].memcpy(sc[t].cur_pre, pre, 16);
        qs[t].wait();
        cur = t;
    }

    void hc_mix(int t, const std::string &prefix, float *pre, float *post, float *comb) {
        auto &s = sc[t];
        // lane/tree reduction (anchor ops41::hc_mix_lanes); the serial-order
        // HcMixDots kernel cost ~3 ms per call
        const float *fn = wp<float>(t, prefix + "fn.weight");
#ifndef OWN41_ACT_BF16
        if (o.small_fast && g.h == 5120 && HC_SEG == 8 && al16(streams[t]) && al16(fn)) {
            launch_sg(t, 25 * HC_SEG, ops41sycl::HcMixDotsP<5120, HC_SEG>{}, (const act_t *)streams[t], fn, s.d25);
            launch_sg(t, 1, hc_fin_k(), (const double *)s.d25,
                      wp<float>(t, prefix + "scale.weight"), wp<float>(t, prefix + "base.weight"), pre, post, comb);
            return;
        }
#endif
        launch_sg(t, 25 * HC_SEG, ops41sycl::HcMixDots32A<Act>{g.h, HC_SEG}, (const act_t *)streams[t], fn, s.d25);
        launch(t, 1, 1, ops41sycl::HcMixFinishSeg{g.h, HC_SEG}, (const double *)s.d25,
               wp<float>(t, prefix + "scale.weight"), wp<float>(t, prefix + "base.weight"), pre, post, comb);
    }

    // collapse the 4 streams with `mix` (HcPreA) and RMS-normalize into s.xn
    void pre_norm(int t, const float *mix, const std::string &wn) {
        auto &s = sc[t];
        const int H_ = g.h;
#ifndef OWN41_ACT_BF16
        const float *w = wp<float>(t, wn);
        // Off: same arithmetic as the two launches below (test_small_v41_device.cpp), faster alone (19 vs 23 us)
        // but 22.1 us per call in the real step against 11.4 for HcPreA + RmsNormPS (p8 profile, 2026-11-09)
        constexpr bool fused_pre_norm = false;
        if (fused_pre_norm && o.small_fast && H_ == 5120 && al16(streams[t]) && al16(w) && al16(s.xn)) {
            launch_wg(t, 128, ops41sycl::HcPreNormPS<5120, 4>{}, (const float *)streams[t], mix, w, s.xn);
            return;
        }
#endif
        launch(t, H_, 32, ops41sycl::HcPreA<Act>{H_}, (const act_t *)streams[t], mix, s.x);
        rmsnorm(t, s.x, wn, H_, s.xn);
    }
    // streams <- post * ob + comb^T * streams; optionally copy 4 pre-mix floats pre_src -> pre_dst after
    void hc_post(int t, const float *post, const float *comb, const float *pre_src, float *pre_dst) {
        auto &s = sc[t];
        const int H_ = g.h;
        if (o.small_fast) { // one launch, no stream copy (test_small_v41_device.cpp)
            launch(t, (size_t)H_, 64, ops41sycl::HcPostP<Act>{H_}, streams[t], (const act_t *)s.ob, post, comb, pre_src,
                   pre_dst);
            return;
        }
        qs[t].memcpy(s.old, streams[t], sizeof(act_t) * 4 * (size_t)H_);
        launch(t, (size_t)4 * H_, 32, ops41sycl::HcPostA<Act>{H_}, streams[t], (const act_t *)s.old,
               (const act_t *)s.ob, post, comb);
        if (pre_dst) qs[t].memcpy(pre_dst, pre_src, 16);
    }

    // Official Block.forward threading: the attention collapses the streams
    // with the previous layer's FFN pre-mix; the FFN collapses them with the
    // pre-mix THIS attention computed (from the pre-attention streams).
    void layer(int L, int t) {
        auto &s = sc[t];
        const int H_ = g.h;
        const std::string p = "blk." + std::to_string(L) + ".";
        const size_t sb = sizeof(act_t) * 4 * (size_t)H_;
        if (L == 1 || L == 14) {
            engram_host(L, t);
            prof("engram", t);
            tra(L, TT_ENGRAM, t, streams[t], 4 * (size_t)H_);
        }
        hc_mix(t, p + "hc_attn_", s.pre_a, s.post_a, s.comb_a);
        prof("hc_mix", t);
        pre_norm(t, (const float *)s.cur_pre, p + "attn_norm.weight");
        prof("hc_pre_norm", t);
        trf(L, TT_ATTN_MIX_PRE, t, s.pre_a, 4);
        trf(L, TT_ATTN_MIX_POST, t, s.post_a, 4);
        trf(L, TT_ATTN_MIX_COMB, t, s.comb_a, 16);
        tra(L, TT_ATTN_IN, t, s.xn, H_);
        attention(L, t);
        tra(L, TT_ATTN_OUT, t, s.ob, H_);
        hc_post(t, s.post_a, s.comb_a, nullptr, nullptr);
        prof("hc_post", t);
        tra(L, TT_STREAMS_ATTN, t, streams[t], 4 * (size_t)H_);

        hc_mix(t, p + "hc_ffn_", s.pre_f, s.post_f, s.comb_f);
        prof("hc_mix", t);
        pre_norm(t, (const float *)(o.hc_legacy ? s.pre_f : s.pre_a), p + "ffn_norm.weight");
        prof("hc_pre_norm", t);
        trf(L, TT_FFN_MIX_PRE, t, s.pre_f, 4);
        tra(L, TT_FFN_IN, t, s.xn, H_);
        moe(L, t);
        tra(L, TT_FFN_OUT, t, s.ob, H_);
        hc_post(t, s.post_f, s.comb_f, s.pre_f, s.cur_pre);
        prof("hc_post", t);
        if (pace == 1) qs[t].wait();
        warm(t);
        if (prof_on) prof("keep_warm", t);
        tra(L, TT_STREAMS_FFN, t, streams[t], 4 * (size_t)H_);
    }

    static int src_index(int layer) { // latest kv source at or below layer
        static const int srcs[4] = {2, 8, 14, 20};
        int si = -1;
        for (int i = 0; i < 4; ++i) if (srcs[i] <= layer) si = i;
        return si;
    }
    static bool is_kv_source(int L) { return L == 2 || L == 8 || L == 14 || L == 20; }
    static int index_slot(int L) { // position among the 8 index sources, -1 if none
        static const int idx[8] = {2, 8, 14, 20, 24, 28, 32, 36};
        for (int i = 0; i < 8; ++i) if (idx[i] == L) return i;
        return -1;
    }
    static int isrc_for(int layer) { // latest index source at or below layer
        static const int idx[8] = {2, 8, 14, 20, 24, 28, 32, 36};
        int si = -1;
        for (int i = 0; i < 8; ++i) if (idx[i] <= layer) si = i;
        return si;
    }
    // OWN_ATT_TRIM: the slots attention runs over for a list of len < 512 compressed rows in order (CidxFill):
    // the 128 window slots + len rounded up to 32, at least 32 (the 640-slot kernels stay: SparseScoreHG)
    static int att_trim_n(long len) { return 128 + (int)std::max<long>(32, (len + 31) / 32 * 32); }
    // OWN_ATT_PK: a trimmed list's softmax as SparseSoftmaxP<n> (n = 160 ... 608; a head's slots at stride n, as in
    // SparseSoftmaxPN<640>{n}: the same max and the same serial sum); false for any other n
    template <int NI> bool softmax_pk(int c, int nh, int n, const float *sinks, const int32_t *ix, float *w) {
        if constexpr (NI >= 640) {
            return false;
        } else {
            if (n != NI) return softmax_pk<NI + 32>(c, nh, n, sinks, ix, w);
            launch_sg(c, nh, ops41sycl::SparseSoftmaxP<NI>{nh}, sinks, ix, w);
            return true;
        }
    }
    // the block form (SoftmaxM over M tokens' rows, stride WS) of softmax_pk: the trimmed list's softmax built for
    // its slot count, the same values as SoftmaxM<SparseSoftmaxPN<640>>{n} (OWN_ATT_PK, guess checks + prompt blocks)
    template <int NI> bool softmax_pk_m(int c, int nh, int n, int M, size_t WS, const float *sinks, const int32_t *ix, float *w) {
        if constexpr (NI >= 640) { return false; } else {
            if (n != NI) return softmax_pk_m<NI + 32>(c, nh, n, M, WS, sinks, ix, w);
            launch_sg(c, (size_t)M * nh, ops41sycl::SoftmaxM<ops41sycl::SparseSoftmaxP<NI>>{{nh}, (unsigned)nh, (unsigned)M, 640, WS},
                      sinks, ix, w);
            return true; } }
    // OWN_ATT_T (sycl_v41_attn.hpp, attn a1). Two launches: the score in tiles, SparseScoreT<512, 8 | 16> over M
    // tokens (per-token strides as ScoreM: query Q, list 640, scores WS; win: one token with WindowAppendP's
    // stores), then the output with the softmax, SparseOutJE<512, n, 16>. One launch: SparseOutF<512, n, win>.
    unsigned att_t_hg_of(int, unsigned) const { return o.att_t_hg == 16 ? 16 : 8; }
    // one launch where it was faster on card 3 (bench_attn_a1: 8 / 12 / 16 heads, 128-640 slots, the cache flushed,
    // between 128-register kernels): one token and blocks of up to 4 always, blocks of 5-8 at 128-160 or 640 slots
    bool att_f_on(int, int n, unsigned M) const { return o.att_f && (M <= 4 || n <= 160 || n >= 640); }
    // OWN_ATT_WA: the block's form with WindowAppendM's work: 'F' one launch (SparseOutF), 'T' score launch
    // (SparseScoreT) + SparseOutJE, '-' none (WindowAppendM's own launch, then att_f_on's form). =1: every block of
    // up to 8 tokens, att_f_on's form. =2 (attn wa-2): the form that was faster than WindowAppendM + att_f_on's form
    // by >= 0.25 us per layer on card 3 (bench_attn_a1 WA=1, WA_TF=2 / 3: 16 / 12 / 8 heads x M 1-8 x 128-640
    // slots, the cache flushed, between 128-register kernels; 608 slots as 576), else none
    char att_wa_form(int nh, int n, unsigned M) const {
        if (!o.att_wa || !o.att_t || !o.att_out_c || M > o.att_t_m_max || M > 8) return '-';
        if (o.att_wa == 1) return att_f_on(nh, n, M) ? 'F' : 'T';
        static const char *const tab[3][8] = { // [16 / 12 / 8 heads][M - 1]: n = 128, 160, ..., 640
            {"FFFFFFF-------FFF", "FFFFFFF---FF-FFFF", "FFFFFFFFF-FF-TFFF", "FFFFFFFF--FF-FFFF",
             "FFFFFFFFF---FFFFF", "FF---FF------FFFF", "FF-FFFFT--TTTFFFF", "FF-FFFFF-TTFFFFFF"},
            {"FFFFFFF-------FFF", "FFFFFFF---F--FFFF", "FFFFFFF-F-FF-TFFF", "FFFFFFF---FF-FFFF",
             "FFFFFFFF----TFFFF", "FF---FF------FFFF", "FF-FFFFTT-TTTFFFF", "FFFFFFFT-TTTTFFFF"},
            {"FFFFFFF-------FFF", "FFFFFFF------FFFF", "FFFFFFF---FF-FFFF", "FFFFFFF------FFFF",
             "FFFFFF-------FFFF", "FFFT---------FFFF", "FFTTTT----TTTFFFF", "FFTT-----TTTTTTTF"}};
        if (n < 128 || n > 640 || n % 32 != 0 || M < 1) return '-';
        const char f = tab[nh >= 14 ? 0 : nh >= 10 ? 1 : 2][M - 1][(n - 128) / 32];
        return f == 'F' && !o.att_f ? '-' : f; // (OWN_ATT_F=0: no one launch)
    }
    void score_t(int c, int nh, int n, int W, unsigned M, size_t Q, size_t WS, const act_t *q, const uint16_t *kvw,
                 const uint16_t *kvc, const int32_t *ix, float *w) {
        auto go = [&](auto hgc) {
            using K = ops41sycl::SparseScoreT<512, decltype(hgc)::value>;
            K k{n, nh, W, g.hd};
            k.m = M;
            k.qs = Q;
            k.is = 640;
            k.ss = WS;
            launch_wgl<K::SLM>(c, (size_t)M * K::groups(n, nh), K::WG, k, q, kvw, kvc, ix, w);
        };
        if (att_t_hg_of(nh, M) == 8) go(std::integral_constant<unsigned, 8>{});
        else go(std::integral_constant<unsigned, 16>{});
    }
    // ... OWN_ATT_WA: the score tiles with WindowAppendM's work (block start pos, nc; kv / cidx: the block's key rows
    // and compressed lists at strides hd / 512), the lists into ix and the block rows into kvw for the output launch
    void score_ta(int c, int nh, int n, int W, unsigned M, size_t Q, size_t WS, int pos, int nc, const act_t *q,
                  uint16_t *kvw, const uint16_t *kvc, const act_t *kv, const int32_t *cidx, int32_t *ix, float *w) {
        if (W < 128 + (int)M || M > 8 || (nc && !cidx)) throw std::runtime_error("attention: score tiles with the block append");
        auto go = [&](auto hgc) {
            using K = ops41sycl::SparseScoreT<512, decltype(hgc)::value, false, Act, true>;
            K k{n, nh, W, g.hd};
            k.m = M;
            k.qs = Q;
            k.is = 640;
            k.ss = WS;
            k.start_pos = pos;
            k.nc = nc;
            launch_wgl<K::SLM>(c, (size_t)M * K::groups(n, nh), K::WG, k, q, kvw, kvc, kv, cidx, ix, w);
        };
        if (att_t_hg_of(nh, M) == 8) go(std::integral_constant<unsigned, 8>{});
        else go(std::integral_constant<unsigned, 16>{});
    }
    void score_tw(int c, int nh, int n, int pos, int nc, const act_t *q, uint16_t *rg, const uint16_t *kvc,
                  const act_t *kv, const int32_t *cidx, int32_t *widx, int32_t *cat, float *w) {
        auto go = [&](auto hgc) {
            using K = ops41sycl::SparseScoreT<512, decltype(hgc)::value, true, Act>;
            K k{n, nh, 128, g.hd};
            k.start_pos = pos;
            k.nc = nc;
            launch_wgl<K::SLM>(c, K::groups(n, nh), K::WG, k, q, rg, kvc, kv, cidx, widx, cat, w);
        };
        if (att_t_hg_of(nh, 1) == 8) go(std::integral_constant<unsigned, 8>{});
        else go(std::integral_constant<unsigned, 16>{});
    }
    // ... the output with the softmax in its launch, SparseOutJE<512, n, 16> built for the list's slot count (128 ...
    // 640, multiples of 32); w: the raw scores; M tokens through OutMJ (strides as OutMC: list 640, scores WS, out
    // and ry Q) or one token (blk false)
    template <int NI> void out_je(int c, int nh, int n, int W, bool blk, unsigned M, size_t Q, size_t WS,
                                  const uint16_t *kvw, const uint16_t *kvc, const int32_t *ix, const float *sinks,
                                  const float *w, float *out, float *ry, const float *cb, const float *sb) {
        if constexpr (NI > 640) {
            throw std::runtime_error("attention: slot count");
        } else {
            if (n != NI) return out_je<NI + 32>(c, nh, n, W, blk, M, Q, WS, kvw, kvc, ix, sinks, w, out, ry, cb, sb);
            using SC = ops41sycl::SparseOutJE<512, NI, 16, true>;
            SC so{n, nh, W};
            so.ry = ry;
            so.cosb = cb;
            so.sinb = sb;
            so.sinks = sinks;
            const unsigned gpo = (unsigned)SC::groups(nh);
            if (!blk) launch_wgl<SC::SLM>(c, gpo, SC::WG, so, kvw, kvc, ix, w, out);
            else
                launch_wgl<SC::SLM>(c, (size_t)M * gpo, SC::WG, ops41sycl::OutMJ<SC>{so, gpo, M, 640, WS, Q, Q}, kvw, kvc,
                                    ix, w, out);
        }
    }
    // ... one launch: SparseOutF<512, n, WIN, Act, 8 | 16> (WIN: one token with WindowAppendP's work, win 128, cidx /
    // nc as WindowAppendP's; else M tokens with the lists in ix, window W) at att_f_grf registers. w: the raw scores.
    // A wait past XSPIN polls stores 1 into xerr[c][1]: the step fails. WA (OWN_ATT_WA): M tokens with WindowAppendM's
    // work (block start pos, nc, kv / cidx as score_ta; the lists into ix, the block rows into kvw)
    template <int NI, bool WIN, bool WA = false> void out_f(int c, int nh, int n, int W, unsigned M, size_t Q, size_t WS, const act_t *q,
                                           uint16_t *kvw, const uint16_t *kvc, int32_t *ix, const act_t *kv,
                                           const int32_t *cidx, int32_t *widx, int pos, int nc, const float *sinks, float *w,
                                           float *out, float *ry, const float *cb, const float *sb) {
        if constexpr (NI > 640) {
            throw std::runtime_error("attention: slot count");
        } else {
            if (n != NI)
                return out_f<NI + 32, WIN, WA>(c, nh, n, W, M, Q, WS, q, kvw, kvc, ix, kv, cidx, widx, pos, nc, sinks, w, out,
                                               ry, cb, sb);
            if (WIN && (W != 128 || M != 1)) throw std::runtime_error("attention: one launch with the window append");
            if (WA && (W < 128 + (int)M || M > 8 || (nc && !cidx))) throw std::runtime_error("attention: one launch with the block append");
            constexpr unsigned GRF = ops41sycl::att_f_grf<NI, WIN>();
            auto go = [&](auto shgc) {
                using K = ops41sycl::SparseOutF<512, NI, WIN, Act, decltype(shgc)::value, WA>;
                K k{nh, W, g.hd};
                k.m = M;
                k.qs = Q;
                k.is = 640;
                k.ss = WS;
                k.os = Q;
                k.rs = Q;
                k.start_pos = pos;
                k.nc = nc;
                attseq[c] += M * (uint32_t)K::nst(nh);
                k.target = attseq[c];
                k.spin = XSPIN;
                const size_t gr = K::groups(nh, M);
                uint32_t *cnt = attc[c], *err = xerr[c] + 1;
                auto e = qs[c].submit([&](sycl::handler &hh) {
                    sycl::local_accessor<uint32_t, 1> lt(K::SLM, hh);
                    hh.parallel_for(sycl::nd_range<1>(gr * K::WG, K::WG),
                                    ops41sycl::SparseOutFK<K, GRF>{k, q, kvw, kvc, ix, kv, cidx, widx, w, out, ry, cb, sb, sinks,
                                                                   nullptr, cnt, err, lt});
                });
                kev(c, kname<K>(), e);
            };
            // score tiles of 8 heads where att_f_s8 says so (with the window append: up to 448 slots; blocks: built
            // both ways up to 384 slots)
            if constexpr (WIN) {
                go(std::integral_constant<unsigned, (NI <= 448 ? 8u : 16u)>{});
            } else if constexpr (NI <= 384) {
                if (ops41sycl::att_f_s8(NI, false, M)) go(std::integral_constant<unsigned, 8>{});
                else go(std::integral_constant<unsigned, 16>{});
            } else {
                go(std::integral_constant<unsigned, 16>{});
            }
        }
    }
    // config.json compress_ratios, main layers: 0,0, 2 x18, 1 x20 (37-39 are ratio 1)
    int cr_of(int L) const { return L < 2 ? 0 : (L < 20 ? 2 : 1); }

    void attention(int L, int t) {
        auto &s = sc[t];
        const std::string p = "blk." + std::to_string(L) + ".";
        const int cr = cr_of(L);
        const bool yarn = cr > 0;
        gemv(t, p + "attn_q_a.weight", s.xn, s.qa);
        rmsnorm(t, s.qa, p + "attn_q_a_norm.weight", g.qrank, s.qn);
        prof("attn_q_a", t);
        gemv(t, p + "attn_q_b.weight", s.qn, s.q);
        rope(t, s.q, g.qh, g.hd, pos, yarn, false);
        prof("attn_q_b", t);
        gemv(t, p + "attn_kv.weight", s.xn, s.kv);
        rmsnorm(t, s.kv, p + "attn_kv_a_norm.weight", g.hd, s.kvn);
        rope(t, s.kvn, 1, g.hd, pos, yarn, false);
        prof("attn_kv", t);
        tra(L, TT_Q, t, s.q, (size_t)g.qh * g.hd);
        tra(L, TT_KV, t, s.kvn, g.hd);
        // small_fast: the window append moves below, fused with building the index list
        // (nothing between reads the ring or the window indices)
        const bool fast_win = o.small_fast && g.hd <= 1024;
        if (!fast_win)
            launch(t, 1, 1, ops41sycl::WindowAppendA<Act>{128, g.hd, (int)pos}, ring[t][L], (const act_t *)s.kvn, s.widx);
        int si = src_index(L);
        int n_idx = 128;
        if (cr) {
            if (is_kv_source(L)) { publish(L, t, si, yarn); prof("publish", t); }
            if (index_slot(L) >= 0) { index(L, t, si, yarn); prof("index", t); }
            sync_rows(t, si);
            sync_cidx(t, isrc_for(L));
            if (fast_win) {
                launch(t, (size_t)std::max(g.hd, 512), 64, ops41sycl::WindowAppendP<Act>{128, g.hd, (int)pos, 512}, ring[t][L],
                       (const act_t *)s.kvn, s.widx, s.idxs_cat, (const int32_t *)cidx_mirror[t][isrc_for(L)]);
            } else {
                qs[t].memcpy(s.idxs_cat, s.widx, 128 * 4);
                qs[t].memcpy(s.idxs_cat + 128, cidx_mirror[t][isrc_for(L)], 512 * 4);
            }
            n_idx += 512;
            tri(L, TT_CIDX, t, s.idxs_cat + 128, 512);
        } else if (fast_win) {
            launch(t, (size_t)std::max(g.hd, 128), 64, ops41sycl::WindowAppendP<Act>{128, g.hd, (int)pos, 0}, ring[t][L],
                   (const act_t *)s.kvn, s.widx, s.idxs_cat, (const int32_t *)nullptr);
        } else {
            qs[t].memcpy(s.idxs_cat, s.widx, 128 * 4);
        }
#ifndef OWN41_ACT_BF16
        if (o.small_fast && g.hd == 512 && (n_idx == 128 || n_idx == 640) && g.qh % 4 == 0) {
            // same per-output arithmetic as the three launches below (test_small_v41_device.cpp)
            const uint16_t *kvw = ring[t][L], *kvc = cr ? ckv_mirror[t][si] : ring[t][L];
            const float *sinks = wp<float>(t, p + "attn_sinks.weight");
            const int32_t *ix = (const int32_t *)s.idxs_cat;
            if (n_idx == 128) {
                launch_sg(t, (size_t)g.qh * n_idx / 32, ops41sycl::SparseScoreP<512>{n_idx, g.qh, 128, g.hd},
                          (const act_t *)s.q, kvw, kvc, ix, s.attn_w);
                launch_sg(t, g.qh, ops41sycl::SparseSoftmaxP<128>{g.qh}, sinks, ix, s.attn_w);
            } else {
                launch_sg(t, (size_t)(g.qh / 4) * (n_idx / 32), ops41sycl::SparseScoreHG<512, 4>{n_idx, g.qh, 128, g.hd},
                          (const act_t *)s.q, kvw, kvc, ix, s.attn_w);
                launch_sg(t, g.qh, ops41sycl::SparseSoftmaxP<640>{g.qh}, sinks, ix, s.attn_w);
            }
            if (al16(kvw) && al16(kvc)) // block reads: uniform row address per index (2026-11-09: 39 -> 23 us at 640)
                launch_sg(t, (size_t)g.qh * g.hd / 64, ops41sycl::SparseOutJB<512, 1, 16>{n_idx, g.qh, 128}, kvw, kvc,
                          ix, (const float *)s.attn_w, s.of);
            else
                launch_sg(t, (size_t)g.qh * g.hd / 64, ops41sycl::SparseOutJ<512, 2>{n_idx, g.qh, 128}, kvw, kvc, ix,
                          (const float *)s.attn_w, s.of);
        } else
#endif
        { // three launches, same arithmetic order as the one-launch SparseAttn kernel
            const uint16_t *kvw = ring[t][L], *kvc = cr ? ckv_mirror[t][si] : ring[t][L];
            launch(t, (size_t)g.qh * n_idx, 32, ops41sycl::SparseScoreA<Act>{n_idx, g.qh, g.hd, 128},
                   (const act_t *)s.q, kvw, kvc, (const int32_t *)s.idxs_cat, s.attn_w);
            launch(t, g.qh, 8, ops41sycl::SparseSoftmax{n_idx, g.qh}, wp<float>(t, p + "attn_sinks.weight"),
                   (const int32_t *)s.idxs_cat, s.attn_w);
            launch(t, (size_t)g.qh * g.hd, 32, ops41sycl::SparseOut{n_idx, g.qh, g.hd, 128}, kvw, kvc,
                   (const int32_t *)s.idxs_cat, (const float *)s.attn_w, s.of);
        }
        prof("sparse_attn", t);
        trf(L, TT_ATTN_O, t, s.of, (size_t)g.qh * g.hd);
        if (o.small_fast) { // one launch (test_small_v41_device.cpp)
            if (pos < 0 || pos >= max_seq) throw std::runtime_error("position beyond max_seq");
            const float *cb = rope_t(t, yarn, false, pos), *sbp = rope_t(t, yarn, true, pos);
            launch(t, (size_t)g.qh * g.hd, 64, ops41sycl::ToActRopeA<Act>{(unsigned)g.qh, (unsigned)g.hd, 64u, true},
                   (const float *)s.of, s.obuf, cb, sbp);
        } else {
            launch(t, (size_t)g.qh * g.hd, 32, ops41sycl::ToActA<Act>{g.qh * g.hd}, (const float *)s.of, s.obuf);
            rope(t, s.obuf, g.qh, g.hd, pos, yarn, true);
        }
        // grouped output LoRA: 8 groups of 1024 rows, each reads its 4096-slice
        gemv_grouped(t, p + "attn_output_a.weight", s.obuf, s.oa);
        prof("attn_o_a", t);
        tra(L, TT_ATTN_OA, t, s.oa, g.ototal);
        gemv(t, p + "attn_output_b.weight", s.oa, s.ob);
        prof("attn_o_b", t);
    }

    // append one published row to the host mirrors (cards sync lazily)
    void append_row_host(int si, const uint16_t *kv_row, const uint16_t *ik_row) {
        if (h_ckv[si].size() + g.hd > h_ckv[si].capacity() || h_ik[si].size() + 128 > h_ik[si].capacity())
            throw std::runtime_error("compressed cache full (max_seq)");
        h_ckv[si].insert(h_ckv[si].end(), kv_row, kv_row + g.hd); // within capacity: no reallocation
        h_ik[si].insert(h_ik[si].end(), ik_row, ik_row + 128);
        src_len[si]++;
    }
    // bring card t's copy of source si up to date; non-blocking (the host rows
    // are append-only and never move). Pieces stay under 64 MiB.
    void sync_rows(int t, int si) {
        long have = synced[t][si];
        const long want = src_len[si];
        const bool copies = have < want;
        const long step = ((long)64 << 20) / ((long)g.hd * 2);
        while (have < want) {
            const long n = std::min(step, want - have);
            qs[t].memcpy(ckv_mirror[t][si] + (size_t)have * g.hd, h_ckv[si].data() + (size_t)have * g.hd,
                         (size_t)n * g.hd * 2);
            qs[t].memcpy(ik_mirror[t][si] + (size_t)have * 128, h_ik[si].data() + (size_t)have * 128,
                         (size_t)n * 128 * 2);
            have += n;
        }
        if (h2d_wait && (o.tp <= 1 || copies)) twait(t); // tp: no drain when nothing was copied
        synced[t][si] = want;
    }
    void set_cidx(int slot, const std::vector<int32_t> &sel) {
        ++cidx_ver[slot];
        std::copy(sel.begin(), sel.end(), h_cidx[slot][cidx_ver[slot] % 4].begin());
    }
    void sync_cidx(int t, int slot) {
        if (tile_cidx_ver[t][slot] == cidx_ver[slot]) return;
        auto ev = qs[t].memcpy(cidx_mirror[t][slot], h_cidx[slot][cidx_ver[slot] % 4].data(), 512 * 4);
        if (h2d_wait) ev.wait();
        tile_cidx_ver[t][slot] = cidx_ver[slot];
    }

    // compressor publish + index-key append (kv source layers 2/8/14/20)
    void publish(int L, int t, int si, bool yarn) {
        auto &s = sc[t];
        const std::string p = "blk." + std::to_string(L) + ".";
        const int cr = cr_of(L);
        long gpos;
        if (cr == 1) {
            gemv(t, p + "attn_compressor_kv.weight", s.xn, s.cw);
            rmsnorm(t, s.cw, p + "attn_compressor_norm.weight", g.hd, s.latent);
            gpos = pos;
        } else {
            gemv(t, p + "attn_compressor_kv.weight", s.xn, s.cw);
            gemv(t, p + "attn_compressor_gate.weight", s.xn, s.scg);
            const int slot = (int)(pos % 2);
            launch(t, g.hd, 32, ops41sycl::ToF32A<Act>{g.hd}, (const act_t *)s.cw,
                   s.kv_state + (size_t)si * 2 * g.hd + (size_t)slot * g.hd);
            launch(t, g.hd, 32, ops41sycl::ToF32A<Act>{g.hd}, (const act_t *)s.scg,
                   s.score_state + (size_t)si * 2 * g.hd + (size_t)slot * g.hd);
            if (pos % 2 == 0) return; // group not complete yet
            gpos = pos - 1;           // a latent stands for the first token of its group
            if (o.small_fast && g.hd <= 1024)
                launch_local<1024>(t, 32, ops41sycl::CompressPoolP<Act>{2, g.hd},
                                   (const float *)(s.kv_state + (size_t)si * 2 * g.hd),
                                   (const float *)(s.score_state + (size_t)si * 2 * g.hd),
                                   wp<float>(t, p + "attn_compressor_norm.weight"), s.latent);
            else
                launch(t, 1, 1, ops41sycl::CompressPoolA<Act>{2, g.hd},
                       (const float *)(s.kv_state + (size_t)si * 2 * g.hd),
                       (const float *)(s.score_state + (size_t)si * 2 * g.hd),
                       wp<float>(t, p + "attn_compressor_norm.weight"), s.latent);
        }
        // reference order: ik = rope(k_norm(wk * latent)); ckv = rope(latent)
        gemv(t, p + "indexer.attn_k.weight", s.latent, s.kk);
        rmsnorm(t, s.kk, p + "indexer.k_norm.weight", 128, s.kk);
        rope(t, s.kk, 1, 128, gpos, yarn, false);
        rope(t, s.latent, 1, g.hd, gpos, yarn, false);
        // the published rows leave the activation domain here: KV is BF16
        std::vector<act_t> ha(g.hd), hk(128);
        qs[t].memcpy(ha.data(), s.latent, sizeof(act_t) * (size_t)g.hd);
        qs[t].memcpy(hk.data(), s.kk, sizeof(act_t) * 128);
        qs[t].wait();
        std::vector<uint16_t> kvr(g.hd), ikr(128);
        for (int i = 0; i < g.hd; ++i) kvr[i] = ops41::bf16b(Act::rd(ha[i]));
        for (int i = 0; i < 128; ++i) ikr[i] = ops41::bf16b(Act::rd(hk[i]));
        append_row_host(si, kvr.data(), ikr.data());
    }

    // indexer: score every visible compressed row, keep the best 512 (host
    // selection: long serial device kernels trip the driver's hang check)
    void index(int L, int t, int si, bool yarn, long len = -1) { // len: rows of source si (default: src_len)
        auto &s = sc[t];
        const std::string p = "blk." + std::to_string(L) + ".";
        if (len < 0) len = src_len[si];
        std::vector<int32_t> sel(512, -1);
        if (len > 0 && len <= 512) {
            // top-512 of at most 512 visible rows is all of them, whatever the
            // scores (official: topk = min(index_topk, rows), then sorted by
            // position), and with at most 2048 blocks the candidate mask keeps
            // every block. Nothing to compute.
            for (long j = 0; j < len; ++j) sel[j] = (int32_t)j + 128;
            if (L == 20) {
                cand_host.assign(len, 1);
                cand_valid = true;
            }
        } else if (len > 0) {
            sync_rows(t, si); // the scores read this card's index keys
            gemv(t, p + "indexer.attn_q_b.weight", s.qn, s.qi);
            rope(t, s.qi, 32, 128, pos, yarn, false);
            gemv(t, p + "indexer.proj.weight", s.xn, s.wv);
            int64_t l64 = len;
            qs[t].memcpy(s.lens, &l64, 8);
            const int T_ = (int)((len + 31) / 32 * 32);
            launch(t, (size_t)T_, 32, ops41sycl::IndexerScoreA<Act>{32, 128, T_, 1}, (const act_t *)s.qi,
                   (const uint16_t *)ik_mirror[t][si], (const act_t *)s.wv, (const int64_t *)s.lens,
                   s.score);
            std::vector<float> hs(len);
            qs[t].memcpy(hs.data(), s.score, (size_t)len * 4).wait();
            if (L == 20) { // official select_candidate_blocks (block 8, top 2048, newest pinned)
                const int bs = 8, tb = 2048;
                const int nb = (int)((len + bs - 1) / bs);
                std::vector<float> bsc(nb, -INFINITY);
                for (long j = 0; j < len; ++j) bsc[j / bs] = std::max(bsc[j / bs], hs[j]);
                bsc[(len - 1) / bs] = INFINITY;
                std::vector<int> ord(nb);
                for (int i = 0; i < nb; ++i) ord[i] = i;
                const int tk = std::min(tb, nb);
                std::partial_sort(ord.begin(), ord.begin() + tk, ord.end(), [&](int a, int b) {
                    return bsc[a] > bsc[b] || (bsc[a] == bsc[b] && a < b);
                });
                cand_host.assign(len, 0);
                for (int i = 0; i < tk; ++i)
                    if (bsc[ord[i]] > -INFINITY)
                        for (long j = (long)ord[i] * bs; j < std::min<long>((long)(ord[i] + 1) * bs, len); ++j)
                            cand_host[j] = 1;
                cand_valid = true;
            } else if (L > 20) {
                if (cand_valid) {
                    for (long j = 0; j < len && j < (long)cand_host.size(); ++j)
                        if (!cand_host[j]) hs[j] = -INFINITY;
                } else if (len > 2048 * 8) {
                    throw std::runtime_error("candidate mask missing (layer 20 not in range) beyond 16384 rows");
                }
            }
            const int nk = (int)std::min<long>(512, len);
            std::vector<int32_t> ord(len);
            for (long j = 0; j < len; ++j) ord[j] = (int32_t)j;
            std::partial_sort(ord.begin(), ord.begin() + nk, ord.end(), [&](int32_t a, int32_t b) {
                return hs[a] > hs[b] || (hs[a] == hs[b] && a < b);
            });
            std::sort(ord.begin(), ord.begin() + nk);
            for (int i = 0; i < nk; ++i) sel[i] = ord[i] + 128;
        }
        set_cidx(index_slot(L), sel);
    }

    // index() for len > 512 on card t alone (tp, o.dev_index): the same scores, then the
    // candidate blocks (layer 20) and the top-512 by TopKSelP straight into this card's list.
    // Every card holds the indexer weights and its own keys, so each picks for itself.
    // OWN_TOPK_Q, where the scores and masks are 8-aligned (per-token strides max_seq + 64)
    bool qsel_ok() const { return o.topk_q && max_seq % 8 == 0; }
    long dcand_n[TILES] = {};
    bool dcand_ok[TILES] = {};
    // out: the list's destination (multi-token steps: one list per token; the token's own layer-20 mask in
    // s.cand, same length, so layers past 20 always mask); default this card's list for the slot
    // IndexerScoreBMR<R> for m tokens (token t: lens[t] rows, query qi + t * qsz, weights wv + t * wsz, scores
    // sco + t * ssz); lens[t] <= 0 skips the token
    void idx_score_r(int c, unsigned R, int m, const long *lens, const act_t *qi, const act_t *wv, const uint16_t *ik,
                     float *sco, size_t qsz, size_t wsz, size_t ssz, bool rmaj = false) {
        constexpr size_t WG = 128;
        long lmax = 0;
        for (int i = 0; i < m; ++i) lmax = std::max(lmax, lens[i]);
        auto go = [&](auto rc, auto bc) {
            constexpr int RR = decltype(rc)::value;
            using KS = std::conditional_t<decltype(bc)::value, ops41sycl::IndexerScoreBMS<Act, RR>,
                                          ops41sycl::IndexerScoreBMR<Act, RR>>;
            KS k{};
            int li[MTX] = {};
            for (int i = 0; i < m; ++i) li[i] = lens[i] > 0 ? (int)lens[i] : 0;
            k.lens = lens_arg(c, li, (unsigned)m);
            k.m = (unsigned)m;
            k.gpt = (unsigned)((((lmax + 31) / 32 * 32) + WG * RR - 1) / (WG * RR));
            k.qs = qsz, k.ws = wsz, k.ss = ssz;
            k.rmaj = rmaj ? 1u : 0u;
            auto e = qs[c].submit([&](sycl::handler &hh) {
                sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
                hh.parallel_for(sycl::nd_range<1>((size_t)m * k.gpt * WG, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    k(it, qi, ik, wv, sco, &lt[0]);
                });
            });
            kev(c, kname<KS>(), e);
        };
        if (o.idx_bc) {
            if (R == 4) go(std::integral_constant<int, 4>{}, std::true_type{});
            else go(std::integral_constant<int, 2>{}, std::true_type{});
        } else if (R == 4) go(std::integral_constant<int, 4>{}, std::false_type{});
        else go(std::integral_constant<int, 2>{}, std::false_type{});
    }
    // OWN_IDX_DUMP (diagnostic, idxfilt-0): card t's index inputs of layer L's first one-token step with at least
    // idx_dump_min rows into <prefix>.L<L>.bin: int64 L, len, sizeof(act_t); the query (32 x 128 act_t, after rope),
    // the head weights (32 act_t), the key rows [0, len) (len x 128 BF16 words). The host waits for the card here.
    bool idx_dumped[64] = {};
    void idx_dump_layer(int L, int t, int si, long len) {
        idx_dumped[L] = true;
        auto &s = sc[t];
        std::vector<act_t> hq(32 * 128), hw(32);
        std::vector<uint16_t> hk((size_t)len * 128);
        qs[t].wait();
        qs[t].memcpy(hq.data(), s.qi, hq.size() * sizeof(act_t));
        qs[t].memcpy(hw.data(), s.wv, hw.size() * sizeof(act_t));
        qs[t].memcpy(hk.data(), ik_mirror[t][si], hk.size() * 2).wait();
        const std::string fn = std::string(o.idx_dump) + ".L" + std::to_string(L) + ".bin";
        FILE *f = std::fopen(fn.c_str(), "wb");
        if (!f) throw std::runtime_error("OWN_IDX_DUMP: cannot write " + fn);
        const int64_t h[3] = {L, len, (int64_t)sizeof(act_t)};
        std::fwrite(h, 8, 3, f);
        std::fwrite(hq.data(), sizeof(act_t), hq.size(), f);
        std::fwrite(hw.data(), sizeof(act_t), hw.size(), f);
        std::fwrite(hk.data(), 2, hk.size(), f);
        std::fclose(f);
        std::fprintf(stderr, "OWN_IDX_DUMP: layer %d, %ld rows -> %s\n", L, len, fn.c_str());
    }
    void dev_index(int L, int t, int si, bool yarn, long len, int32_t *out = nullptr) {
        auto &s = sc[t];
        const std::string p = "blk." + std::to_string(L) + ".";
        const int slot = index_slot(L);
        sync_rows(t, si);
        gemv(t, p + "indexer.attn_q_b.weight", s.qn, s.qi);
        rope(t, s.qi, 32, 128, cpos(t), yarn, false);
        gemv(t, p + "indexer.proj.weight", s.xn, s.wv);
        if (o.idx_dump && t == 0 && L <= 20 && !idx_dumped[L] && len >= o.idx_dump_min) idx_dump_layer(L, t, si, len);
        const int T_ = (int)((len + 31) / 32 * 32);
        // OWN_IDX_CAND: past layer 20 with the step's mask over all rows and more rows than candidates, only the
        // candidate rows are scored and selected (the others are -inf in the masked select)
        const bool cc = o.idx_cand && o.score_b && L > 20 && !out && dcand_ok[t] && dcand_n[t] == len &&
                        len > 2048L * 8 && !o.dev_index_check;
        if (cc) {
            using KS = ops41sycl::IndexerScoreBC<Act>;
            constexpr size_t WG = 128;
            const KS k{{(int)len, T_}};
            const act_t *qi = s.qi, *wv = s.wv;
            const uint16_t *ik = ik_mirror[t][si];
            const int32_t *bl = s.blist;
            float *sco = s.score;
            auto e = qs[t].submit([&](sycl::handler &hh) {
                sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
                hh.parallel_for(sycl::nd_range<1>((size_t)2048 * 8, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    k(it, qi, ik, wv, sco, bl, &lt[0]);
                });
            });
            kev(t, kname<KS>(), e);
            int32_t *dst = cidx_mirror[t][slot];
            using KC = ops41sycl::TopKSelC;
            constexpr size_t SLMC = (size_t)KC::NSG * 256 + 8;
            if (qsel_ok())
                launch_local<SLMC>(t, KC::WG, ops41sycl::TopKSelCQ<16>{(int)len, 512, 128, 512}, (const float *)s.score,
                                   (const uint8_t *)s.cand, (const int32_t *)s.blist, dst);
            else
                launch_local<SLMC>(t, KC::WG, KC{(int)len, 512, 128, 512, 8, o.topk_r}, (const float *)s.score,
                                   (const uint8_t *)s.cand, (const int32_t *)s.blist, dst);
            tile_cidx_ver[t][slot] = cidx_ver[slot];
            if (o.idx_cand == 2) idx_cand_check(L, t, si, len, dst);
            return;
        }
        float *sco = s.score; // the scores the selects read (idxsplit-2: every card's rows, gathered in the arena)
        if (o.score_b && (o.idx_r == 2 || o.idx_r == 4)) { // the same sums, R rows per item
            idx_score_r(t, o.idx_r, 1, &len, s.qi, s.wv, ik_mirror[t][si], s.score, 0, 0, 0);
        } else if (o.score_b && ixd_on(t, len, out)) { // idxsplit-2: this card's rows, then every card's (ixd_score)
            if (dtk_on(L, len)) return dtk_index(L, t, si, len, T_, slot); // dtopk-1: candidates, not every card's scores
            sco = ixd_score(t, si, len, T_);
        } else if (o.score_b) { // the same sums, keys read once (IndexerScoreB)
            using KS = ops41sycl::IndexerScoreB<Act>;
            constexpr size_t WG = 128;
            const size_t n = ((size_t)T_ + WG - 1) / WG * WG;
            const KS k{(int)len, T_};
            const act_t *qi = s.qi, *wv = s.wv;
            const uint16_t *ik = ik_mirror[t][si];
            float *sco = s.score;
            auto e = qs[t].submit([&](sycl::handler &hh) {
                sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
                hh.parallel_for(sycl::nd_range<1>(n, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    k(it, qi, ik, wv, sco, &lt[0]);
                });
            });
            kev(t, kname<KS>(), e);
        } else {
            qs[t].fill(s.lens, (int64_t)len, 1);
            launch(t, (size_t)T_, 32, ops41sycl::IndexerScoreA<Act>{32, 128, T_, 1}, (const act_t *)s.qi,
                   (const uint16_t *)ik_mirror[t][si], (const act_t *)s.wv, (const int64_t *)s.lens, s.score);
        }
        using KR = ops41sycl::TopKSelP<false>;
        if (L == 20) { // official select_candidate_blocks (block 8, top 2048, newest pinned)
            dev_sel_blocks(t, len, (const float *)sco, (int32_t *)s.blist, s.cand); // blist: OWN_IDX_CAND (else null)
            dcand_n[t] = len;
            dcand_ok[t] = true;
        }
        const bool mask = L > 20 && (out || dcand_ok[t]);
        if (L > 20 && !out && !dcand_ok[t] && len > 2048 * 8)
            throw std::runtime_error("candidate mask missing (layer 20 not in range) beyond 16384 rows");
        int32_t *dst = out ? out : cidx_mirror[t][slot];
        const KR kr{(int)len, 512, 128, 512, mask ? (int)(out ? len : dcand_n[t]) : 0, 0, 0};
        const uint8_t *cin = mask ? (const uint8_t *)s.cand : (const uint8_t *)nullptr;
        dev_sel_rows(t, kr, (const float *)sco, cin, dst);
        if (!out) tile_cidx_ver[t][slot] = cidx_ver[slot]; // the list is on the card: nothing for sync_cidx to copy
        if (o.dev_index_check) dev_index_check(L, t, len, mask, dst);
    }
    // dev_index's selects over all rows of one token (also dtopk-1's check, into its shadow buffers): the block select of
    // layer 20 (marks into cand, the flagged blocks into blist when not null) ...
    void dev_sel_blocks(int t, long len, const float *sco, int32_t *blist, uint8_t *cand) {
        using KB = ops41sycl::TopKSelP<true>;
        constexpr size_t SLM = (size_t)KB::NSG * 256 + 8;
        const int nb = (int)((len + 7) / 8);
        // (TopKSelR<true>, the block select by ranges, measured slower: test_topk_r, round 18 e86)
        const KB kb{nb, 2048, 0, 0, 0, 8, (int)len};
        if (qsel_ok() && nb > 2048 && ops41sycl::qsel_span(nb) <= 16)
            launch_local<SLM>(t, KB::WG, ops41sycl::TopKSelBQ<16>{kb}, (const float *)sco, (const uint8_t *)nullptr,
                              (int32_t *)blist, cand);
        else if (qsel_ok() && nb > 2048 && ops41sycl::qsel_span(nb) <= 32)
            launch_local<SLM>(t, KB::WG, ops41sycl::TopKSelBQ<32>{kb}, (const float *)sco, (const uint8_t *)nullptr,
                              (int32_t *)blist, cand);
        else if (qsel_ok() && o.topk_m && nb > 2048)
            topk_mb(t, kb, (const float *)sco, (int32_t *)blist, cand);
        else
            launch_local<SLM>(t, KB::WG, kb, (const float *)sco, (const uint8_t *)nullptr, (int32_t *)blist, cand);
    }
    // ... and the rows' top 512 (kr: kr.n = the token's rows; cin: the layer-20 mask past layer 20, else null)
    void dev_sel_rows(int t, const ops41sycl::TopKSelP<false> &kr, const float *sco, const uint8_t *cin, int32_t *dst) {
        using KR = ops41sycl::TopKSelP<false>;
        constexpr size_t SLM = (size_t)KR::NSG * 256 + 8;
        const long len = kr.n;
        const int qc = qsel_ok() && len >= 4096 ? ops41sycl::qsel_span((int)len) : 0;
        if (qc && qc <= 16) launch_local<SLM>(t, KR::WG, ops41sycl::TopKSelQ<16>{kr}, (const float *)sco, cin, dst, (uint8_t *)nullptr);
        else if (qc && qc <= 32) launch_local<SLM>(t, KR::WG, ops41sycl::TopKSelQ<32>{kr}, (const float *)sco, cin, dst, (uint8_t *)nullptr);
        else if (qc && qc <= 64) launch_local<SLM>(t, KR::WG, ops41sycl::TopKSelQ<64>{kr}, (const float *)sco, cin, dst, (uint8_t *)nullptr);
        else if (qc && qc <= 96) launch_local<SLM>(t, KR::WG, ops41sycl::TopKSelQ<96>{kr}, (const float *)sco, cin, dst, (uint8_t *)nullptr);
        else if (qc && o.topk_m) topk_mr(t, kr, (const float *)sco, cin, dst);
        else if (o.topk_r)
            launch_local<SLM>(t, KR::WG, ops41sycl::TopKSelR<false>{kr}, (const float *)sco, cin, dst, (uint8_t *)nullptr);
        else
            launch_local<SLM>(t, KR::WG, kr, (const float *)sco, cin, dst, (uint8_t *)nullptr);
    }
    // ---- idxsplit-2 (OWN_IDX_DSPLIT, opt-in; /home/steve/dsv41-work/idxsplit/README.md section 8) -------------------------
    // One-token steps (dev_index, not the candidate-only layers past 20): from o.idx_dsplit_min rows each card scores its
    // rows [r0, r1) of the token (ixd_bounds: shares of 32-row multiples in card order, the same on every card: T_ is) into
    // the arena (xscD + row), an XchgPull (mode 0, nslot 1) copies every peer's rows to the same offsets, and the selects
    // (unchanged: TopKSelBQ / TopKSelP<true> at layer 20, the rows' select at every layer) read all rows there.
    // Bits: the share is IndexerScoreB's own launch (the same struct and kernel) with the key rows and scores moved by r0
    // rows and len / T_ as the share's: item j' scores row r0 + j' from the same query, weights and key row with the same
    // sums (IndexerScoreB::run per row), rows [len, T_) get -inf as before (len' = min(len, r1) - r0, T_' = r1 - r0, r1 <=
    // T_). The pull copies bytes. So the selects read the scores dev_index wrote before, bit for bit (OWN_IDX_DSPLIT_CHECK
    // compares every row with the full launch's).
    // Reuse: a card rewrites its rows at the next split layer (>= 4 layers later); each peer copied them in this layer's
    // pull, before raising its flag of this layer's output-a exchange, which this card waits for first (XchgPull's rule).
    // The exchange numbers stay the same on every card (ixd_on depends on len, options and px_q only: the same on all).
    bool ixd_on(int t, long len, const int32_t *out) const {
        return (o.idx_dsplit & 1u) && o.tp > 1 && !out && len >= o.idx_dsplit_min && !o.dev_index_check && !px_q[t] && xscD;
    }
    void ixd_bounds(long T_, unsigned *b0, unsigned *b1) const {
        const unsigned T = (unsigned)T_, per = ((T + (unsigned)o.tp - 1) / (unsigned)o.tp + 31u) / 32u * 32u;
        for (int d = 0; d < 6; ++d) {
            b0[d] = b1[d] = 0;
            if (d >= o.tp) continue;
            b0[d] = std::min(T, (unsigned)d * per);
            b1[d] = std::min(T, (unsigned)(d + 1) * per);
        }
    }
    // (gather false, dtopk-1: this card's rows only, no pull; the same launch)
    float *ixd_score(int t, int si, long len, int T_, bool gather = true) {
        auto &s = sc[t];
        float *sco = xarena[t] + xscD;
        unsigned b0[6], b1[6];
        ixd_bounds(T_, b0, b1);
        const unsigned r0 = b0[t], r1 = b1[t];
        if (r1 > r0) {
            using KS = ops41sycl::IndexerScoreB<Act>;
            constexpr size_t WG = 128;
            const int Tp = (int)(r1 - r0), lp = (int)std::clamp<long>(len - (long)r0, 0, Tp);
            const size_t n = ((size_t)Tp + WG - 1) / WG * WG;
            const KS k{lp, Tp};
            const act_t *qi = s.qi, *wv = s.wv;
            const uint16_t *ik = ik_mirror[t][si] + (size_t)r0 * 128;
            float *so = sco + r0;
            auto e = qs[t].submit([&](sycl::handler &hh) {
                sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
                hh.parallel_for(sycl::nd_range<1>(n, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    k(it, qi, ik, wv, so, &lt[0]);
                });
            });
            kev(t, kname<KS>(), e);
        }
        if (!gather) return sco;
        ixd_pull(t, (unsigned)xscD, 0u, 1u, b0, b1);
        ++ixd_calls[t];
        if (o.idx_dsplit_check) ixd_check(t, si, len, T_);
        return sco;
    }
    // XchgPull (mode 0) of every card's rows [b0[d], b1[d]) of nslot slots (stride floats apart) at arena offset off, on
    // the card's queue (as xchg's pull)
    void ixd_pull(int c, unsigned off, unsigned stride, unsigned nslot, const unsigned *b0, const unsigned *b1) {
#ifndef OWN41_ACT_BF16
        if (px_q[c] || o.xll) throw std::runtime_error("OWN_IDX_DSPLIT: the pull runs on the card's queue only");
        float *P[6] = {};
        for (int d = 0; d < o.tp; ++d) P[d] = (float *)xpeer[c][d];
        const uint32_t seq = ++xseq[c];
        ops41sycl::XchgPull x{o.tp, c, off, stride, nslot, {}, {}, seq, XSPIN, 0};
        x.lb = o.xpull_lb ? 1 : 0;
        size_t nv = 0;
        for (int d = 0; d < 6; ++d) x.b0[d] = b0[d], x.b1[d] = b1[d];
        for (int d = 0; d < o.tp; ++d) {
            if ((b1[d] - b0[d]) % 4 || b0[d] % 4) throw std::runtime_error("OWN_IDX_DSPLIT: rows not multiples of 4");
            if (d != c) nv += (size_t)nslot * ((x.b1[d] - x.b0[d]) / 4);
        }
        const size_t nwg = std::clamp<size_t>((nv + 511) / 512, 4, 64);
        float *p0 = P[0], *p1 = P[1], *p2 = P[2], *p3 = P[3], *p4 = P[4], *p5 = P[5];
        uint32_t *err = xerr[c];
        if (tl_on[c]) tl_x[c] = {(int16_t)-1, (int16_t)-1, (int8_t)0};
        const sycl::nd_range<1> xr(nwg * 256, 256);
        auto e = o.xpull_grf == 128 ? qs[c].parallel_for(xr, XPullK128{x, p0, p1, p2, p3, p4, p5, err})
                                    : qs[c].submit([&](sycl::handler &hh) {
                                          hh.parallel_for(xr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                                              x(it, p0, p1, p2, p3, p4, p5, err);
                                          });
                                      });
        kev(c, kname<ops41sycl::XchgPull>(), e);
#else
        (void)c, (void)off, (void)stride, (void)nslot, (void)b0, (void)b1;
        throw std::runtime_error("OWN_IDX_DSPLIT: f32 build only");
#endif
    }
    // OWN_IDX_DSPLIT_CHECK: the full launch (dev_index's IndexerScoreB) into s.score, every row [0, T_) compared bitwise
    // with the gathered ones on the card (ixd_cmp: no host wait, so the traced steps, which one host thread submits card
    // after card, do not stall a card's exchange on a peer not yet submitted; the total is read at the end)
    void ixd_check(int t, int si, long len, int T_) {
        auto &s = sc[t];
        using KS = ops41sycl::IndexerScoreB<Act>;
        constexpr size_t WG = 128;
        const size_t n = ((size_t)T_ + WG - 1) / WG * WG;
        const KS k{(int)len, T_};
        const act_t *qi = s.qi, *wv = s.wv;
        const uint16_t *ik = ik_mirror[t][si];
        float *so = s.score;
        qs[t].submit([&](sycl::handler &hh) {
            sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
            hh.parallel_for(sycl::nd_range<1>(n, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                k(it, qi, ik, wv, so, &lt[0]);
            });
        });
        ixd_cmp(t, s.score, xarena[t] + xscD, (size_t)T_);
        ++ixd_chk[t];
        ixd_rows[t] += T_;
    }
    // the rows [0, T) of a and b compared bit for bit on card c's queue; the differing ones counted into ixd_cnt[c][0]
    void ixd_cmp(int c, const float *a, const float *b, size_t T) {
        if (!ixd_cnt[c] || !T) return;
        const uint32_t *ua = (const uint32_t *)a, *ub = (const uint32_t *)b;
        uint32_t *cnt = ixd_cnt[c];
        qs[c].parallel_for(sycl::nd_range<1>((T + 255) / 256 * 256, 256), [=](sycl::nd_item<1> it) {
            const size_t j = it.get_global_linear_id();
            if (j < T && ua[j] != ub[j])
                sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                 sycl::access::address_space::global_space>(cnt[0]).fetch_add(1u);
        });
    }
    // ---- dtopk-1 (OWN_IDX_DTOPK, opt-in; /home/steve/dsv41-work/dtopk/README.md) -----------------------------------------
    // idxsplit-2's one-token layers (ixd_on) without gathering every card's scores. Each card scores its rows [r0, r1)
    // as before (ixd_score's launch, gather false), then
    //  (1) keeps the top 512 of its rows below len (TopKSelD1<16>: gr work-groups of 16,384 rows; past layer 20 with
    //      the layer-20 mask, as the masked select) and at layer 20 also the top 2,048 of its blocks of 8 rows
    //      (TopKSelDB1<8>: gb work-groups of 8,192 blocks; the newest block +inf on its share only; every card zeroes its
    //      whole mask s.cand[0, len) in this launch), as (value, global index) pairs in its chunk of the arena's
    //      candidate area (xscK + c u: [row values | row indices | block values | block indices], nr / nb pairs each);
    //  (2) one XchgPull (mode 0, nslot 1) copies every card's chunk [d u, (d + 1) u) to every card;
    //  (3) merges the tp x nb block candidates (layer 20: TopKSelDQB -> s.blist, the kept rows' flags in s.cand) and the
    //      tp x nr row candidates (TopKSelDQ -> the slot's list), each one work-group (qsel_span of the count <= 96).
    // Same bits: sycl_v41.hpp "dtopk-1" (the exactness argument; the README has it in full). Layer 20 runs this only past
    // 2,048 blocks (len > 16,384: below that every block is kept, and dev_index's own path, with the gather, stays).
    // The geometry (shares, groups, chunk size u) comes from T_ and the options only: the same on every card, so every
    // card runs one pull per such layer (the same exchange count as idxsplit-2) with the same rows.
    // Reuse: a card writes its chunk at a later layer of this kind only (>= 4 layers on); every peer copied the chunk in
    // this layer's pull before raising its flag of this layer's later exchanges, which this card waits for first
    // (XchgPull's rule, as the score rows). The chunk layout changes with T_ between layers; a card's own writes and its
    // pull's writes land in its own arena only, after those exchanges, and peers read only the writer's own chunk.
    // OWN_IDX_DTOPK=2: also idxsplit-2's gather (a second pull, xscD) and the unchanged selects (dev_sel_blocks /
    // dev_sel_rows) into shadow buffers, compared bitwise on the card (dtk_cmp; no host wait), counts read at exit.
    static constexpr int DTK_K = 512, DTK_KB = 2048;
    using DtkR1 = ops41sycl::TopKSelD1<16>; // 16,384 rows per work-group
    using DtkB1 = ops41sycl::TopKSelDB1<8>; // 8,192 blocks (65,536 rows) per work-group
    struct DtkGeo {
        unsigned b0[6], b1[6]; // the score shares (ixd_bounds)
        unsigned per = 0;      // the largest share's rows
        int gr = 0, gb = 0;    // stage 1's work-groups per card: rows, blocks (0 without blocks)
        unsigned nr = 0, nb = 0, u = 0; // pairs per card: rows (gr x 512), blocks (gb x 2048); chunk floats (2 nr + 2 nb)
    };
    DtkGeo dtk_geo(int T_, bool blocks) const {
        DtkGeo q{};
        ixd_bounds(T_, q.b0, q.b1);
        for (int d = 0; d < o.tp; ++d) q.per = std::max(q.per, q.b1[d] - q.b0[d]);
        q.gr = std::max(1, (int)((q.per + DtkR1::R - 1) / DtkR1::R));
        q.nr = (unsigned)q.gr * DTK_K;
        if (blocks) {
            const unsigned pb = (q.per + 7) / 8;
            q.gb = std::max(1, (int)((pb + DtkB1::R - 1) / DtkB1::R));
            q.nb = (unsigned)q.gb * DTK_KB;
        }
        q.u = 2 * q.nr + 2 * q.nb;
        return q;
    }
    // (with ixd_on) from idx_dtopk_min rows: layers 2 / 8 / 14 and past 20, layer 20 past 2,048 blocks; depends on len and
    // the options only (the same on every card)
    bool dtk_on(int L, long len) const {
        return o.idx_dtopk && xscK && len >= o.idx_dtopk_min && (L != 20 || (len + 7) / 8 > DTK_KB);
    }
    void dtk_index(int L, int t, int si, long len, int T_, int slot) {
        auto &s = sc[t];
        const bool l20 = L == 20;
        const bool mask = L > 20 && dcand_ok[t]; // (dev_index's rule with out == nullptr)
        if (L > 20 && !dcand_ok[t] && len > 2048 * 8)
            throw std::runtime_error("candidate mask missing (layer 20 not in range) beyond 16384 rows");
        int32_t *dst = cidx_mirror[t][slot];
        const DtkGeo q = dtk_geo(T_, l20);
        if (q.u > dtk_umax) throw std::runtime_error("OWN_IDX_DTOPK: more rows than the candidate area was made for");
        const float *sco = ixd_score(t, si, len, T_, false); // this card's rows (xscD + row)
        const unsigned r0 = q.b0[t], r1 = q.b1[t];
        const int lp = (int)std::clamp<long>(len - (long)r0, 0, (long)(r1 - r0)); // its rows below len
        float *kb = xarena[t] + xscK, *mine = kb + (size_t)t * q.u;
        constexpr size_t SLM = (size_t)DtkR1::NSG * 256 + 8;
        const int cn = mask ? (int)std::clamp<long>(dcand_n[t] - (long)r0, 0, lp) : 0; // its rows under the mask
        launch_local_g<SLM>(t, (size_t)q.gr, DtkR1::WG, DtkR1{{lp, DTK_K, 0, 0, cn, 0, 0}, (int)r0}, sco + r0,
                            mask ? (const uint8_t *)(s.cand + r0) : (const uint8_t *)nullptr, mine, mine + q.nr);
        if (l20) {
            const int nbl = (lp + 7) / 8, bb0 = (int)(r0 / 8), last = (int)((len + 7) / 8) - 1;
            const int newest = last >= bb0 && last < bb0 + nbl ? last - bb0 : -1;
            launch_local_g<SLM>(t, (size_t)q.gb, DtkB1::WG, DtkB1{{nbl, DTK_KB, 0, 0, 0, 8, lp}, bb0, newest, (int)len},
                                sco + r0, mine + 2 * q.nr, mine + 2 * q.nr + q.nb, s.cand);
        }
        unsigned c0[6] = {}, c1[6] = {};
        for (int d = 0; d < o.tp; ++d) c0[d] = (unsigned)d * q.u, c1[d] = (unsigned)(d + 1) * q.u;
        ixd_pull(t, (unsigned)xscK, 0u, 1u, c0, c1);
        if (l20) {
            dtk_merge_blocks(t, q, len, (int32_t *)s.blist, s.cand); // blist: OWN_IDX_CAND (else null)
            dcand_n[t] = len;
            dcand_ok[t] = true;
        }
        dtk_merge_rows(t, q, dst);
        tile_cidx_ver[t][slot] = cidx_ver[slot]; // the list is on the card: nothing for sync_cidx to copy
        ++ixd_calls[t];
        ++dtk_calls[t];
        if (l20) ++dtk_blk[t];
        if (o.idx_dtopk == 2) dtk_check(L, t, si, len, T_, mask, dst);
    }
    // (3) one work-group over the tp x nr row candidates: the list (+128, then -1 up to 512)
    void dtk_merge_rows(int t, const DtkGeo &q, int32_t *dst, const float *base = nullptr) { // (base: dtopk-2's token area)
        constexpr size_t SLM = (size_t)DtkR1::NSG * 256 + 8;
        const int n = o.tp * (int)q.nr, qc = ops41sycl::qsel_span(n);
        const float *kb = base ? base : xarena[t] + xscK, *cv = kb, *ci = kb + q.nr;
        auto go = [&](auto mc) {
            constexpr int M = decltype(mc)::value;
            launch_local<SLM>(t, 1024, ops41sycl::TopKSelDQ<M>{n, (int)q.nr, q.u, DTK_K, 128, 512}, cv, ci, dst);
        };
        if (qc <= 16) go(std::integral_constant<int, 16>{});
        else if (qc <= 32) go(std::integral_constant<int, 32>{});
        else if (qc <= 64) go(std::integral_constant<int, 64>{});
        else if (qc <= 96) go(std::integral_constant<int, 96>{});
        else throw std::runtime_error("OWN_IDX_DTOPK: more row candidates than one work-group holds");
    }
    // (3) layer 20: one work-group over the tp x nb block candidates: the kept rows' flags, the block list
    void dtk_merge_blocks(int t, const DtkGeo &q, long len, int32_t *blist, uint8_t *cand, const float *base = nullptr) {
        constexpr size_t SLM = (size_t)DtkR1::NSG * 256 + 8;
        const int n = o.tp * (int)q.nb, qc = ops41sycl::qsel_span(n);
        const float *kb = base ? base : xarena[t] + xscK, *cv = kb + 2 * q.nr, *ci = kb + 2 * q.nr + q.nb;
        auto go = [&](auto mc) {
            constexpr int M = decltype(mc)::value;
            launch_local<SLM>(t, 1024, ops41sycl::TopKSelDQB<M>{n, (int)q.nb, q.u, DTK_KB, (int)len}, cv, ci, blist, cand);
        };
        if (qc <= 16) go(std::integral_constant<int, 16>{});
        else if (qc <= 32) go(std::integral_constant<int, 32>{});
        else if (qc <= 64) go(std::integral_constant<int, 64>{});
        else if (qc <= 96) go(std::integral_constant<int, 96>{});
        else throw std::runtime_error("OWN_IDX_DTOPK: more block candidates than one work-group holds");
    }
    // OWN_IDX_DTOPK=2: idxsplit-2's gather of every card's score rows (a second pull: the same on every card) and the
    // unchanged selects into the shadow list / block list / marks, compared with dtopk-1's on the card
    void dtk_check(int L, int t, int si, long len, int T_, bool mask, const int32_t *dst) {
        auto &s = sc[t];
        unsigned b0[6], b1[6];
        ixd_bounds(T_, b0, b1);
        ixd_pull(t, (unsigned)xscD, 0u, 1u, b0, b1);
        if (o.idx_dsplit_check) ixd_check(t, si, len, T_);
        const float *sco = xarena[t] + xscD;
        const bool l20 = L == 20;
        int32_t *bl2 = l20 && s.blist ? dtk_bl2[t] : nullptr; // (as dtopk-1: a block list only with OWN_IDX_CAND)
        if (l20) dev_sel_blocks(t, len, sco, bl2, dtk_cd2[t]);
        const ops41sycl::TopKSelP<false> kr{(int)len, 512, 128, 512, mask ? (int)dcand_n[t] : 0, 0, 0};
        dev_sel_rows(t, kr, sco, mask ? (const uint8_t *)s.cand : (const uint8_t *)nullptr, dtk_l2[t]);
        dtk_cmp(t, dst, dtk_l2[t], bl2 ? (const int32_t *)s.blist : nullptr, bl2, l20 ? (const uint8_t *)s.cand : nullptr,
                l20 ? (const uint8_t *)dtk_cd2[t] : nullptr, l20 ? len : 0);
        ++dtk_chk[t];
        if (l20) ++dtk_chkb[t];
    }
    // one work-group on card c: the lists la / lb (512 entries), the block lists ba / bb (null: none; the count, then
    // that many blocks) and the marks ca / cb (ncand bytes); dtk_cnt[c]: [0] lists compared, [1] lists differing, [2]
    // layer-20 results (block list + marks) compared, [3] differing
    void dtk_cmp(int c, const int32_t *la, const int32_t *lb, const int32_t *ba, const int32_t *bb, const uint8_t *ca,
                 const uint8_t *cb, long ncand, uint32_t *cnts = nullptr) {
        uint32_t *cnt = cnts ? cnts : dtk_cnt[c]; // (dtopk-2's check: its own counts)
        if (!cnt) return;
        const uint32_t blk = (ba || ca) ? 1u : 0u;
        qs[c].parallel_for(sycl::nd_range<1>(1024, 1024), [=](sycl::nd_item<1> it) {
            auto g = it.get_group();
            const int lid = (int)it.get_local_linear_id();
            uint32_t dl = 0, db = 0;
            for (int i = lid; i < 512; i += 1024) dl += la[i] != lb[i] ? 1u : 0u;
            if (ba) {
                const int32_t na = ba[0], nb = bb[0];
                if (lid == 0 && na != nb) db += 1u;
                const int m = sycl::clamp(na, 0, 2048);
                for (int i = lid; i < m; i += 1024) db += ba[1 + i] != bb[1 + i] ? 1u : 0u;
            }
            if (ca)
                for (long j = lid; j < ncand; j += 1024) db += ca[j] != cb[j] ? 1u : 0u;
            dl = sycl::reduce_over_group(g, dl, sycl::plus<uint32_t>());
            db = sycl::reduce_over_group(g, db, sycl::plus<uint32_t>());
            if (lid == 0) {
                using A = sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                           sycl::access::address_space::global_space>;
                A(cnt[0]).fetch_add(1u);
                A(cnt[1]).fetch_add(dl ? 1u : 0u);
                A(cnt[2]).fetch_add(blk);
                A(cnt[3]).fetch_add(blk && db ? 1u : 0u);
            }
        });
    }
    // at exit (the destructor, queues drained): layers by candidates per card; OWN_IDX_DTOPK=2: the check's counts
    void dtk_report() {
        long n = 0, bad = 0;
        bool lost = false;
        for (int c = 0; c < o.tp; ++c) {
            std::fprintf(stderr, "OWN_IDX_DTOPK=%u: card %d: %ld one-token index layers by candidates (%ld with layer 20's "
                                 "blocks)", o.idx_dtopk, c, dtk_calls[c], dtk_blk[c]);
            if (o.idx_dtopk == 2) {
                uint32_t h[4] = {};
                try {
                    if (dtk_cnt[c]) qs[c].memcpy(h, dtk_cnt[c], sizeof h).wait();
                    else lost = true;
                } catch (...) {
                    lost = true;
                }
                std::fprintf(stderr, "; check: %u lists compared (%ld made), %u differ; %u layer-20 block lists + marks "
                                     "compared (%ld made), %u differ", h[0], dtk_chk[c], h[1], h[2], dtk_chkb[c], h[3]);
                if ((long)h[0] != dtk_chk[c] || (long)h[2] != dtk_chkb[c]) lost = true; // (a comparison never ran)
                n += (long)h[0] + (long)h[2];
                bad += (long)h[1] + (long)h[3];
            }
            std::fprintf(stderr, "\n");
        }
        if (o.idx_dtopk == 2)
            std::fprintf(stderr, "OWN_IDX_DTOPK=2 check: %ld lists compared, %ld differ -> %s\n", n, bad,
                         bad || lost ? "MISMATCH" : n ? "ALL SAME" : "NOTHING COMPARED");
    }
    void dtkm_report() { // dtopk-2 (OWN_IDX_DTOPK_M)
        long n = 0, bad = 0;
        bool lost = false;
        for (int c = 0; c < o.tp; ++c) {
            std::fprintf(stderr, "OWN_IDX_DTOPK_M=%u: card %d: %ld check index layers by candidates (%ld token lists)",
                         o.idx_dtopk_m, c, dtkm_calls[c], dtkm_tok[c]);
            if (o.idx_dtopk_m == 2) {
                uint32_t h[4] = {};
                try {
                    if (dtkm_cnt[c]) qs[c].memcpy(h, dtkm_cnt[c], sizeof h).wait();
                    else lost = true;
                } catch (...) {
                    lost = true;
                }
                std::fprintf(stderr, "; check: %u lists compared (%ld made), %u differ; %u layer-20 block lists + marks "
                                     "compared (%ld made), %u differ", h[0], dtkm_chk[c], h[1], h[2], dtkm_chkb[c], h[3]);
                if ((long)h[0] != dtkm_chk[c] || (long)h[2] != dtkm_chkb[c]) lost = true;
                n += (long)h[0] + (long)h[2];
                bad += (long)h[1] + (long)h[3];
            }
            std::fprintf(stderr, "\n");
        }
        if (o.idx_dtopk_m == 2)
            std::fprintf(stderr, "OWN_IDX_DTOPK_M=2 check: %ld lists compared, %ld differ -> %s\n", n, bad,
                         bad || lost ? "MISMATCH" : n ? "ALL SAME" : "NOTHING COMPARED");
    }
    // OWN_IDX_CAND=2: the candidate-only score and list against the full score (into score2) and the masked
    // select over all rows (into list2), bitwise: the candidate rows' scores and the 512 entries
    std::atomic<long> icc_calls{0}, icc_bad{0};
    void idx_cand_check(int L, int t, int si, long len, const int32_t *dst) {
        auto &s = sc[t];
        const int T_ = (int)((len + 31) / 32 * 32);
        {
            using KS = ops41sycl::IndexerScoreB<Act>;
            constexpr size_t WG = 128;
            const size_t n = ((size_t)T_ + WG - 1) / WG * WG;
            const KS k{(int)len, T_};
            const act_t *qi = s.qi, *wv = s.wv;
            const uint16_t *ik = ik_mirror[t][si];
            float *sco = s.score2;
            qs[t].submit([&](sycl::handler &hh) {
                sycl::local_accessor<float, 1> lt(32 * 128 + 32, hh);
                hh.parallel_for(sycl::nd_range<1>(n, WG), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    k(it, qi, ik, wv, sco, &lt[0]);
                });
            });
        }
        using KR = ops41sycl::TopKSelP<false>;
        constexpr size_t SLM = (size_t)KR::NSG * 256 + 8;
        launch_local<SLM>(t, KR::WG, KR{(int)len, 512, 128, 512, (int)len, 0, 0}, (const float *)s.score2,
                          (const uint8_t *)s.cand, s.list2, (uint8_t *)nullptr);
        std::vector<float> a(len), b(len);
        std::vector<uint8_t> cm(len);
        std::vector<int32_t> la(512), lb(512), bl(2049);
        qs[t].memcpy(a.data(), s.score, (size_t)len * 4);
        qs[t].memcpy(b.data(), s.score2, (size_t)len * 4);
        qs[t].memcpy(cm.data(), s.cand, (size_t)len);
        qs[t].memcpy(bl.data(), s.blist, 2049 * 4);
        qs[t].memcpy(la.data(), dst, 512 * 4);
        qs[t].memcpy(lb.data(), s.list2, 512 * 4).wait();
        long ncand = 0, sbad = 0;
        for (long j = 0; j < len; ++j)
            if (cm[j]) { ++ncand; if (std::memcmp(&a[j], &b[j], 4)) ++sbad; }
        long nbl = 0; // the block list must flag exactly the mask's rows
        bool lbad = la != lb, bbad = bl[0] < 0 || bl[0] > 2048;
        if (!bbad) {
            std::vector<uint8_t> m2(len, 0);
            for (int i = 0; i < bl[0]; ++i) {
                if (i && bl[1 + i] <= bl[i]) bbad = true;
                for (long j = (long)bl[1 + i] * 8; j < std::min<long>((long)bl[1 + i] * 8 + 8, len); ++j) m2[j] = 1;
            }
            nbl = bl[0];
            if (m2 != cm) bbad = true;
        }
        const bool bad = sbad || lbad || bbad;
        const long n = ++icc_calls, nb_ = bad ? ++icc_bad : icc_bad.load();
        if (bad && nb_ <= 5)
            fprintf(stderr, "idx_cand check: MISMATCH card %d layer %d len %ld pos %ld: %ld of %ld candidate scores differ, "
                            "list %s, blocks %s (%ld)\n", t, L, len, (long)pos, sbad, ncand, lbad ? "DIFFERS" : "same",
                    bbad ? "WRONG" : "ok", nbl);
        if ((n & (n - 1)) == 0 || n % 1024 == 0)
            fprintf(stderr, "idx_cand check: %ld lists, %ld mismatches (last: card %d layer %d len %ld, %ld candidates)\n",
                    n, nb_, t, L, len, ncand);
    }
    // OWN_DEV_INDEX_CHECK=1: every dev_index list (and layer-20 mask) against index()'s host selection
    std::vector<uint8_t> chk_cand[TILES][MTX]; // per card and token of the step
    std::atomic<long> chk_calls{0}, chk_bad{0};
    // topk-m (OWN_TOPK_M; ops41sycl::TopKSelM1): the rows' select in two launches (n > 98,304)
    void topk_mr(int t, const ops41sycl::TopKSelP<false> &kr, const float *sco, const uint8_t *cin, int32_t *dst) {
        using M1 = ops41sycl::TopKSelM1<16>;
        constexpr size_t SLM = (size_t)M1::NSG * 256 + 8;
        auto &s = sc[t];
        const int G = (kr.n + M1::R - 1) / M1::R, n2 = G * kr.k;
        if (kr.k != 512 || (size_t)n2 > s.tkm_cap) throw std::runtime_error("OWN_TOPK_M: candidates beyond the scratch");
        launch_local_g<SLM>(t, (size_t)G, M1::WG, M1{kr}, sco, cin, s.tkm_k, s.tkm_i);
        ops41sycl::TopKSelP<false> k2 = kr;
        k2.n = n2, k2.cand_n = 0;
        const int qc = ops41sycl::qsel_span(n2);
        const uint32_t *ck = s.tkm_k;
        const int32_t *ci = s.tkm_i;
        if (qc <= 16) launch_local<SLM>(t, M1::WG, ops41sycl::TopKSelQ2<16>{k2}, ck, ci, dst);
        else if (qc <= 32) launch_local<SLM>(t, M1::WG, ops41sycl::TopKSelQ2<32>{k2}, ck, ci, dst);
        else if (qc <= 64) launch_local<SLM>(t, M1::WG, ops41sycl::TopKSelQ2<64>{k2}, ck, ci, dst);
        else if (qc <= 96) launch_local<SLM>(t, M1::WG, ops41sycl::TopKSelQ2<96>{k2}, ck, ci, dst);
        else throw std::runtime_error("OWN_TOPK_M: more candidates than one group holds");
    }
    // ... the layer-20 block select (nb > 32,768 blocks): zeroed rows, then the kept blocks' flags and list
    void topk_mb(int t, const ops41sycl::TopKSelP<true> &kb, const float *sco, int32_t *blist, uint8_t *cand) {
        using M1 = ops41sycl::TopKSelMB1<8>;
        constexpr size_t SLM = (size_t)M1::NSG * 256 + 8;
        auto &s = sc[t];
        const int G = (kb.n + M1::R - 1) / M1::R, n2 = G * kb.k;
        if (kb.k != 2048 || kb.bs != 8 || (size_t)n2 > s.tkm_cap) throw std::runtime_error("OWN_TOPK_M: block candidates beyond the scratch");
        launch_local_g<SLM>(t, (size_t)G, M1::WG, M1{kb}, sco, s.tkm_k, s.tkm_i, cand);
        ops41sycl::TopKSelP<true> k2 = kb;
        k2.n = n2;
        const int qc = ops41sycl::qsel_span(n2);
        const uint32_t *ck = s.tkm_k;
        const int32_t *ci = s.tkm_i;
        if (qc <= 16) launch_local<SLM>(t, M1::WG, ops41sycl::TopKSelQB2<16>{k2}, ck, ci, blist, cand);
        else if (qc <= 32) launch_local<SLM>(t, M1::WG, ops41sycl::TopKSelQB2<32>{k2}, ck, ci, blist, cand);
        else if (qc <= 64) launch_local<SLM>(t, M1::WG, ops41sycl::TopKSelQB2<64>{k2}, ck, ci, blist, cand);
        else if (qc <= 96) launch_local<SLM>(t, M1::WG, ops41sycl::TopKSelQB2<96>{k2}, ck, ci, blist, cand);
        else throw std::runtime_error("OWN_TOPK_M: more block candidates than one group holds");
    }
    void dev_index_check(int L, int t, long len, bool mask, const int32_t *dst) {
        auto &s = sc[t];
        std::vector<float> hs(len);
        std::vector<int32_t> dl(512);
        qs[t].memcpy(hs.data(), s.score, (size_t)len * 4);
        qs[t].memcpy(dl.data(), dst, 512 * 4).wait();
        bool bad = false;
        if (L == 20) {
            const int bs = 8, tb = 2048;
            const int nb = (int)((len + bs - 1) / bs);
            std::vector<float> bsc(nb, -INFINITY);
            for (long j = 0; j < len; ++j) bsc[j / bs] = std::max(bsc[j / bs], hs[j]);
            bsc[(len - 1) / bs] = INFINITY;
            std::vector<int> ord(nb);
            for (int i = 0; i < nb; ++i) ord[i] = i;
            const int tk = std::min(tb, nb);
            std::partial_sort(ord.begin(), ord.begin() + tk, ord.end(),
                              [&](int a, int b) { return bsc[a] > bsc[b] || (bsc[a] == bsc[b] && a < b); });
            auto &hc = chk_cand[t][tokoff[t]];
            hc.assign(len, 0);
            for (int i = 0; i < tk; ++i)
                if (bsc[ord[i]] > -INFINITY)
                    for (long j = (long)ord[i] * bs; j < std::min<long>((long)(ord[i] + 1) * bs, len); ++j) hc[j] = 1;
            std::vector<uint8_t> dc(len);
            qs[t].memcpy(dc.data(), s.cand, (size_t)len).wait();
            if (dc != hc) bad = true;
        }
        if (mask)
            for (long j = 0; j < len && j < (long)chk_cand[t][tokoff[t]].size(); ++j)
                if (!chk_cand[t][tokoff[t]][j]) hs[j] = -INFINITY;
        std::vector<int32_t> ord(len), sel(512, -1);
        for (long j = 0; j < len; ++j) ord[j] = (int32_t)j;
        std::partial_sort(ord.begin(), ord.begin() + 512, ord.end(),
                          [&](int32_t a, int32_t b) { return hs[a] > hs[b] || (hs[a] == hs[b] && a < b); });
        std::sort(ord.begin(), ord.begin() + 512);
        for (int i = 0; i < 512; ++i) sel[i] = ord[i] + 128;
        if (sel != dl) bad = true;
        const long n = ++chk_calls, nb_ = bad ? ++chk_bad : chk_bad.load();
        if (bad && nb_ <= 5) fprintf(stderr, "dev_index check: MISMATCH card %d layer %d len %ld pos %ld\n", t, L, len, (long)pos);
        if ((n & (n - 1)) == 0 || n % 4096 == 0)
            fprintf(stderr, "dev_index check: %ld lists, %ld mismatches (last: card %d layer %d len %ld)\n", n, nb_, t, L, len);
    }

#ifndef OWN41_ACT_BF16
    // RouteP in work-group 0 and the shared expert's gate and up rows in the
    // others, one launch (test_packed_v41_device.cpp "fused": 52 -> 28 us)
    // EX: extra sub-group rows in the same launch, before the shared rows (see HcFinishRows)
    template <typename DK, typename EX = ops41sycl::NoRows>
    void route_with_shared(int t, const std::string &p, DK dk, const uint8_t *wg, const uint8_t *wu, EX ex = {}) {
        auto &s = sc[t];
        using R1 = ops41sycl::DenseRows<DK>;
        using RR = ops41sycl::RowsPair<R1, R1>;
        using RX = std::conditional_t<std::is_same_v<EX, ops41sycl::NoRows>, RR, ops41sycl::RowsPair<EX, RR>>;
        using K = ops41sycl::RoutePRows<RX>;
        const RR rr{R1{dk, wg, s.xn, s.shg}, R1{dk, wu, s.xn, s.shu}};
        RX rx;
        if constexpr (std::is_same_v<EX, ops41sycl::NoRows>) rx = rr;
        else rx = RX{ex, rr};
        K k{ops41sycl::RouteP{g.experts, 6}, rx};
        const size_t ng = 1 + (rx.n() + 15) / 16;
        const float *logits = s.router, *bias = wp<float>(t, p + "exp_probs_b.bias");
        uint32_t *ids = s.ids;
        float *prob = s.prob;
        auto e = qs[t].submit([&](sycl::handler &hh) {
            sycl::local_accessor<float, 1> lt(2 * 1024 + 6, hh);
            hh.parallel_for(sycl::nd_range<1>(ng * 512, 512), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                k(it, logits, bias, ids, prob, &lt[0]);
            });
        });
        kev(t, kname<K>(), e);
    }
    // true when the router and the shared gate/up rows went out in one launch
    bool route_shared_fused(int t, const std::string &p) {
        if (!o.small_fast || g.experts % 32 != 0 || g.experts > 512) return false;
        const auto &eg = we(p + "ffn_gate_shexp.weight"), &eu = we(p + "ffn_up_shexp.weight");
        const auto &dg = wgt[t].at(p + "ffn_gate_shexp.weight"), &du = wgt[t].at(p + "ffn_up_shexp.weight");
        if (!dg.packed || !du.packed || eg.type != eu.type || eg.rows != eu.rows || eg.cols != eu.cols ||
            eg.cols != 5120)
            return false;
        const unsigned rows = (unsigned)eg.rows;
        auto sh = wgt[t].at(p + "ffn_gate_shexp.weight").p, su = wgt[t].at(p + "ffn_up_shexp.weight").p;
        if (eg.type == iq3::Type::Q8_0)
            route_with_shared(t, p, ops41sycl::GemvQ8P<160, Act>{rows, 0}, (const uint8_t *)sh, (const uint8_t *)su);
        else if (eg.type == iq3::Type::Q5_K)
            route_with_shared(t, p, ops41sycl::GemvQ5KP<20, Act>{rows, 0}, (const uint8_t *)sh, (const uint8_t *)su);
        else
            return false;
        return true;
    }
#endif
    void moe(int L, int t) {
        auto &s = sc[t];
        const std::string p = "blk." + std::to_string(L) + ".";
        gemv(t, p + "ffn_gate_inp.weight", s.xn, s.router, true); // router logits stay f32
#ifndef OWN41_ACT_BF16
        if (route_shared_fused(t, p)) {
            prof("router", t);
            routed_gemv(t, p + "ffn_gate_exps.weight", s.xn, s.ids, s.expg, false);
            prof("exp_gate", t);
            routed_gemv(t, p + "ffn_up_exps.weight", s.xn, s.ids, s.expu, false);
            prof("exp_up", t);
            // routed SwiGLU + router weight and the shared SwiGLU, one launch
            launch(t, (size_t)7 * g.mid, 64, ops41sycl::SwigluBothA<Act>{6, g.mid, 10.0f}, (const act_t *)s.expg,
                   (const act_t *)s.expu, s.act, (const float *)s.prob, (const act_t *)s.shg, (const act_t *)s.shu,
                   s.sha);
            routed_gemv(t, p + "ffn_down_exps.weight", s.act, s.ids, s.expd, true);
            prof("exp_down", t);
            gemv(t, p + "ffn_down_shexp.weight", s.sha, s.shd);
            launch(t, g.h, 32, ops41sycl::MoeCombineA<Act>{6, g.h}, (const act_t *)s.expd, (const act_t *)s.shd,
                   s.ob);
            prof("shared", t);
            if (tracing()) {
                trf(L, TT_ROUTE_LOGITS, t, s.router, g.experts);
                tri(L, TT_ROUTE_IDS, t, s.ids, 6);
                trf(L, TT_ROUTE_PROB, t, s.prob, 6);
                tra(L, TT_SHARED_DOWN, t, s.shd, g.h);
            }
            return;
        }
#endif
        if (o.small_fast && g.experts % 32 == 0 && g.experts <= 1024) {
            // one work-group, same picks and arithmetic (test_small_v41_device.cpp)
            launch_local<2 * 1024 + 6>(t, (size_t)g.experts, ops41sycl::RouteP{g.experts, 6}, (const float *)s.router,
                                       wp<float>(t, p + "exp_probs_b.bias"), s.ids, s.prob);
        } else {
            // three launches, same picks and arithmetic as the one-work-item RouteF32
            launch(t, g.experts, 32, ops41sycl::RouteScore{g.experts}, (const float *)s.router,
                   wp<float>(t, p + "exp_probs_b.bias"), s.rs, s.rsb);
            launch(t, g.experts, 32, ops41sycl::RouteRank{g.experts, 6}, (const float *)s.rs, (const float *)s.rsb,
                   s.ids, s.prob);
            launch(t, 1, 1, ops41sycl::RouteNorm{6}, s.prob);
        }
        prof("router", t);
        routed_gemv(t, p + "ffn_gate_exps.weight", s.xn, s.ids, s.expg, false);
        prof("exp_gate", t);
        routed_gemv(t, p + "ffn_up_exps.weight", s.xn, s.ids, s.expu, false);
        prof("exp_up", t);
        if (o.small_fast) { // one launch (test_small_v41_device.cpp)
            launch(t, (size_t)6 * g.mid, 64, ops41sycl::SwigluProbA<Act>{6, g.mid, 10.0f}, (const act_t *)s.expg,
                   (const act_t *)s.expu, s.act, (const float *)s.prob);
        } else {
            launch(t, (size_t)6 * g.mid, 32, ops41sycl::SwigluA<Act>{(long long)6 * g.mid, 10.0f},
                   (const act_t *)s.expg, (const act_t *)s.expu, s.act);
            launch(t, (size_t)6 * g.mid, 32, ops41sycl::ProbScaleA<Act>{6, g.mid}, s.act, (const float *)s.prob);
        }
        routed_gemv(t, p + "ffn_down_exps.weight", s.act, s.ids, s.expd, true);
        prof("exp_down", t);
        gemv(t, p + "ffn_gate_shexp.weight", s.xn, s.shg);
        gemv(t, p + "ffn_up_shexp.weight", s.xn, s.shu);
        launch(t, g.mid, 32, ops41sycl::SwigluA<Act>{(long long)g.mid, 10.0f}, (const act_t *)s.shg,
               (const act_t *)s.shu, s.sha);
        gemv(t, p + "ffn_down_shexp.weight", s.sha, s.shd);
        launch(t, g.h, 32, ops41sycl::MoeCombineA<Act>{6, g.h}, (const act_t *)s.expd, (const act_t *)s.shd,
               s.ob);
        prof("shared", t);
        if (tracing()) {
            trf(L, TT_ROUTE_LOGITS, t, s.router, g.experts);
            tri(L, TT_ROUTE_IDS, t, s.ids, 6);
            trf(L, TT_ROUTE_PROB, t, s.prob, 6);
            tra(L, TT_SHARED_DOWN, t, s.shd, g.h);
        }
    }

    // ---- tensor-parallel decode (Options::tp > 1) ---------------------------
    // Every layer runs on all tp cards at once. Card c holds a row slice of
    // q_b (whole heads, following its o_a groups), attn_output_a (whole groups
    // of 1024 rows), attn_output_b, the expert and shared gate/up (rows of mid)
    // and down (rows of h) matrices and the head; everything else is
    // replicated and computed on every card. Per layer the cards swap four
    // slices card to card (XchgP): o_a out, o_b out, the SwiGLU outputs (6
    // routed + shared, one exchange), the MoE out. A slice is computed by the
    // same kernel over the same rows as on one card, so every value is
    // bit-identical. Card 0 ("lead") alone does the host-side work (publish,
    // index); the others wait for it (tp_mark) before they read the mirrors.
    // An exchange buffer is rewritten no earlier than two exchanges later and
    // every reader consumes it before its own next push, so one buffer each is
    // enough (no double buffering).
    int tog0[TILES] = {}, tog1[TILES] = {}, thq0[TILES] = {}, thq1[TILES] = {};
    // attention layouts (hl[0] the target's layers, hl[1] the draft's stages; OWN_TP_HEADS): heads [hq0, hq1)
    // and output-a rows [oa0, oa1) per card, in units of 4 heads = ototal / 16 output-a rows (a group of 8 heads
    // is two units). A card whose first (last) unit is the second (first) half of a group gets the group's other
    // half of head outputs from the previous (next) card: partner k = pd, the floats [pb0, pb1) of each token's
    // head outputs, for the output-a rows [sa, sb). Rows [la, lb) read only the card's own heads.
    struct HeadLay {
        int hq0[TILES] = {}, hq1[TILES] = {};
        unsigned oa0[TILES] = {}, oa1[TILES] = {}, la[TILES] = {}, lb[TILES] = {};
        int np[TILES] = {}, pd[TILES][2] = {};
        unsigned pb0[TILES][2] = {}, pb1[TILES][2] = {}, sa[TILES][2] = {}, sb[TILES][2] = {};
        bool split = false;
    };
    HeadLay hl[3]; // [2]: blocks of >= OWN_TP_HEADS_MIN tokens (== hl[0] unless that is set)
    int qst0[TILES] = {}, qst1[TILES] = {};        // the target's q_b heads held per card (hl[0] and hl[2])
    unsigned ost0[TILES] = {}, ost1[TILES] = {};   // ... and output-a rows
    // OWN_QB_OFF (qb-off-1): role 1 = a 16-head card that runs only its kept heads [h0, h1) of query-b and receives
    // the others from its two helpers (from); role 2 = a helper that computes the heads [h0, h1) of card `to` (rows
    // inside its own attn_q_b slice when own_w, else from its extra copy qbo_wname) and pushes them roped
    struct QbOff {
        int role = 0, to = -1, h0 = 0, h1 = 0, from[2] = {-1, -1};
        bool own_w = false;
        int hx0 = 0, hx1 = 0; // a helper: the heads of its widest offload (max of OWN_QB_OFF and OWN_QB_OFF_M's k);
                              // own_w: its own slice holds them, else its extra copy holds exactly these
    };
    QbOff qbo[TILES];
    size_t xq = 0;                    // arena offset (floats) of s.q while OWN_QB_OFF is on
    float *qbst[TILES] = {};          // a helper's rows before the push
    uint32_t qbo_seq[TILES] = {};     // the layers run with OWN_QB_OFF so far (the same count on every card)
    int qbo_ord[TILES] = {0, 1, 2, 3, 4, 5}; // serial steps: phase 0's card order (helpers first when on)
    std::deque<std::string> qbo_names; // the extra copies' weight names (upload items point at them)
    // OWN_QB_OFF_M (qb-off-2): a helper's staging (arena offset xqm, 6 tokens x the widest k heads) and the block
    // layers run with it so far (the same count on every card: the flags' seq)
    size_t xqm = 0;
    uint32_t qbm_seq[TILES] = {};
    // qkv-1 (OWN_QKV_SPLIT): the gathered q_a + kv rows (arena offset xqk, qk_slots slots of QKN floats) and each
    // card's rows
    static constexpr unsigned QKN = 1792; // q_a rows (qrank 1,280) + kv rows (hd 512)
    size_t xqk = 0;
    unsigned qk_slots = 0;
    // idxsplit-2 (OWN_IDX_DSPLIT): the one-token index scores' arena offset; per card: split index layers, check totals
    size_t xscD = 0, xscM = 0; // (xscM: bit 2, blocks of up to 6 tokens, backend_sycl_v41_mt.inc ixm_score)
    long ixd_calls[TILES] = {}, ixm_calls[TILES] = {}, ixd_chk[TILES] = {}, ixd_rows[TILES] = {}, ixd_bad[TILES] = {};
    uint32_t *ixd_cnt[TILES] = {}; // OWN_IDX_DSPLIT_CHECK: differing score rows, counted on the card (ixd_cmp)
    // dtopk-1 (OWN_IDX_DTOPK): the candidate area's arena offset (0: off); per card: layers by candidates (of them with
    // layer 20's blocks), the check's comparisons made (rows, layer 20), its counts on the card (dtk_cmp) and shadows
    size_t xscK = 0;
    unsigned dtk_umax = 0; // (the chunk floats reserved per card: the geometry at max_seq)
    long dtk_calls[TILES] = {}, dtk_blk[TILES] = {}, dtk_chk[TILES] = {}, dtk_chkb[TILES] = {};
    uint32_t *dtk_cnt[TILES] = {};
    int32_t *dtk_l2[TILES] = {}, *dtk_bl2[TILES] = {};
    uint8_t *dtk_cd2[TILES] = {};
    // dtopk-2 (OWN_IDX_DTOPK_M): the checks' candidate area (6 tokens x o.tp chunks), counts, check shadows (6 tokens)
    size_t xscKM = 0;
    long dtkm_calls[TILES] = {}, dtkm_tok[TILES] = {}, dtkm_chk[TILES] = {}, dtkm_chkb[TILES] = {};
    uint32_t *dtkm_cnt[TILES] = {};
    // idxfilt-1 (OWN_IDX_FILT): per card the queries' BF16 hi / lo B matrices (MTX tokens), bound factors, row norms;
    // the check's counts and shadows; prompt index layers by the pre-filter
    uint16_t *ifl_bh[TILES] = {}, *ifl_bl[TILES] = {};
    float *ifl_ac[TILES] = {}, *ifl_n2[TILES] = {}, *ifl_cm[TILES] = {}, *ifl_thr[TILES] = {};
    size_t ifl_cms = 0; // idxfilt-2: the per-8-row maxima's stride per token (max_seq / 8 + 64)
    unsigned ifl_tcap = 0; // idxmem-1: tokens per filtered call at most (ifl_cap; the per-token buffers' rows)
    uint32_t *ifl_cnt[TILES] = {};
    int32_t *ifl_ox2[TILES] = {}, *ifl_bl2[TILES] = {};
    uint8_t *ifl_cd2[TILES] = {};
    long ifl_calls[TILES] = {}, ifl_tok[TILES] = {}, iflk_calls[TILES] = {}, iflk_tok[TILES] = {};
    long ifl_sel_calls[TILES] = {}; // idxfilt-3 (OWN_IDX_FILT_SEL): the layers' survivors-only selects per card
    long iflb_calls[TILES] = {}, iflb_tok[TILES] = {}; // idxfilt-4 (OWN_IDX_FILT_BC): the candidate layers by the filter
    void ifl_report() {
        long bad = 0, n = 0;
        for (int c = 0; c < o.tp; ++c) {
            uint32_t h[16] = {};
            if (ifl_cnt[c]) qs[c].memcpy(h, ifl_cnt[c], sizeof h).wait();
            std::fprintf(stderr, "OWN_IDX_FILT=%u: card %d: %ld prompt index layers by the pre-filter (%ld token lists; %ld "
                         "with the survivors-only selects), %ld check index layers (%ld token lists)%s",
                         o.idx_filt, c, ifl_calls[c], ifl_tok[c], ifl_sel_calls[c], iflk_calls[c], iflk_tok[c],
                         ifl_cnt[c] ? "" : "\n");
            if (ifl_cnt[c])
                std::fprintf(stderr, "; check: %u lists compared, %u differ; %u block lists + marks compared, %u differ\n",
                             h[0], h[1], h[2], h[3]);
            n += h[0], bad += (long)h[1] + (long)h[3];
            if (o.idx_filt_bc) {
                std::fprintf(stderr, "OWN_IDX_FILT_BC=1: card %d: %ld candidate index layers by the pre-filter (%ld token lists)%s",
                             c, iflb_calls[c], iflb_tok[c], ifl_cnt[c] ? "" : "\n");
                if (ifl_cnt[c]) std::fprintf(stderr, "; check: %u lists compared, %u differ\n", h[4], h[5]);
                n += h[4], bad += (long)h[5];
            }
        }
        if (o.idx_filt == 2)
            std::fprintf(stderr, "OWN_IDX_FILT=2 check: %ld lists compared, %ld differ -> %s\n", n, bad,
                         n && !bad ? "ALL SAME" : "MISMATCH");
    }
    int32_t *dtkm_l2[TILES] = {}, *dtkm_bl2[TILES] = {};
    uint8_t *dtkm_cd2[TILES] = {};
    unsigned qkr0[TILES] = {}, qkr1[TILES] = {};
    bool qbm_any() const {
        for (int m = 2; m <= 6; ++m)
            if (o.qb_off_m[m]) return true;
        return false;
    }
    int qbo_kx() const {
        unsigned k = o.qb_off;
        for (int m = 2; m <= 6; ++m) k = std::max(k, o.qb_off_m[m]);
        return (int)k;
    }
    static std::string qbo_wname(const std::string &qb) { return qb + "#qboff"; }
    // the helper's extra copy of its heavy neighbour's query-b rows (upload): the name, or nullptr when none
    const std::string *qbo_extra(const std::string &n, int t) {
        if (!(o.qb_off || qbm_any()) || o.tp <= 1 || qbo[t].role != 2 || qbo[t].own_w || n.rfind("dsp.", 0) == 0)
            return nullptr;
        if (layer_of_name(n) < 0 || n.substr(n.find('.', 4) + 1) != "attn_q_b.weight") return nullptr; // (not the indexer's)
        qbo_names.push_back(qbo_wname(n));
        return &qbo_names.back();
    }
    const HeadLay &lay_m(unsigned M) const { return o.tp_heads_min > 1 && M >= o.tp_heads_min ? hl[2] : hl[0]; }
    int xp_oa_m(unsigned M) const { return o.tp_heads_min > 1 && M >= o.tp_heads_min ? 5 /* XP_OAP */ : 0 /* XP_OA */; }
    bool any_split() const { return hl[0].split || hl[1].split || hl[2].split; }
    // obpad-1: a token's q / of / obuf row stride in the multi-token steps (and the arena's head outputs)
    size_t obs() const { return (size_t)g.qh * g.hd + o.ob_pad; }
    unsigned xhoM = 0; // arena offset of the head outputs (MTX tokens x qh * hd floats) when a layout splits groups
    int tm0[TILES] = {}, tm1[TILES] = {}, td0[TILES] = {}, td1[TILES] = {}, tv0[TILES] = {}, tv1[TILES] = {};
    unsigned xoa = 0, xob = 0, xact = 0, xeng = 0;
    int te0[TILES] = {}, te1[TILES] = {}; // engram_kv rows per card (eng_split)
    uint32_t eng_seq[TILES] = {};         // the engram push's exchange number
    bool fin_attn[TILES] = {};            // fin_move: this layer's attention mix finish waits for output-b's launch
    float *xarena[TILES] = {};
    void *xpeer[TILES][TILES] = {};
    uint32_t *xerr[TILES] = {};
    uint32_t xseq[TILES] = {};
    float *tlog[TILES] = {}, *tam_v[TILES] = {};
    int32_t *tam_i[TILES] = {};
    std::vector<float> h_amv[TILES];
    std::vector<int32_t> h_ami[TILES];
    static constexpr long XSPIN = 5000000; // ~0.9 s of flag polls, under the driver's hang check
    static constexpr long XLL_PASSES = 200000; // OWN_XLL: re-reads of a peer's units after its flag (~0.5 s)
    static constexpr int XLL_POL = 2;          // OWN_XLL: re-read a late peer's units only after its flag is here
    std::vector<std::thread> tp_th;
    std::mutex tp_mu;
    std::condition_variable tp_cv, tp_done_cv;
    std::atomic<long> tp_gen{0};
    std::atomic<int> tp_left{0};
    std::atomic<bool> tp_quit{false};
    // hand-offs: the caller sets the step up, tp_go starts every card thread on it, tp_join waits for all of them
    // (OWN_TP_SPIN_US: both sides poll first; the generation and the count change under tp_mu or are read under it
    // before sleeping, so a wake-up is never lost)
    // tpd-1 (2026-11-16, always on, two clock reads per card per step): per card thread, for the last step, the
    // wake-up after tp_go, its engram row read, the end of its launches (block steps) and its end, as seconds after
    // tp_go. A block with a late card prints a line (OWN_TPD_SLOW seconds, default 0.25; the first 40) and every
    // exchange time-out reports them: a card thread stalled on the host (page faults, scheduling) shows as a late
    // wake-up / long engram read / late launch end on that card; a card stalled on the device does not
    double tpd_go = 0, tpd_wake[TILES] = {}, tpd_eng[TILES] = {}, tpd_lend[TILES] = {}, tpd_end[TILES] = {};
    double tpd_engq[TILES] = {}; // of tpd_eng: the copy and decode launch calls (eng_tq), the rest = the host's row reads
    double tpd_engs[TILES] = {}, tpd_gate[TILES] = {}; // tpd-3: of tpd_eng, the share; the eng-gate-1 wait (not in tpd_eng)
    long tpd_ru[TILES][4] = {};  // tpd-3: eng_ru over the step
    int tpd_lines = 0;
    // free card memory, GiB per card (the driver's count, no device access): the time-out report and the periodic
    // tpd-mem line (OWN_TPD_MEM=n: every n blocks, default 16, 0 off; printed when a card's free memory moved by
    // 32 MiB or more since the last line). A card whose memory runs out has buffers moved to host memory by the driver
    std::string tpd_free() const {
        std::string r;
        char b[48];
        for (int c = 0; c < o.tp; ++c) {
            std::snprintf(b, sizeof b, "%s%.3f", c ? " " : "", free_bytes(c) / 1073741824.0);
            r += b;
        }
        return r;
    }
    long tpd_mblk = 0;
    double tpd_mlast[TILES] = {};
    void tpd_mem(int ntok) {
        static const long every = getenv("OWN_TPD_MEM") ? atol(getenv("OWN_TPD_MEM")) : 16;
        if (every <= 0 || ++tpd_mblk % every) return;
        bool moved = tpd_mblk == every;
        double f[TILES] = {};
        for (int c = 0; c < o.tp; ++c) {
            f[c] = free_bytes(c) / 1073741824.0;
            if (std::fabs(f[c] - tpd_mlast[c]) >= 32.0 / 1024) moved = true;
        }
        if (!moved) return;
        std::string r;
        char b[48];
        for (int c = 0; c < o.tp; ++c) {
            tpd_mlast[c] = f[c];
            std::snprintf(b, sizeof b, "%s%.3f", c ? " " : "", f[c]);
            r += b;
        }
        std::fprintf(stderr, "tpd-mem: position %ld (block of %d, step %ld): free GiB per card %s; host MemAvailable %ld MiB\n",
                     pos, ntok, tp_stepn, r.c_str(), meminfo_kb("MemAvailable") / 1024);
    }
    std::string tpd_report() const {
        std::string r = "free GiB per card " + tpd_free() + "; host MemAvailable " +
                        std::to_string(meminfo_kb("MemAvailable") / 1024) + " MiB; ";
        char b[360];
        for (int c = 0; c < o.tp; ++c) {
            std::snprintf(b, sizeof b,
                          "%scard %d: woke +%.3f s, engram rows %.3f s (copy+decode calls %.3f, share %.3f; faults %ld major "
                          "%ld minor, switches %ld own %ld forced; then gate %.3f s), launches done +%.3f s, done +%.3f s",
                          c ? "; " : "", c, tpd_wake[c] - tpd_go, tpd_eng[c], tpd_engq[c], tpd_engs[c], tpd_ru[c][0],
                          tpd_ru[c][1], tpd_ru[c][2], tpd_ru[c][3], tpd_gate[c],
                          tpd_lend[c] > 0 ? tpd_lend[c] - tpd_go : -1.0, tpd_end[c] - tpd_go);
            r += b;
        }
        return r;
    }
    void tpd_check(const char *what, int ntok) {
        static const double lim = getenv("OWN_TPD_SLOW") ? atof(getenv("OWN_TPD_SLOW")) : 0.25;
        if (tpd_lines >= 40) return;
        double wk = 0, en = 0, ld = 0;
        for (int c = 0; c < o.tp; ++c) {
            wk = std::max(wk, tpd_wake[c] - tpd_go);
            en = std::max(en, tpd_eng[c]);
            if (tpd_lend[c] > 0) ld = std::max(ld, tpd_lend[c] - tpd_go);
        }
        if (wk < lim && en < lim && ld < 2.5 * lim) return;
        ++tpd_lines;
        std::fprintf(stderr, "tpd: slow %s at position %ld (%d tokens, step %ld): %s\n", what, pos, ntok, tp_stepn,
                     tpd_report().c_str());
    }
    void tp_go() {
        tpd_go = now_s();
        for (int c = 0; c < o.tp; ++c) tpd_lend[c] = 0;
        {
            std::lock_guard<std::mutex> lk(eg_mu); // eng-gate-1: no card thread is in the gate here (a failed step's count)
            eg_cnt = 0;
        }
        {
            std::lock_guard<std::mutex> lk(tp_mu);
            tp_err.clear();
            tp_left.store(o.tp);
            tp_gen.fetch_add(1);
        }
        tp_cv.notify_all();
    }
    template <typename F> static bool tp_poll(long us, F &&done) {
        if (us <= 0) return done();
        const auto t0 = std::chrono::steady_clock::now();
        for (unsigned k = 0;; ++k) {
            if (done()) return true;
            __builtin_ia32_pause();
            if ((k & 255) == 255 && std::chrono::steady_clock::now() - t0 > std::chrono::microseconds(us)) return done();
        }
    }
    void tp_join() {
        if (tp_poll(o.tp_spin_us, [&] { return tp_left.load() == 0; })) {
            std::lock_guard<std::mutex> lk(tp_mu); // tp_err was written under it
            return;
        }
        std::unique_lock<std::mutex> lk(tp_mu);
        tp_done_cv.wait(lk, [&] { return tp_left.load() == 0; });
    }
    std::string tp_err;
    std::atomic<bool> tp_abort{false};
    // eng-gate-1 (OWN_ENG_GATE): every card thread of the step arrives once per step (after its engram reads); the
    // last one opens the gate. Waits poll (OWN_TP_SPIN_US), then sleep in 20 ms slices; a failed card (tp_abort)
    // ends the wait with an error. No time limit: a late host delays launches only, the cards wait in no spin
    std::mutex eg_mu;
    std::condition_variable eg_cv;
    std::atomic<long> eg_gen{0};
    int eg_cnt = 0;              // under eg_mu
    double eg_wait[TILES] = {};  // seconds each card thread spent in the gate (tpd-3)
    long eg_n = 0;               // gates opened
    void eng_gate(int c) {
        const double t0 = now_s();
        long g;
        {
            std::lock_guard<std::mutex> lk(eg_mu);
            g = eg_gen.load();
            if (++eg_cnt == o.tp) {
                eg_cnt = 0;
                ++eg_n;
                eg_gen.fetch_add(1);
                eg_cv.notify_all();
                eg_wait[c] += now_s() - t0;
                return;
            }
        }
        if (!tp_poll(o.tp_spin_us, [&] { return eg_gen.load() != g || tp_abort.load(); })) {
            std::unique_lock<std::mutex> lk(eg_mu);
            while (eg_gen.load() == g && !tp_abort.load()) eg_cv.wait_for(lk, std::chrono::milliseconds(20));
        }
        eg_wait[c] += now_s() - t0;
        if (eg_gen.load() == g) throw std::runtime_error("engram gate (OWN_ENG_GATE): another card thread failed");
    }
    std::atomic<long> tp_mark{0};
    long tp_stepn = 0;
    int32_t tp_tok = 0;

    // ---- OWN_XWAIT=<file> (diagnostic build, -DOWN41_XWAIT): who waits for whom at each exchange ---------------
    // In every one-token step (tp_card_step) each card records, for each exchange it waits in, the flag polls and
    // the clock ticks until each peer's flag arrived (ops41sycl::XchgPW / XchgPullW in sycl_v41.hpp, which only
    // that build compiles; a normal build refuses OWN_XWAIT). One line per (step, card, exchange), in batches:
    //   xw <step> <card> <k> <label> <polls x6> <ticks x6> <push ticks> <kernel ticks> <answer step>
    // step = the backend's step count (prompt one-token steps included); k = the card's k-th waiting exchange of
    // the step (the same exchange on every card); label = layer * 100 + phase * 10 + part (part 9: none; "phase"
    // 9 of layer 0: before layer 0); answer step = the runner's "tok N" (0 in prompt steps). The card the others
    // wait longest for arrived last. Off: the plain exchange kernels, no record, no copy. On: clock reads in the
    // waits, and after each step one ~10 KB copy back per card (main thread, every card done).
    static constexpr unsigned XW_N = 256;
    const char *xw_path = [] { const char *e = getenv("OWN_XWAIT"); return e && *e ? e : nullptr; }();
    uint32_t *xw_d[TILES] = {};
    bool xw_on[TILES] = {};  // inside tp_card_step (prompt blocks and the draft are not recorded)
    unsigned xw_k[TILES] = {};
    int xw_ph[TILES] = {};   // layer * 10 + phase of the exchanges being launched
    std::vector<int> xw_lab[TILES];
    std::vector<uint32_t> xw_h[TILES];
    std::string xw_buf[TILES];
    std::mutex xw_mu;
    FILE *xw_f = nullptr;
    void xw_begin(int c) {
        xw_on[c] = xw_d[c] != nullptr;
        xw_k[c] = 0;
        xw_lab[c].clear();
        xw_ph[c] = 9; // before layer 0 (label 9x)
    }
    // the record slot of the next exchange of card c; -1: none (push only, ring full, outside tp_card_step)
    int xw_arm(int c, int mode, int part, bool pull = false) {
        if (!xw_on[c] || mode == 1 || xw_k[c] >= XW_N || (pull && o.xpull_lb)) return -1; // (XchgPullW: copy_seq only)
        xw_lab[c].push_back(xw_ph[c] * 10 + (part < 0 ? 9 : part));
        return (int)xw_k[c]++;
    }
    void xw_collect(int c) { // decode_step_tp, after every card finished the step
        if (!xw_on[c]) return;
        xw_on[c] = false;
        if (!xw_k[c]) return;
        auto &h = xw_h[c];
        h.resize((size_t)xw_k[c] * 16);
        qs[c].memcpy(h.data(), xw_d[c], h.size() * 4).wait();
        char ln[384];
        for (unsigned k = 0; k < xw_k[c]; ++k) {
            const uint32_t *r = h.data() + (size_t)k * 16;
            if (!r[12]) continue;
            int n = std::snprintf(ln, sizeof ln, "xw %ld %d %u %d", tp_stepn, c, k, xw_lab[c][k]);
            for (int i = 0; i < 12; ++i) n += std::snprintf(ln + n, sizeof ln - n, " %u", r[i]);
            n += std::snprintf(ln + n, sizeof ln - n, " %u %u %d\n", r[13], r[14], trace_step);
            xw_buf[c].append(ln, (size_t)n);
        }
        if (xw_buf[c].size() > ((size_t)1 << 20)) xw_flush_card(c);
    }
    void xw_flush_card(int c) {
        std::lock_guard<std::mutex> lk(xw_mu);
        if (xw_f) {
            std::fwrite(xw_buf[c].data(), 1, xw_buf[c].size(), xw_f);
            std::fflush(xw_f);
        }
        xw_buf[c].clear();
    }

    // ---- OWN_TIMELINE=<file> (diagnostic): a per-launch timeline of one-token answer steps ---------------------
    // OWN_TIMELINE_STEPS=a-b (default 20-27; the runner's "tok N" numbers, a >= 1): in those steps EVERY card
    // records each launch (kernel type, the GPU start and end of its profiling event) with the host time right
    // after its submit returned, the host's queue waits (twait) and the card thread's step begin and end. After
    // steps a-1 .. b, once every card is done (main thread, decode_step_tp), one device/host clock pair per card
    // (zeDeviceGetGlobalTimestamps: device ticks with the driver's host time, CLOCK_MONOTONIC_RAW on Linux = the
    // clock of every host time here; kept if that time lies inside the call's own bracket, else the bracket's
    // middle, ok = 2). The file is written after step b, also from the main thread (or at exit if the answer
    // ended first). Lines:
    //   card <c> <pci> <timer ns/tick> <timer Hz> <kernel timestamp bits> <global timestamp bits>
    //   cal <c> <step> <ok> <dev ticks> <dev ns> <host ns> <host before> <host after>
    //   kname <id> <kernel or copy name>
    //   st <step> <c> <host begin> <host end>            (the card thread's tp_card_step)
    //   hw <step> <c> <host from> <host to>              (a host queue wait)
    //   <step> <c> <idx> <name id> <t_submit_host_ns> <t_start_ns> <t_end_ns> <dev start> <dev end> <dev submit>
    //       <xpart> <xmode> <xk>
    // t_start / t_end are the GPU times on the host clock, linear between the card's two clock pairs around them:
    // comparable across cards and with t_submit (dev *: the raw profiling ns, each card its own timer; dev submit:
    // SYCL's own submit stamp; xpart / xmode / xk: for an exchange its part (XP_*), mode (0 push + wait, 1 push,
    // 2 wait) and OWN_XWAIT slot, else -1). Analysis: tools/perf/dsv41_timeline.py.
    // Off: plain queues, no events kept, no clock read (one flag test per launch and per queue wait). On: the
    // queues have profiling for the whole run; in the window each launch costs a clock read and keeps its event
    // (~1,050 per card per step) until the window ends. No barrier and no wait is added inside a step; between
    // the window's steps nothing (clock pairs after steps a-1 and b only), after step b ~tens of ms on the file.
    // OWN_TIMELINE_CHECKS=a-b instead records the guessing checks number a..b (blocks with every position's head,
    // counted from 1 per run; steps 10000 + n in the file; the one-token window is then off), clock pairs after
    // checks a-1 and b (decode_verify_tp).
    // OWN_TIMELINE_PROMPT=a-b (tl-prompt) instead records prompt blocks number a..b (decode_block_tp's blocks,
    // counted from 1 per run; steps 20000 + n in the file; the one-token window and the checks are then off), clock
    // pairs after blocks a-1 and b (a >= 2: two pairs). Every launch line then has a 14th column xq: 0 on qs[c],
    // else on the exchange queue xqs[c] (OWN_PX) with the pull's register mode (128 / 256; 1: the default build).
    // And per OWN_PX exchange site: px <step> <c> f <site> <half> <idx> <grf> (fired: idx = its launch) and
    // px <step> <c> w <site> <half> <idx> 0 (qs[c] waits for it before launch idx; -1: none recorded after it);
    // sites 0-3 = X1 output-a, X2 output-b, X3 act, X4 FFN rows. Analysis: pb256/tlp/tools/tl_prompt.py.
    // Do not combine with OWN_GPROF (its barriers become unrecorded gaps).
    struct TLRec { const char *name; sycl::event e; int64_t host_ns; int step; int16_t xpart, xk; int8_t xmode; int16_t xq; };
    struct TLPx { int step; size_t idx; char kind; int8_t site, half; int16_t grf; }; // OWN_TIMELINE_PROMPT: PX sites
    struct TLCal { int step, ok; uint64_t ticks; int64_t dev_ns, host_ns, lo, hi; };
    struct TLSpan { int step; int64_t a, b; };
    struct TLX { int16_t part = -1, xk = -1; int8_t mode = -1; };
    const char *tl_path = [] { const char *e = getenv("OWN_TIMELINE"); return e && *e ? e : nullptr; }();
    int tl_a = 20, tl_b = 27;
    int tl_ca = -1, tl_cb = -1; // OWN_TIMELINE_CHECKS
    int tl_pa = -1, tl_pb = -1; // OWN_TIMELINE_PROMPT
    long tl_pbn[TILES] = {};    // prompt blocks begun per card
    int16_t tl_xq[TILES] = {};  // the next record's queue (px_submit)
    std::vector<TLPx> tl_px[TILES];
    long tl_ckn[TILES] = {};    // checks begun per card
    bool tl_on[TILES] = {}, tl_done[TILES] = {};
    int tl_step[TILES] = {};
    int64_t tl_t0[TILES] = {};
    TLX tl_x[TILES];
    std::vector<TLRec> tl_rec[TILES];
    std::vector<TLCal> tl_cal[TILES];
    std::vector<TLSpan> tl_hw[TILES], tl_st[TILES];
    uint64_t tl_res[TILES] = {}, tl_hz[TILES] = {};
    uint32_t tl_kbits[TILES] = {}, tl_tbits[TILES] = {};
    std::mutex tl_mu;
    FILE *tl_f = nullptr;
    std::map<const char *, int> tl_ids; // under tl_mu
    static int64_t tl_now() {
        timespec ts;
        clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
        return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
    }
    void tl_add(int c, const char *name, const sycl::event &e) {
        const int64_t h = tl_now();
        tl_rec[c].push_back({name, e, h, tl_step[c], tl_x[c].part, tl_x[c].xk, tl_x[c].mode, tl_xq[c]});
        tl_x[c] = {};
        tl_xq[c] = 0;
    }
    int64_t tl_dev_ns(int c, uint64_t ticks) const { // as the runtime turns kernel timestamps into ns
        const uint32_t b = tl_kbits[c];
        const uint64_t m = b == 0 || b >= 64 ? ~0ull : (1ull << b) - 1;
        return (int64_t)((ticks & m) * (tl_res[c] ? tl_res[c] : 1));
    }
    void tl_setup() { // tp_setup
        if (!tl_path) return;
        if (const char *e = getenv("OWN_TIMELINE_STEPS")) {
            int a = 0, b = 0;
            const int n = std::sscanf(e, "%d-%d", &a, &b);
            if (n < 1 || a < 1 || (n == 2 && b < a))
                throw std::runtime_error("OWN_TIMELINE_STEPS: a-b (answer steps, 1 <= a <= b)");
            tl_a = a, tl_b = n == 2 ? b : a;
        }
        if (const char *e = getenv("OWN_TIMELINE_CHECKS")) {
            int a = 0, b = 0;
            const int n = std::sscanf(e, "%d-%d", &a, &b);
            if (n < 1 || a < 1 || (n == 2 && b < a))
                throw std::runtime_error("OWN_TIMELINE_CHECKS: a-b (guessing checks, 1 <= a <= b)");
            tl_ca = a, tl_cb = n == 2 ? b : a;
            tl_a = tl_b = 1 << 30; // the one-token window off
        }
        if (const char *e = getenv("OWN_TIMELINE_PROMPT")) { // tl-prompt
            int a = 0, b = 0;
            const int n = std::sscanf(e, "%d-%d", &a, &b);
            if (n < 1 || a < 1 || (n == 2 && b < a))
                throw std::runtime_error("OWN_TIMELINE_PROMPT: a-b (prompt blocks, 1 <= a <= b)");
            if (tl_ca > 0) throw std::runtime_error("OWN_TIMELINE_PROMPT: not with OWN_TIMELINE_CHECKS");
            tl_pa = a, tl_pb = n == 2 ? b : a;
            tl_a = tl_b = 1 << 30; // the one-token window off (and the checks: tl_ca stays -1)
        }
        if (!(tl_f = std::fopen(tl_path, "w"))) throw std::runtime_error("OWN_TIMELINE: cannot write the file");
        std::fprintf(tl_f, "# OWN_TIMELINE v1: answer steps %d-%d, %d cards, host clock CLOCK_MONOTONIC_RAW ns "
                     "(format: backend_sycl_v41.hpp; analysis: tools/perf/dsv41_timeline.py)\n", tl_a, tl_b, o.tp);
        if (tl_pa > 0) std::fprintf(tl_f, "# OWN_TIMELINE_PROMPT: prompt blocks %d-%d (steps 20000 + n)\n", tl_pa, tl_pb);
        for (int c = 0; c < o.tp; ++c) {
            auto zd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[c]);
            ze_device_properties_t p{};
            p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES; // timerResolution in ns per tick
            if (zeDeviceGetProperties(zd, &p) == ZE_RESULT_SUCCESS) {
                tl_res[c] = p.timerResolution;
                tl_kbits[c] = p.kernelTimestampValidBits;
                tl_tbits[c] = p.timestampValidBits;
            }
            ze_device_properties_t p2{};
            p2.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2; // ... in ticks per second
            if (zeDeviceGetProperties(zd, &p2) == ZE_RESULT_SUCCESS) tl_hz[c] = p2.timerResolution;
            std::fprintf(tl_f, "card %d %s %llu %llu %u %u\n", c, pci[c].c_str(), (unsigned long long)tl_res[c],
                         (unsigned long long)tl_hz[c], tl_kbits[c], tl_tbits[c]);
        }
        std::fflush(tl_f);
    }
    void tl_calibrate(int c, int step) { // the narrowest of four brackets
        auto zd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[c]);
        TLCal best{step, 0, 0, 0, 0, 0, 0};
        int64_t bw = -1;
        for (int i = 0; i < 4; ++i) {
            uint64_t ht = 0, dt = 0;
            const int64_t lo = tl_now();
            if (zeDeviceGetGlobalTimestamps(zd, &ht, &dt) != ZE_RESULT_SUCCESS) break;
            const int64_t hi = tl_now();
            if (bw >= 0 && hi - lo >= bw) continue;
            bw = hi - lo;
            const bool in = (int64_t)ht >= lo && (int64_t)ht <= hi;
            best = {step, in ? 1 : 2, dt, tl_dev_ns(c, dt), in ? (int64_t)ht : lo + (hi - lo) / 2, lo, hi};
        }
        tl_cal[c].push_back(best);
    }
    bool tl_window() const { return !skip_head && trace_step >= tl_a && trace_step <= tl_b; }
    void tl_begin(int c) { // tp_card_step's start (card thread)
        tl_step[c] = trace_step;
        tl_on[c] = !tl_done[c] && tl_window();
        if (!tl_on[c]) return;
        if (tl_rec[c].empty()) { // the window's first step on this card: no reallocation inside the window
            tl_rec[c].reserve((size_t)2048 * (tl_b - tl_a + 1));
            tl_hw[c].reserve((size_t)64 * (tl_b - tl_a + 1));
            tl_st[c].reserve((size_t)(tl_b - tl_a + 1));
        }
        tl_t0[c] = tl_now();
    }
    void tl_begin_ck(int c) { // tpm_card_step's start for a checked block (OWN_TIMELINE_CHECKS)
        const long k = ++tl_ckn[c];
        tl_step[c] = 10000 + (int)k;
        tl_on[c] = !tl_done[c] && tl_ca > 0 && k >= tl_ca && k <= tl_cb;
        if (!tl_on[c]) return;
        if (tl_rec[c].empty()) {
            tl_rec[c].reserve((size_t)4096 * (tl_cb - tl_ca + 1));
            tl_hw[c].reserve((size_t)64 * (tl_cb - tl_ca + 1));
            tl_st[c].reserve((size_t)(tl_cb - tl_ca + 1));
        }
        tl_t0[c] = tl_now();
    }
    void tl_begin_pb(int c) { // tpm_card_step's start for a prompt block (OWN_TIMELINE_PROMPT)
        const long k = ++tl_pbn[c];
        tl_step[c] = 20000 + (int)k;
        tl_on[c] = !tl_done[c] && tl_pa > 0 && k >= tl_pa && k <= tl_pb;
        if (!tl_on[c]) return;
        if (tl_rec[c].empty()) { // ~3,000 launches per PX block of 256 (RFUSE=0: + 2 per token and layer)
            tl_rec[c].reserve((size_t)16384 * (tl_pb - tl_pa + 1));
            tl_px[c].reserve((size_t)1024 * (tl_pb - tl_pa + 1));
            tl_hw[c].reserve((size_t)64 * (tl_pb - tl_pa + 1));
            tl_st[c].reserve((size_t)(tl_pb - tl_pa + 1));
        }
        tl_t0[c] = tl_now();
    }
    void tl_prompt_done() { // decode_block_tp, main thread, after every card finished the block
        if (tl_pa < 0) return;
        const long k = tl_pbn[0];
        if (k != tl_pa - 1 && k != tl_pb) return;
        for (int c = 0; c < o.tp; ++c) {
            if (tl_done[c]) continue;
            tl_calibrate(c, 20000 + (int)k);
            if (k == tl_pb) tl_flush(c);
        }
    }
    // an OWN_PX site in the window: fired (its launch: the last record on xqs[c]) or waited for (before the next launch)
    void tl_px_mark(int c, char kind, int site, int half, unsigned grf) {
        if (!tl_on[c]) return;
        size_t idx = tl_rec[c].size();
        if (kind == 'f')
            while (idx > 0 && tl_rec[c][idx - 1].xq == 0) --idx;
        tl_px[c].push_back({tl_step[c], kind == 'f' ? idx - 1 : idx, kind, (int8_t)site, (int8_t)half, (int16_t)grf});
    }
    void tl_check_done() { // decode_verify_tp, main thread, after every card finished the check
        if (tl_ca < 0) return;
        const long k = tl_ckn[0];
        if (k != tl_ca - 1 && k != tl_cb) return;
        for (int c = 0; c < o.tp; ++c) {
            if (tl_done[c]) continue;
            tl_calibrate(c, 10000 + (int)k);
            if (k == tl_cb) tl_flush(c);
        }
    }
    void tl_end(int c) { // tp_card_step's end (card thread; its queue is empty)
        if (!tl_on[c]) return;
        tl_on[c] = false;
        tl_st[c].push_back({tl_step[c], tl_t0[c], tl_now()});
    }
    // decode_step_tp, main thread, after every card finished the step (nothing runs beside it): a clock pair per
    // card after steps a-1 and b only (four ~12.5 us clock brackets, ~50 us per card: after every step the six
    // cards' calibrations put ~0.28 ms of host time between the window's steps, tl85 2026-11-11), and the
    // window's file after step b
    void tl_step_done() {
        const bool last = !skip_head && trace_step == tl_b;
        if (skip_head || (trace_step != tl_a - 1 && trace_step != tl_b)) return;
        for (int c = 0; c < o.tp; ++c) {
            if (tl_done[c]) continue;
            tl_calibrate(c, trace_step);
            if (last) tl_flush(c);
        }
    }
    // card c's window to the file (after its last step: every event is complete)
    void tl_flush(int c) {
        if (tl_done[c]) return;
        tl_done[c] = true;
        tl_on[c] = false;
        struct V { int64_t s, e, sub; };
        std::vector<V> v(tl_rec[c].size());
        for (size_t i = 0; i < v.size(); ++i) {
            auto &ev = tl_rec[c][i].e;
            ev.wait();
            v[i].s = (int64_t)ev.get_profiling_info<sycl::info::event_profiling::command_start>();
            v[i].e = (int64_t)ev.get_profiling_info<sycl::info::event_profiling::command_end>();
            v[i].sub = (int64_t)ev.get_profiling_info<sycl::info::event_profiling::command_submit>();
        }
        // device ns -> host ns: unwrapped against the first pair (kernel timestamps keep tl_kbits bits), then
        // linear between the two pairs around d (or the two nearest); one pair: its offset only
        const double range = tl_kbits[c] && tl_kbits[c] < 64
                                 ? std::ldexp((double)(tl_res[c] ? tl_res[c] : 1), (int)tl_kbits[c]) : 0.0;
        const double ref = tl_cal[c].empty() ? 0.0 : (double)tl_cal[c][0].dev_ns;
        auto unwrap = [&](double d) {
            if (range <= 0) return d;
            double x = std::fmod(d - ref, range);
            if (x < -range / 2) x += range;
            if (x >= range / 2) x -= range;
            return ref + x;
        };
        std::vector<std::pair<double, double>> P;
        for (auto &k : tl_cal[c])
            if (k.ok) P.push_back({unwrap((double)k.dev_ns), (double)k.host_ns});
        std::sort(P.begin(), P.end());
        auto conv = [&](int64_t di) -> long long {
            if (P.empty()) return (long long)di; // no clock pair: the card's own timer (not aligned)
            const double d = unwrap((double)di);
            if (P.size() == 1) return std::llround(P[0].second + (d - P[0].first));
            size_t j = (size_t)(std::upper_bound(P.begin(), P.end(), std::make_pair(d, 1e300)) - P.begin());
            const size_t i0 = j == 0 ? 0 : std::min(j - 1, P.size() - 2), i1 = i0 + 1;
            const double dd = P[i1].first - P[i0].first;
            const double sl = dd > 0 ? (P[i1].second - P[i0].second) / dd : 1.0;
            return std::llround(P[i0].second + (d - P[i0].first) * sl);
        };
        std::lock_guard<std::mutex> lk(tl_mu);
        if (!tl_f) return;
        for (auto &r : tl_rec[c]) {
            auto it = tl_ids.find(r.name);
            if (it == tl_ids.end()) {
                const int id = (int)tl_ids.size();
                tl_ids.emplace(r.name, id);
                std::fprintf(tl_f, "kname %d %s\n", id, r.name);
            }
        }
        for (auto &k : tl_cal[c])
            std::fprintf(tl_f, "cal %d %d %d %llu %lld %lld %lld %lld\n", c, k.step, k.ok, (unsigned long long)k.ticks,
                         (long long)k.dev_ns, (long long)k.host_ns, (long long)k.lo, (long long)k.hi);
        for (auto &w : tl_st[c]) std::fprintf(tl_f, "st %d %d %lld %lld\n", w.step, c, (long long)w.a, (long long)w.b);
        for (auto &w : tl_hw[c]) std::fprintf(tl_f, "hw %d %d %lld %lld\n", w.step, c, (long long)w.a, (long long)w.b);
        int step = -1, idx = 0;
        std::vector<int> sidx(v.size()); // (OWN_TIMELINE_PROMPT: a record's index in its step, for the px lines)
        for (size_t i = 0; i < v.size(); ++i) {
            const auto &r = tl_rec[c][i];
            if (r.step != step) step = r.step, idx = 0;
            sidx[i] = idx;
            std::fprintf(tl_f, "%d %d %d %d %lld %lld %lld %lld %lld %lld %d %d %d %d\n", r.step, c, idx++, tl_ids[r.name],
                         (long long)r.host_ns, conv(v[i].s), conv(v[i].e), (long long)v[i].s, (long long)v[i].e,
                         (long long)v[i].sub, (int)r.xpart, (int)r.xmode, (int)r.xk, (int)r.xq);
        }
        for (auto &m : tl_px[c]) {
            const bool ok = m.idx < v.size() && tl_rec[c][m.idx].step == m.step;
            std::fprintf(tl_f, "px %d %d %c %d %d %d %d\n", m.step, c, m.kind, (int)m.site, (int)m.half,
                         ok ? sidx[m.idx] : -1, (int)m.grf);
        }
        std::fflush(tl_f);
        std::fprintf(stderr, "OWN_TIMELINE: card %d: %zu launches of %s %d-%d -> %s (%zu clock pairs)\n", c, v.size(),
                     tl_pa > 0 ? "prompt blocks" : "answer steps", tl_pa > 0 ? tl_pa : tl_a, tl_pa > 0 ? tl_pb : tl_b,
                     tl_path, P.size());
        tl_rec[c] = {};
        tl_hw[c] = {};
        tl_st[c] = {};
        tl_px[c] = {};
    }
    bool tp_hostprof = getenv("OWN_TP_HOSTPROF") != nullptr; // host time per card thread: busy vs blocked
    double tph_step[TILES] = {}, tph_wait[TILES] = {};
    long tph_n = 0;
    void twait(int c) {
        const int64_t tw0 = tl_on[c] ? tl_now() : 0; // OWN_TIMELINE: the host's queue waits in the window
        if (!tp_hostprof || o.tp <= 1) {
            qs[c].wait();
        } else {
            const double t0 = now_s();
            qs[c].wait();
            tph_wait[c] += now_s() - t0;
        }
        if (tw0) tl_hw[c].push_back({tl_step[c], tw0, tl_now()});
    }
    long tlen[TILES][4] = {};         // rows of each kv source on card c (tp: every card publishes for itself)
    act_t *teng[TILES][2] = {};       // engram rows of layers 1 / 14, uploaded at step start

    // the attention layout (HeadLay): units of 4 heads per card from OWN_TP_HEADS (use), else whole groups (8c/N)
    void head_layout(HeadLay &h, bool use) const {
        const int N = o.tp;
        const unsigned U = (unsigned)g.qh / 4, ur = (unsigned)g.ototal / U, hd = (unsigned)g.hd;
        if (g.qh % 8 || g.ototal % U || ur % 4) throw std::runtime_error("tensor parallel: head units");
        unsigned u[TILES + 1] = {};
        for (int c = 0; c <= N; ++c) u[c] = use ? (c ? u[c - 1] + (unsigned)o.tp_heads[c - 1] : 0u) : 2u * (unsigned)(8 * c / N);
        h = HeadLay{};
        for (int c = 0; c < N; ++c) {
            const unsigned u0 = u[c], u1 = u[c + 1];
            if (u1 <= u0) throw std::runtime_error("tensor parallel: a card without heads");
            h.hq0[c] = (int)(4 * u0), h.hq1[c] = (int)(4 * u1);
            h.oa0[c] = u0 * ur, h.oa1[c] = u1 * ur;
            h.la[c] = (u0 + (u0 & 1)) * ur, h.lb[c] = (u1 - (u1 & 1)) * ur;
            if (h.lb[c] < h.la[c]) h.lb[c] = h.la[c];
            auto add = [&](int d, unsigned unit, unsigned rows_unit) { // pull unit's heads from d for rows_unit
                const int k = h.np[c]++;
                h.pd[c][k] = d;
                h.pb0[c][k] = 4 * unit * hd, h.pb1[c][k] = 4 * (unit + 1) * hd;
                h.sa[c][k] = rows_unit * ur, h.sb[c][k] = (rows_unit + 1) * ur;
            };
            if (u0 & 1) add(c - 1, u0 - 1, u0); // the group's first half is the previous card's last unit
            if (u1 & 1) add(c + 1, u1, u1 - 1); // its second half the next card's first unit
            h.split |= h.np[c] > 0;
        }
    }
    // OWN_QB_OFF (qb-off-1): every card with the most heads (16 on six cards: cards 2 and 5) gets its two
    // neighbours (c - 1, c + 1 mod N), which must hold the fewest heads and help no one else, as helpers: the left
    // one computes its first k heads, the right one its last k; it keeps the middle 16 - 2k. A helper's heads come
    // from its own attn_q_b slice when OWN_TP_HEADS_MIN's union holds them (six cards: cards 1 and 4), else from an
    // extra copy (cards 3 and 0: k x 512 rows per layer)
    void qbo_setup() {
#ifdef OWN41_ACT_BF16
        throw std::runtime_error("OWN_QB_OFF: f32 activations only");
#else
        // (OWN_QB_OFF_M: k per block size, the same roles; kx = the widest of all, which sizes the extra copies)
        const int N = o.tp, k = (int)o.qb_off, kx = qbo_kx();
        if (hl[0].split) throw std::runtime_error("OWN_QB_OFF: one-token steps with whole attention groups only "
                                                  "(OWN_TP_HEADS needs OWN_TP_HEADS_MIN with it)");
        if (o.qb_off_wg < 1 || o.qb_off_wg > 4) throw std::runtime_error("OWN_QB_OFF_WG: 1 to 4");
        int mn = 1 << 30, mx = 0;
        for (int c = 0; c < N; ++c) mn = std::min(mn, thq1[c] - thq0[c]), mx = std::max(mx, thq1[c] - thq0[c]);
        if (N < 3 || mx == mn) throw std::runtime_error("OWN_QB_OFF: no card holds more heads than another");
        if (2 * kx >= mx || mn + kx > mx)
            throw std::runtime_error("OWN_QB_OFF: at most " + std::to_string(std::min(mx - mn, (mx - 1) / 2)) +
                                     " heads per helper");
        for (int m = 2; m <= 6; ++m) {
            const int km = (int)o.qb_off_m[m];
            if (!km) continue;
            // the heavy card's rows stay in WsTab's 4,096 - 8,192-row picks; blocks in hl[0] (whole groups)
            if ((mx - 2 * km) * g.hd < 4096) throw std::runtime_error("OWN_QB_OFF_M: at most 4 heads per helper");
            if (o.tp_heads_min > 1 && (unsigned)m >= o.tp_heads_min)
                throw std::runtime_error("OWN_QB_OFF_M: blocks of " + std::to_string(m) +
                                         " tokens take OWN_TP_HEADS_MIN's layout");
        }
        for (int c = 0; c < N; ++c) qbo[c] = QbOff{};
        for (int c = 0; c < N; ++c) {
            if (thq1[c] - thq0[c] != mx) continue;
            const int lft = (c + N - 1) % N, rgt = (c + 1) % N;
            for (int d : {lft, rgt})
                if (thq1[d] - thq0[d] != mn || qbo[d].role)
                    throw std::runtime_error("OWN_QB_OFF: card " + std::to_string(c) + " has no free light neighbour " +
                                             std::to_string(d));
            qbo[c] = {1, -1, thq0[c] + k, thq1[c] - k, {lft, rgt}, false};
            qbo[lft] = {2, c, thq0[c], thq0[c] + k, {-1, -1}, false, thq0[c], thq0[c] + kx};
            qbo[rgt] = {2, c, thq1[c] - k, thq1[c], {-1, -1}, false, thq1[c] - kx, thq1[c]};
        }
        for (int c = 0; c < N; ++c)
            if (qbo[c].role == 2) qbo[c].own_w = qst0[c] <= qbo[c].hx0 && qbo[c].hx1 <= qst1[c];
        int n = 0;
        for (int c = 0; c < N && k; ++c) // (OWN_QB_OFF_M alone: one-token steps keep today's order)
            if (qbo[c].role == 2) qbo_ord[n++] = c;
        for (int c = 0; c < N && k; ++c)
            if (qbo[c].role != 2) qbo_ord[n++] = c;
        std::fprintf(stderr, "query-b offload (OWN_QB_OFF=%d, %u push groups; blocks OWN_QB_OFF_M=%u,%u,%u,%u,%u):", k,
                     o.qb_off_wg, o.qb_off_m[2], o.qb_off_m[3], o.qb_off_m[4], o.qb_off_m[5], o.qb_off_m[6]);
        for (int c = 0; c < N; ++c)
            if (qbo[c].role == 1)
                std::fprintf(stderr, " card %d (heads %d-%d): card %d computes up to %d-%d (%s), card %d %d-%d (%s);", c,
                             thq0[c], thq1[c] - 1, qbo[c].from[0], qbo[qbo[c].from[0]].hx0, qbo[qbo[c].from[0]].hx1 - 1,
                             qbo[qbo[c].from[0]].own_w ? "own rows" : "extra copy", qbo[c].from[1],
                             qbo[qbo[c].from[1]].hx0, qbo[qbo[c].from[1]].hx1 - 1,
                             qbo[qbo[c].from[1]].own_w ? "own rows" : "extra copy");
        std::fprintf(stderr, "\n");
#endif
    }
    // output-a rows of card c for nslot tokens in layout h: f(r0, r1) launches the rows [r0, r1) (whole groups or
    // half of one group, so row r reads the group (r - r0) / (ototal / 8) after r0's). With split groups: publish
    // this card's head outputs, run the rows of whole groups, wait for the partners' and copy them (XchgPair, arena
    // offset xhoM, a token's head outputs qh * hd floats apart), then the split groups' rows. Every card counts
    // the exchange (the flag numbers stay the same on all cards).
    template <typename F> void oa_run(int c, const HeadLay &h, unsigned nslot, F &&f) {
        if (!h.split) { f(h.oa0[c], h.oa1[c]); return; }
        const uint32_t seq = ++xseq[c];
        if (h.np[c]) pair_x(c, h, nslot, seq, 1);
        if (h.la[c] < h.lb[c]) f(h.la[c], h.lb[c]);
        if (!h.np[c]) return;
        pair_x(c, h, nslot, seq, 2);
        if (px_q[c]) px_wait(c, px_last[c]); // OWN_PX: the split rows read the partner's head outputs
        for (int k = 0; k < h.np[c]; ++k) f(h.sa[c][k], h.sb[c][k]);
    }
    void pair_x(int c, const HeadLay &h, unsigned nslot, uint32_t seq, int mode) {
        float *P[6] = {};
        for (int d = 0; d < o.tp; ++d) P[d] = (float *)xpeer[c][d];
        // (OWN_PX: a half's head outputs from its first token on, px_tok; 0 otherwise)
        ops41sycl::XchgPair x{h.np[c], c, {h.pd[c][0], h.pd[c][1]}, {h.pb0[c][0], h.pb0[c][1]}, {h.pb1[c][0], h.pb1[c][1]},
                              xhoM + (unsigned)px_tok * (unsigned)obs(), (unsigned)obs(),
                              nslot, seq, XSPIN, mode};
        size_t nv = 0;
        for (int k = 0; k < h.np[c]; ++k) nv += (size_t)nslot * ((h.pb1[c][k] - h.pb0[c][k]) / 4);
        const size_t nwg = mode == 1 ? 1 : std::clamp<size_t>((nv + 511) / 512, 1, 64);
        float *p0 = P[0], *p1 = P[1], *p2 = P[2], *p3 = P[3], *p4 = P[4], *p5 = P[5];
        uint32_t *err = xerr[c];
        auto body = [&](sycl::handler &hh) { // (one kernel for both queues)
            hh.parallel_for(sycl::nd_range<1>(nwg * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                x(it, p0, p1, p2, p3, p4, p5, err);
            });
        };
        auto e = px_q[c] ? px_submit(c, body) : qs[c].submit(body); // OWN_PX: on the exchange queue
        kev(c, kname<ops41sycl::XchgPair>(), e);
        if (px_q[c]) px_note(c, seq, 2, mode);
    }

    // rows of tensor n held by card c (all rows unless tp splits it)
    std::pair<unsigned, unsigned> tp_rows(const std::string &n, const WeightTab::E &e, int c) const {
        const unsigned R = (unsigned)e.rows;
        if (o.tp <= 1) return {0, R};
        auto need = [&](long want) {
            if (e.rows != want) throw std::runtime_error("tensor parallel: unexpected rows in " + n);
        };
        if (n == "output.weight") { need(g.vocab); return {(unsigned)tv0[c], (unsigned)tv1[c]}; }
        // the DSpark draft ("dsp." names, same layer geometry as the target): split as the target's layers;
        // its input projection by model rows, its Markov output rows by vocabulary
        const bool dsp = n.rfind("dsp.", 0) == 0;
        // (dsp.fc.weight, 15360 columns, is not packable: the generic rows read the whole matrix, so every
        // card holds all of it and projects the features alone, without an exchange)
        if (dsp && n == "dsp.markov_w2.weight") { need(g.vocab); return {(unsigned)tv0[c], (unsigned)tv1[c]}; }
        // OWN_DR_FC_SPLIT (default): dsp.fc by model rows like attn_output_b, its rows all-gathered in dr_inject
        if (dsp && n == "dsp.fc.weight" && o.dr_fc_split) { need(g.h); return {(unsigned)td0[c], (unsigned)td1[c]}; }
        const std::string nl = dsp ? n.substr(4) : n;
        if (layer_of_name(nl) < 0) return {0, R};
        const std::string suf = nl.substr(nl.find('.', 4) + 1);
        // (the target: the rows of both its layouts, hl[0] and hl[2]; the draft: hl[1]'s)
        const HeadLay &h = hl[1];
        if (suf == "attn_q_b.weight") {
            need((long)g.qh * g.hd);
            if (dsp) return {(unsigned)(h.hq0[c] * g.hd), (unsigned)(h.hq1[c] * g.hd)};
            return {(unsigned)(qst0[c] * g.hd), (unsigned)(qst1[c] * g.hd)};
        }
        if (suf == "attn_output_a.weight") {
            need(g.ototal);
            if (dsp) return {h.oa0[c], h.oa1[c]};
            return {ost0[c], ost1[c]};
        }
        if (suf == "attn_output_b.weight" || suf == "ffn_down_exps.weight" || suf == "ffn_down_shexp.weight") {
            need(g.h);
            return {(unsigned)td0[c], (unsigned)td1[c]};
        }
        if (suf == "engram_kv.weight" && o.eng_split) {
            need(5L * g.h);
            return {(unsigned)te0[c], (unsigned)te1[c]};
        }
        if (suf == "ffn_gate_exps.weight" || suf == "ffn_up_exps.weight" || suf == "ffn_gate_shexp.weight" ||
            suf == "ffn_up_shexp.weight") {
            need(g.mid);
            return {(unsigned)tm0[c], (unsigned)tm1[c]};
        }
        return {0, R};
    }

#ifndef OWN41_ACT_BF16
    void tp_setup() {
        const int N = o.tp;
        if (g.ototal % 8 || g.qh % 8 || g.h % 16 || g.mid % 16 || g.ototal / 8 * 8 != g.ototal || g.oin != g.qh / 8 * g.hd)
            throw std::runtime_error("tensor parallel: geometry");
        // rows [a, b) of n for card c in units of al, shares by weight w (all 0: equal, u * c / N as before)
        for (const int *w : {o.tp_w, o.tp_vw}) {
            int nz = 0;
            for (int d = 0; d < N; ++d) nz += w[d] > 0;
            if (nz != 0 && nz != N) throw std::runtime_error("tensor parallel: OWN_TP_WEIGHTS needs a weight per card");
        }
        auto split = [&](int n, int c, int al, const int *w) {
            long W = 0, Wc = 0;
            for (int d = 0; d < N; ++d) {
                const long wd = w[d] > 0 ? w[d] : 1;
                if (d < c) Wc += wd;
                W += wd;
            }
            const long u = n / al, wc = w[c] > 0 ? w[c] : 1;
            const int a = (int)(u * Wc / W) * al, b = c + 1 == N ? n : (int)(u * (Wc + wc) / W) * al;
            return std::pair<int, int>{a, b};
        };
        for (int c = 0; c < N; ++c) {
            tog0[c] = 8 * c / N;
            tog1[c] = 8 * (c + 1) / N;
            if (tog1[c] <= tog0[c]) throw std::runtime_error("tensor parallel: more cards than output groups");
            thq0[c] = tog0[c] * g.qh / 8;
            thq1[c] = tog1[c] * g.qh / 8;
            std::tie(tm0[c], tm1[c]) = split(g.mid, c, 16, o.tp_w);
            std::tie(td0[c], td1[c]) = split(g.h, c, 16, o.tp_w);
            std::tie(tv0[c], tv1[c]) = split(g.vocab, c, 16, o.tp_vw);
            std::tie(te0[c], te1[c]) = split(5 * g.h, c, 16, o.tp_w);
            if ((thq1[c] - thq0[c]) % 4) throw std::runtime_error("tensor parallel: heads per card % 4");
            if (tm1[c] <= tm0[c] || td1[c] <= td0[c] || tv1[c] <= tv0[c] || te1[c] <= te0[c])
                throw std::runtime_error("tensor parallel: a card without rows (OWN_TP_WEIGHTS)");
            if (o.qkv_split) { // qkv-1: equal shares of the 1,792 q_a + kv rows (16-row units: 64-byte lines of their own)
                static const int eq[6] = {};
                const auto [a, b] = split((int)QKN, c, 16, eq);
                qkr0[c] = (unsigned)a, qkr1[c] = (unsigned)b;
            }
        }
        if (o.qkv_split) {
            const char *why = g.qrank + g.hd != (int)QKN || g.h != 5120 ? "model shape"
                              : o.k7                                  ? "OWN_K7"
                              : o.xtail                               ? "OWN_XTAIL"
                              : o.xll                                 ? "OWN_XLL"
                              : !o.dev_index ? "OWN_DEV_INDEX=0: a serial step's host top-k would wait behind the gather"
                                                                      : nullptr;
            if (why) {
                std::fprintf(stderr, "OWN_QKV_SPLIT: off (%s)\n", why);
                o.qkv_split = 0;
            } else {
                if (o.qkv_wg != 512 && o.qkv_wg != 128) throw std::runtime_error("OWN_QKV_WG: 128 or 512");
                if (o.qkv_form != 1 && o.qkv_form != 2) throw std::runtime_error("OWN_QKV_FORM: 1 or 2");
                std::fprintf(stderr, "OWN_QKV_SPLIT=%u: q_a + kv rows per card", o.qkv_split);
                for (int c = 0; c < N; ++c) std::fprintf(stderr, " [%u, %u)", qkr0[c], qkr1[c]);
                std::fprintf(stderr, "; XchgQ from %u tokens, work-groups of %u, block form %u\n", o.qkv_xq, o.qkv_wg,
                             o.qkv_form);
            }
        }
        if (o.prt) { // prt-1 (OWN_PRT): bit 2 needs qkv-1's arena slots of 1,792 floats (model shape)
            if ((o.prt & 2u) && (g.qrank + g.hd != (int)QKN || g.h != 5120)) {
                std::fprintf(stderr, "OWN_PRT bit 2 (q_a + kv): off (model shape)\n");
                o.prt &= ~2u;
            }
            std::fprintf(stderr, "OWN_PRT=%u:%s%s%s; blocks / halves of %u..%d tokens; token weights %d,%d,%d,%d,%d,%d (16-token units)\n",
                         o.prt, (o.prt & 1u) ? " router by tokens" : "", (o.prt & 2u) ? " q_a + kv by tokens (OWN_PX halves)" : "",
                         (o.prt & 12u) ? " (diagnostic: old phase order)" : "",
                         o.prt_min, MTX, o.prt_w[0], o.prt_w[1], o.prt_w[2], o.prt_w[3], o.prt_w[4], o.prt_w[5]);
        }
        if (o.skip39 || o.skip39_check) // skip39-1
            std::fprintf(stderr, "OWN_SKIP39%s: prompt blocks without the prompt's last token: layer %d %s (skip39-1)\n",
                         o.skip39_check ? "_CHECK" : "", o.layer_end - 1,
                         o.skip39_check ? "runs in full, its kept key rows again into shadow buffers, compared bitwise on the card"
                                        : "runs its kept key rows only");
        {
            int nz = 0, sum = 0;
            for (int d = 0; d < N; ++d) nz += o.tp_heads[d] > 0, sum += o.tp_heads[d];
            if (nz != 0 && (nz != N || sum != g.qh / 4))
                throw std::runtime_error("tensor parallel: OWN_TP_HEADS needs units of 4 heads per card, " +
                                         std::to_string(g.qh / 4) + " in all");
#ifdef OWN41_ACT_BF16
            if (nz) throw std::runtime_error("OWN_TP_HEADS: f32 activations only");
#endif
            if (nz && o.xtail) throw std::runtime_error("OWN_TP_HEADS: not with OWN_XTAIL");
            const bool dual = nz && o.tp_heads_min > 1;
            head_layout(hl[0], nz != 0 && !dual);
            head_layout(hl[1], nz != 0 && o.tp_heads_dr);
            head_layout(hl[2], nz != 0);
            for (int c = 0; c < N; ++c) {
                thq0[c] = hl[0].hq0[c], thq1[c] = hl[0].hq1[c];
                qst0[c] = std::min(hl[0].hq0[c], hl[2].hq0[c]), qst1[c] = std::max(hl[0].hq1[c], hl[2].hq1[c]);
                ost0[c] = std::min(hl[0].oa0[c], hl[2].oa0[c]), ost1[c] = std::max(hl[0].oa1[c], hl[2].oa1[c]);
            }
            if (nz) {
                std::fprintf(stderr, "tensor parallel heads per card%s%s:", o.tp_heads_dr ? " (draft too)" : "",
                             dual ? (" (blocks of >= " + std::to_string(o.tp_heads_min) + " tokens)").c_str() : "");
                for (int c = 0; c < N; ++c) {
                    std::fprintf(stderr, " %d", hl[2].hq1[c] - hl[2].hq0[c]);
                    for (int k = 0; k < hl[2].np[c]; ++k) std::fprintf(stderr, "%s%d", k ? "," : "<->", hl[2].pd[c][k]);
                }
                std::fprintf(stderr, "\n");
            }
        }
        if (o.qb_off || qbm_any()) qbo_setup();
        if (o.tp_w[0] > 0 || o.tp_vw[0] > 0) {
            std::fprintf(stderr, "tensor parallel rows per card (mid / model / vocab):");
            for (int c = 0; c < N; ++c)
                std::fprintf(stderr, " %d/%d/%d", tm1[c] - tm0[c], td1[c] - td0[c], tv1[c] - tv0[c]);
            std::fprintf(stderr, "\n");
        }
        xoa = 1024; // [0, 1024): flags, uint32 16 * card
        xob = xoa + (unsigned)g.ototal;
        xact = xob + (unsigned)g.h;
        xeng = xact + 7 * (unsigned)g.mid; // two engram layers' kv rows, 5 * h each
#ifndef OWN41_ACT_BF16
        mt_offsets(xeng + 10 * (size_t)g.h); // the multi-token step's regions follow
        const size_t nf = xeng + 10 * (size_t)g.h + mt_arena_floats();
#else
        const size_t nf = xeng + 10 * (size_t)g.h;
#endif
        // OWN_QB_OFF: s.q of every card at the arena's end (16-float aligned), where the helpers store their rows
        if (o.qb_off) xq = (nf + 15) & ~(size_t)15;
        size_t nfq = o.qb_off ? xq + (size_t)g.qh * g.hd : nf;
        if (qbm_any()) { // OWN_QB_OFF_M: a helper's staging after it (6 tokens x the widest k heads)
            xqm = (nfq + 15) & ~(size_t)15;
            nfq = xqm + (size_t)6 * qbo_kx() * g.hd;
        }
        if ((o.qb_off || qbm_any()) && nfq > (size_t)UINT32_MAX) throw std::runtime_error("OWN_QB_OFF: arena offsets");
        if (o.qkv_split || (o.prt & 2u)) { // qkv-1: the gathered q_a + kv rows, 64-byte aligned: 8 slots (blocks of up to 6 tokens),
                           // with bit 8 one per token of the largest block (mtba_n); prt-1 bit 2 (OWN_PRT): also mtba_n
            qk_slots = (o.qkv_split & 8u) || (o.prt & 2u) ? (unsigned)mtba_n() : 8u;
            xqk = (nfq + 15) & ~(size_t)15;
            nfq = xqk + (size_t)qk_slots * QKN;
            if (nfq > (size_t)UINT32_MAX) throw std::runtime_error("OWN_QKV_SPLIT: arena offsets");
        }
        if (o.idx_dsplit) { // idxsplit-2 (OWN_IDX_DSPLIT): the one-token index scores, max_seq + 64 rows (+ 128 spare;
                            // the shares end at T_ = rows rounded up to 32 <= max_seq + 31), 64-byte aligned
            xscD = (nfq + 15) & ~(size_t)15;
            nfq = xscD + (size_t)max_seq + 64 + 128;
            if (o.idx_dsplit & 2u) { // bit 2: blocks of up to 6 tokens, token t's rows at xscM + t * (max_seq + 64)
                xscM = (nfq + 15) & ~(size_t)15;
                nfq = xscM + (size_t)6 * ((size_t)max_seq + 64) + 128;
            }
            if (nfq > (size_t)UINT32_MAX) throw std::runtime_error("OWN_IDX_DSPLIT: arena offsets");
        }
        if (o.idx_dtopk) { // dtopk-1 (OWN_IDX_DTOPK): the candidate area, o.tp chunks of the largest layer's pairs (rows
                           // up to max_seq: layer 20's, with its blocks), 64-byte aligned
            const DtkGeo q = dtk_geo((int)(((size_t)max_seq + 31) / 32 * 32), true);
            if ((size_t)max_seq + 64 >= ((size_t)1 << 24))
                throw std::invalid_argument("OWN_IDX_DTOPK: the row indices travel as floats (exact below 2^24 rows)");
            if (ops41sycl::qsel_span(o.tp * (int)q.nr) > 96 || ops41sycl::qsel_span(o.tp * (int)q.nb) > 96)
                throw std::invalid_argument("OWN_IDX_DTOPK: max_seq beyond one merge work-group (96 x 1,024 candidates)");
            xscK = (nfq + 15) & ~(size_t)15;
            dtk_umax = q.u;
            nfq = xscK + (size_t)o.tp * q.u + 64;
            if (nfq > (size_t)UINT32_MAX) throw std::runtime_error("OWN_IDX_DTOPK: arena offsets");
            std::fprintf(stderr, "OWN_IDX_DTOPK=%u: idxsplit-2's one-token layers select by candidates from %ld rows (layer "
                                 "20 past 2,048 blocks)%s; candidate area at arena float %zu, %zu floats (at max_seq: %d + %d "
                                 "work-groups per card, %u + %u pairs)\n", o.idx_dtopk, std::max(o.idx_dtopk_min, o.idx_dsplit_min),
                         o.idx_dtopk == 2 ? ", + the gather and the full selects into shadows, compared on the card" : "",
                         xscK, (size_t)o.tp * q.u, q.gr, q.gb, q.nr, q.nb);
            if (o.idx_dtopk_m && xscM) { // dtopk-2: one such area per token of a check block (up to 6), token-major
                xscKM = (nfq + 15) & ~(size_t)15;
                nfq = xscKM + (size_t)6 * o.tp * q.u + 64;
                if (nfq > (size_t)UINT32_MAX) throw std::runtime_error("OWN_IDX_DTOPK_M: arena offsets");
                std::fprintf(stderr, "OWN_IDX_DTOPK_M=%u: checks' split index layers (blocks of 1-6 tokens, layers 2-20) select "
                                     "by candidates, per token as dtopk-1%s; candidate area at arena float %zu, %zu floats\n",
                             o.idx_dtopk_m, o.idx_dtopk_m == 2 ? ", + the gather and the full selects, compared on the card" : "",
                             xscKM, (size_t)6 * o.tp * q.u);
            } else if (o.idx_dtopk_m) {
                std::fprintf(stderr, "OWN_IDX_DTOPK_M: off (no idxsplit-2 block score area)\n");
                o.idx_dtopk_m = 0;
            }
        }
        if (o.xll && xw_path) {
            std::fprintf(stderr, "OWN_XLL: off (OWN_XWAIT's exchanges record their waits; XchgPull)\n");
            o.xll = 0;
        }
        if (o.xll) { // OWN_XLL: every region's outbox at xll_ob(its offset), past everything else
            if (o.xll != 16 && o.xll != 64) throw std::runtime_error("OWN_XLL: 16 or 64 (unit bytes)");
            if (o.xll_quick > 8) throw std::runtime_error("OWN_XLL_QUICK: at most 8 (each is a read of every pending unit)");
            xlb = (nfq + 15) & ~(size_t)15;
            nfq = xll_ob(nfq) + 64;
            if (nfq > (size_t)UINT32_MAX) throw std::runtime_error("OWN_XLL: arena offsets");
        }
        if (o.px_bcs) { // OWN_PX_BCS: the copy flags (sender d at xbf + 16 d, one 64-byte line each), past everything else
            if (!o.px || o.tp < 2) throw std::runtime_error("OWN_PX_BCS: needs OWN_PX=1 and OWN_TP > 1");
            xbf = (nfq + 15) & ~(size_t)15;
            nfq = xbf + 16 * 6 + 16;
            if (nfq > (size_t)UINT32_MAX) throw std::runtime_error("OWN_PX_BCS: arena offsets");
        }
        for (int c = 0; c < N; ++c) {
            xarena[c] = dalloc<float>(c, nfq);
            xcnt[c] = dalloc<uint32_t>(c, 16);
            qs[c].memset(xcnt[c], 0, 64);
            if (o.xpush2) x2cnt[c] = dalloc<uint32_t>(c, 32); // OWN_XPUSH2: XchgQ's phase / done counters (zeroed)
            if (o.xll) {
                xlcnt[c] = dalloc<uint32_t>(c, 16);
                qs[c].memset(xlcnt[c], 0, 64);
                qs[c].memset(xarena[c] + xlb, 0, (nfq - xlb) * sizeof(float)); // (unit numbers 0: none yet)
            }
            attc[c] = dalloc<uint32_t>(c, 16);
            qs[c].memset(attc[c], 0, 64);
            if (o.idx_dsplit_check) ixd_cnt[c] = dalloc<uint32_t>(c, 16); // (zeroed)
            if (o.idx_dtopk == 2) { // dtopk-1 check: the counts (zeroed), the full selects' list, block list and marks
                dtk_cnt[c] = dalloc<uint32_t>(c, 16);
                dtk_l2[c] = dalloc<int32_t>(c, 512 + 64);
                dtk_bl2[c] = dalloc<int32_t>(c, 2048 + 64);
                dtk_cd2[c] = dalloc<uint8_t>(c, (size_t)max_seq + 64);
            }
            if (o.idx_filt || o.idx_filt_ck) { // idxfilt: the queries' BF16 parts, bound factors, row norms, maxima,
                                              // thresholds (=2: the check's shadows)
                // idxmem-1: rows for ifl_cap() tokens (a card's split share, a check), not MTX: the maxima were
                // MTX x max_seq / 8 floats (128 MiB per card at 1M, where 1M + guessing had no room)
                const size_t T = ifl_tcap = ifl_cap();
                ifl_bh[c] = dalloc<uint16_t>(c, T * 4096);
                ifl_bl[c] = dalloc<uint16_t>(c, T * 4096);
                ifl_ac[c] = dalloc<float>(c, T + 16);
                ifl_n2[c] = dalloc<float>(c, (size_t)max_seq + 64);
                ifl_cms = (size_t)max_seq / 8 + 64;
                ifl_cm[c] = dalloc<float>(c, T * ifl_cms);
                ifl_thr[c] = dalloc<float>(c, T * 2 + 16);
                if (o.idx_filt == 2) {
                    ifl_cnt[c] = dalloc<uint32_t>(c, 16);
                    ifl_ox2[c] = dalloc<int32_t>(c, T * 512 + 64);
                    ifl_bl2[c] = dalloc<int32_t>(c, T * (2048 + 64) + 64);
                    ifl_cd2[c] = dalloc<uint8_t>(c, T * ((size_t)max_seq + 64) + 64);
                }
            }
            if (o.idx_dtopk_m == 2) { // dtopk-2 check: the counts (zeroed), 6 tokens' shadow lists, block lists and marks
                dtkm_cnt[c] = dalloc<uint32_t>(c, 16);
                dtkm_l2[c] = dalloc<int32_t>(c, (size_t)6 * 512 + 64);
                dtkm_bl2[c] = dalloc<int32_t>(c, (size_t)6 * (2048 + 64) + 64);
                dtkm_cd2[c] = dalloc<uint8_t>(c, (size_t)6 * ((size_t)max_seq + 64) + 64);
            }
            if (xw_path) { // OWN_XWAIT ring (zeroed)
#ifndef OWN41_XWAIT
                throw std::runtime_error("OWN_XWAIT needs the diagnostic build (icpx ... -DOWN41_XWAIT): the exchange "
                                         "kernels with wait clocks are not in this one");
#endif
                xw_d[c] = dalloc<uint32_t>(c, (size_t)XW_N * 16);
            }
            xerr[c] = sycl::malloc_host<uint32_t>(4, ctxs[c]);
            if (!xerr[c]) throw std::runtime_error("host error word");
            std::memset(xerr[c], 0, 16);
            touch(c, xerr[c]);
            auto &s = sc[c];
            s.oa = xarena[c] + xoa;
            s.ob = xarena[c] + xob;
            s.act = xarena[c] + xact;
            s.sha = s.act + (size_t)6 * g.mid;
            if (o.qb_off) { // (before mt_alloc copies the scratch)
                s.q = (act_t *)(xarena[c] + xq);
                if (qbo[c].role == 2) qbst[c] = dalloc<float>(c, (size_t)(qbo[c].h1 - qbo[c].h0) * g.hd);
            }
            teng[c][0] = dalloc<act_t>(c, (size_t)24 * g.engram_dim);
            teng[c][1] = dalloc<act_t>(c, (size_t)24 * g.engram_dim);
            if (o.eng_dev) {
                if (g.engram_dim != 256) throw std::runtime_error("OWN_ENG_DEV: engram rows of one Q5_K block expected");
                for (int li = 0; li < 2; ++li) {
                    tengr[c][li] = dalloc<uint8_t>(c, (size_t)24 * 176);
                    for (int f = 0; f < 2; ++f) h_engr[c][li][f].resize((size_t)24 * 176);
                }
            }
#ifndef OWN41_ACT_BF16
            if (any_split()) s.obuf = (act_t *)(xarena[c] + xhoM); // partners read the head outputs
            mt_alloc(c);
#endif
            if (o.head) {
                const int nl = tv1[c] - tv0[c], G = (nl + AM_CH - 1) / AM_CH;
                tlog[c] = dalloc<float>(c, nl);
                tam_v[c] = dalloc<float>(c, G);
                tam_i[c] = dalloc<int32_t>(c, G);
            }
            qs[c].wait();
        }
        for (int d = 0; d < N; ++d) {
            auto zxd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctxs[d]);
            auto zdd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[d]);
            ze_ipc_mem_handle_t h;
            if (zeMemGetIpcHandle(zxd, xarena[d], &h) != ZE_RESULT_SUCCESS)
                throw std::runtime_error("zeMemGetIpcHandle failed on card " + pci[d]);
            for (int c = 0; c < N; ++c) {
                if (c == d) { xpeer[c][d] = xarena[d]; continue; }
                auto zxc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctxs[c]);
                auto zdc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[c]);
                ze_bool_t can = 0;
                if (zeDeviceCanAccessPeer(zdc, zdd, &can) != ZE_RESULT_SUCCESS || !can)
                    throw std::runtime_error("card " + pci[c] + " cannot access card " + pci[d]);
                void *ptr = nullptr;
                if (zeMemOpenIpcHandle(zxc, zdc, h, 0, &ptr) != ZE_RESULT_SUCCESS || !ptr)
                    throw std::runtime_error("zeMemOpenIpcHandle failed: card " + pci[c] + " <- " + pci[d]);
                xpeer[c][d] = ptr;
                touch(c, ptr);
            }
        }
        for (int c = 0; c < N; ++c) qs[c].wait();
        if (o.kv_shard) kvs_map(); // kvshard-1: every card's chunks mapped into every peer's context
        if (o.px_bcs) bcs_setup(); // OWN_PX_BCS: copy lists, own events, the number table (after the arenas are mapped)
        tl_setup(); // OWN_TIMELINE
        if (o.px_big && (!o.px || o.tp < 2)) throw std::runtime_error("OWN_PX_BIG: needs OWN_PX=1 and OWN_TP > 1");
        if (o.k7 && !k7_x_ok())
            std::fprintf(stderr, "OWN_K7=%u: off (needs the push h exchange, OWN_SMALLK_DOTS=8, OWN_NORM_DOTS, no OWN_XTAIL "
                                 "or OWN_XWAIT)\n", o.k7);
        if (xw_path && !(xw_f = std::fopen(xw_path, "w"))) throw std::runtime_error("OWN_XWAIT: cannot write the file");
        if (o.tp_threads)
            for (int c = 0; c < N; ++c) tp_th.emplace_back([this, c] { tp_worker(c); });
        auto pin = [&](pthread_t t, int cpu, const char *who) {
            if (cpu < 0) return;
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(cpu, &cs);
            if (pthread_setaffinity_np(t, sizeof cs, &cs) != 0)
                throw std::runtime_error(std::string("OWN_TP_PIN: cannot pin the ") + who + " thread to CPU " +
                                         std::to_string(cpu));
        };
        for (int c = 0; c < (int)tp_th.size() && c < 6; ++c) pin(tp_th[c].native_handle(), o.tp_pin[c], "card");
        // (the main thread's CPU, OWN_TP_PIN's seventh entry, is set by the runner after the upload: the upload's
        // threads would otherwise inherit it)
    }

    // all-gather of rows [r0, r1) of nslot slots (stride floats) at arena offset off
    // mode 0: push this card's rows and wait for every peer's; 1: push only (the wait is a later exchange's,
    // whose flags come after this one's in every peer's queue); 2: wait only for exchange number seq
    // part (XP_*) names whose rows every card owns (xbounds); the exchanges of one part and slot count take the
    // same form on every card (use_pull decides from all cards' rows), stores (XchgP) or loads (XchgPull)
    uint32_t xchg(int c, unsigned off, unsigned stride, unsigned nslot, unsigned r0, unsigned r1, int mode = 0,
                  uint32_t seq = 0, int part = -1) {
        if (xl2n[c]) xl2_fire(c); // OWN_XL2: queued with the exchange, released by its producer
        float *P[6] = {};
        for (int d = 0; d < o.tp; ++d) P[d] = (float *)xpeer[c][d];
        if (mode != 2) seq = ++xseq[c];
        const int f2 = x2_form(c, part, nslot, mode); // OWN_XPUSH2: 1 XchgP, 2 XchgQ in place of today's form
        if (f2) {
            unsigned b0[6], b1[6];
            xbounds(part, b0, b1);
            if (b0[c] != r0 || b1[c] != r1) throw std::runtime_error("OWN_XPUSH2: rows do not match the part");
        }
        if (f2 == 2) return xq_xchg(c, off, stride, nslot, r0, r1, seq, part, P);
        if (!f2 && use_pull(part, nslot)) {
            ops41sycl::XchgPull x{o.tp, c, off, stride, nslot, {}, {}, seq, XSPIN, mode};
            x.lb = o.xpull_lb ? 1 : 0;
            xbounds(part, x.b0, x.b1);
            if (x.b0[c] != r0 || x.b1[c] != r1) throw std::runtime_error("exchange: rows do not match the part");
            if (o.xll) return xll_xchg(c, x, mode, part, P); // OWN_XLL: one round trip (xr2[c] rides along)
            size_t nv = 0;
            for (int d = 0; d < o.tp; ++d)
                if (d != c) nv += (size_t)nslot * ((x.b1[d] - x.b0[d]) / 4);
            if (xr2[c].on) return xchg_pull2(c, x, nv, mode, part, P); // OWN_MT_DSPLIT: a second region rides along
            const size_t nwg = mode == 1 ? 1 : std::clamp<size_t>((nv + 511) / 512, 4, 64);
            if (px_q[c]) { // OWN_PX: on the exchange queue
                if (tl_on[c]) tl_x[c] = {(int16_t)part, (int16_t)-1, (int8_t)mode};
                return px_pull(c, x, nwg, mode, P);
            }
            float *p0 = P[0], *p1 = P[1], *p2 = P[2], *p3 = P[3], *p4 = P[4], *p5 = P[5];
            uint32_t *err = xerr[c];
            const int xk = xw_arm(c, mode, part, true); // OWN_XWAIT slot (-1: none)
            if (tl_on[c]) tl_x[c] = {(int16_t)part, (int16_t)xk, (int8_t)mode};
#ifdef OWN41_XWAIT
            if (xk >= 0) { // the same exchange with the wait record, under XchgPull's name
                const ops41sycl::XchgPullW xr{x, xw_d[c], (unsigned)xk};
                auto e = qs[c].submit([&](sycl::handler &hh) {
                    hh.parallel_for(sycl::nd_range<1>(nwg * 256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                        xr(it, p0, p1, p2, p3, p4, p5, err);
                    });
                });
                kev(c, kname<ops41sycl::XchgPull>(), e);
                return seq;
            }
#endif
            const sycl::nd_range<1> xr(nwg * 256, 256);
            auto e = o.xpull_grf == 128 ? qs[c].parallel_for(xr, XPullK128{x, p0, p1, p2, p3, p4, p5, err})
                                        : qs[c].submit([&](sycl::handler &hh) {
                                              hh.parallel_for(xr, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                                                  x(it, p0, p1, p2, p3, p4, p5, err);
                                              });
                                          });
            kev(c, kname<ops41sycl::XchgPull>(), e);
            return seq;
        }
        if (xr2[c].on) throw std::runtime_error("OWN_MT_DSPLIT: a second region needs a pull exchange");
        if (px_q[c]) throw std::runtime_error("OWN_PX: a store exchange (XchgP) inside the halves' layers");
        const ops41sycl::XchgP xp{o.tp, c, off, stride, nslot, r0, r1, seq, XSPIN, mode};
        if (k7a[c].on) return k7_xchg(c, xp, part, P); // OWN_K7: this exchange carries a mix's dot partials
        const int xk = xw_arm(c, mode, part); // OWN_XWAIT slot (-1: none)
        if (tl_on[c]) tl_x[c] = {(int16_t)part, (int16_t)xk, (int8_t)mode};
#ifdef OWN41_XWAIT
        if (xk >= 0) { // the same exchange with the wait record, under XchgP's name
            const ops41sycl::XchgPW xr{xp, xw_d[c], (unsigned)xk};
            float *p0 = P[0], *p1 = P[1], *p2 = P[2], *p3 = P[3], *p4 = P[4], *p5 = P[5];
            uint32_t *err = xerr[c];
            auto e = qs[c].submit([&](sycl::handler &hh) {
                hh.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] {
                    xr(it, p0, p1, p2, p3, p4, p5, err);
                });
            });
            kev(c, kname<ops41sycl::XchgP>(), e);
            return seq;
        }
#endif
        launch_wg(c, 256, xp, P[0], P[1], P[2], P[3], P[4], P[5], xerr[c]);
        return seq;
    }
    // xchg2-1 (OWN_XPUSH2): which exchanges leave today's form, the same on every card (host arithmetic of the part,
    // the slot count and settings every card shares): 0 today's form, 1 XchgP (one group stores into all peers: the
    // fastest below ~30 KB per receiver), 2 XchgQ (four groups, one peer at a time). Measured on six cards
    // (xchg2/bench/xlat.cpp, chain producer -> exchange -> consumer, us per exchange): output-a of one token XchgP
    // 5.6-5.8 vs pull 9.5-10.3; h rows of 2-6 tokens XchgQ 7.4-11.3 vs XchgPushM 11.0-13.7 (2) / pulls 12.5-15.2;
    // expert activations of one token XchgQ 7.6-8.1 vs pull 9.6-10.9; output-a of 2 tokens 7.5-8.1 vs 9.9-11.1.
    // Only plain all-gathers (mode 0) on the card's own queue: not OWN_PX's exchange queue, not with OWN_MT_DSPLIT's
    // second region, OWN_XLL, OWN_XTAIL, OWN_K7 or OWN_XWAIT. Reuse: every region these exchanges write into a peer
    // is read by that peer before its next exchange's producer (one-token step: output-a by output-b, act by the
    // routed / shared down rows, h by the stream post; blocks and draft stages alike: oaM / xoaM by output-b, actM /
    // xactM by the down rows, obM / xobM / fcM by the stream post or the norm), so the peer raises its next flag only
    // after reading them, and this card stores only after waiting for that flag: XchgP's rule for today's pushes.
    int x2_form(int c, int part, unsigned nslot, int mode) const {
        if (!o.xpush2 || mode != 0 || o.tp < 2 || o.tp > 6 || px_q[c] || xr2[c].on || o.xll || o.xtail || k7a[c].on ||
            xw_path)
            return 0;
        const unsigned m = o.xpush2;
        if (part == XP_OA && !hl[0].split) {
            if (nslot == 1) return (m & 1u) ? 1 : 0;
            if (nslot == 2) return (m & 8u) ? 2 : 0;
            if (nslot <= 6) return (m & 32u) ? 2 : 0;
        } else if (part == XP_H) {
            if (nslot >= 2 && nslot <= 6) return (m & 2u) ? 2 : 0;
        } else if (part == XP_ACT) {
            if (nslot == 7) return (m & 4u) ? 2 : 0;
            if (nslot == 14 || nslot == 21) return (m & 16u) ? 2 : 0;
        } else if (part == XP_QKV) { // qkv-1: 1.2 KB per token and card (304 rows; xchg2's xlat at that size: XchgP
                                     // from 1 to ~4 tokens, the peer-ordered XchgQ past it). Reuse: both norms read
                                     // the gathered rows before the card's next exchange (output-a's)
            if (nslot >= 1 && nslot <= 6) return nslot >= o.qkv_xq ? 2 : 1;
        }
        return 0;
    }
    // OWN_XPUSH2: XchgQ on the card's queue, four groups of 256; the groups keep to one peer at a time (lock) when an
    // item has more than one vec4 per peer (bench: without it the groups drift apart onto several peers)
    uint32_t xq_xchg(int c, unsigned off, unsigned stride, unsigned nslot, unsigned r0, unsigned r1, uint32_t seq, int part,
                     float *const *P) {
        const size_t G = 4, tot = (size_t)nslot * ((r1 - r0) / 4);
        const ops41sycl::XchgQ xq{o.tp, c, off, stride, nslot, r0, r1, seq, XSPIN, tot > G * 256 ? 1u : 0u};
        if (tl_on[c]) tl_x[c] = {(int16_t)part, (int16_t)-1, (int8_t)0};
        auto e = qs[c].parallel_for(sycl::nd_range<1>(G * 256, 256),
                                    XQK128{xq, P[0], P[1], P[2], P[3], P[4], P[5], x2cnt[c], xerr[c]});
        kev(c, kname<ops41sycl::XchgQ>(), e);
        return seq;
    }
    template <typename X>
    unsigned xll_fit(unsigned off, unsigned stride, unsigned nslot, const unsigned *b0, const unsigned *b1) const {
        unsigned nd = 0, top = 0;
        for (int d = 0; d < o.tp; ++d) nd = std::max(nd, b1[d] - b0[d]), top = std::max(top, b1[d]);
        const size_t ob = xll_ob(off);
        if (nslot && top && ob + X::outbox_words(nslot, nd) > xll_ob((size_t)off + (size_t)(nslot - 1) * stride + top))
            throw std::runtime_error("OWN_XLL: an outbox does not fit its region's place");
        return (unsigned)ob;
    }
    // OWN_XLL: XchgPull's exchange x (rows, number, mode as xchg built it) in one round trip; the same form on every
    // card (o.xll); xr2[c] (OWN_MT_DSPLIT) as the second region, cleared
    uint32_t xll_xchg(int c, const ops41sycl::XchgPull &x, int mode, int part, float *const *P) {
        return o.xll == 16 ? xll_run<ops41sycl::XchgPullL<16, XLL_POL, 3>>(c, x, mode, part, P)
                           : xll_run<ops41sycl::XchgPullL<64, XLL_POL, 3>>(c, x, mode, part, P);
    }
    template <typename X> uint32_t xll_run(int c, const ops41sycl::XchgPull &x, int mode, int part, float *const *P) {
        X k{};
        k.n = o.tp, k.me = c, k.off = x.off, k.stride = x.stride, k.nslot = x.nslot;
        for (int d = 0; d < 6; ++d) k.b0[d] = x.b0[d], k.b1[d] = x.b1[d];
        k.ob = xll_fit<X>(x.off, x.stride, x.nslot, x.b0, x.b1);
        if (xr2[c].on) {
            const XR2 r = xr2[c];
            xr2[c].on = false;
            k.off2 = r.off, k.stride2 = r.stride, k.nslot2 = r.nslot;
            for (int d = 0; d < 6; ++d) k.c0[d] = r.c0[d], k.c1[d] = r.c1[d];
            k.ob2 = xll_fit<X>(r.off, r.stride, r.nslot, r.c0, r.c1);
        }
        k.seq = x.seq, k.spin = XSPIN, k.passes = XLL_PASSES, k.mode = mode, k.quick = (long)o.xll_quick;
        size_t nv = 0, own = 0; // the pull's list (every peer's pieces, each region's padded to 32) / this card's pieces
        for (int d = 0; d < o.tp; ++d) {
            const size_t a = X::pieces(k.nslot, k.b1[d] - k.b0[d]), b = k.nslot2 ? X::pieces(k.nslot2, k.c1[d] - k.c0[d]) : 0;
            if (d == c) own = a + b;
            else nv += (a + 31) / 32 * 32 + (b + 31) / 32 * 32;
        }
        const size_t nwg = mode == 1 ? std::clamp<size_t>((own + 511) / 512, 1, 16) : std::clamp<size_t>((nv + 511) / 512, 4, 64);
        k.ng = (unsigned)nwg;
        if (tl_on[c]) tl_x[c] = {(int16_t)part, (int16_t)-1, (int8_t)mode};
        auto e = qs[c].parallel_for(sycl::nd_range<1>(nwg * 256, 256),
                                    XPullLK128<X>{k, P[0], P[1], P[2], P[3], P[4], P[5], xlcnt[c], xerr[c]});
        kev(c, kname<X>(), e);
        return x.seq;
    }
    // XP_OAD: the draft's output-a rows (hl[1]); XP_OAP: the target's in blocks of >= OWN_TP_HEADS_MIN (hl[2])
    enum { XP_OA = 0, XP_H = 1, XP_ACT = 2, XP_ENG = 3, XP_OAD = 4, XP_OAP = 5, XP_QKV = 6 }; // (XP_QKV: qkv-1)
    void xbounds(int part, unsigned *b0, unsigned *b1) const {
        for (int d = 0; d < 6; ++d) {
            b0[d] = b1[d] = 0;
            if (d >= o.tp) continue;
            switch (part) {
            case XP_OA: b0[d] = hl[0].oa0[d], b1[d] = hl[0].oa1[d]; break;
            case XP_OAD: b0[d] = hl[1].oa0[d], b1[d] = hl[1].oa1[d]; break;
            case XP_OAP: b0[d] = hl[2].oa0[d], b1[d] = hl[2].oa1[d]; break;
            case XP_H: b0[d] = td0[d], b1[d] = td1[d]; break;
            case XP_ACT: b0[d] = tm0[d], b1[d] = tm1[d]; break;
            case XP_ENG: b0[d] = te0[d], b1[d] = te1[d]; break;
            case XP_QKV: b0[d] = qkr0[d], b1[d] = qkr1[d]; break; // (qkv-1: OWN_QKV_SPLIT)
            default: throw std::runtime_error("exchange part");
            }
            if ((b1[d] - b0[d]) % 4 || b0[d] % 4) throw std::runtime_error("exchange rows not multiples of 4");
        }
    }
    bool use_pull(int part, unsigned nslot) const {
        if (!o.xpull || part < 0 || o.tp > 6) return false;
        unsigned b0[6], b1[6];
        xbounds(part, b0, b1);
        size_t mx = 0;
        for (int d = 0; d < o.tp; ++d) mx = std::max<size_t>(mx, (size_t)(b1[d] - b0[d]) * nslot * 4);
        return mx >= o.xpull_min;
    }
    // this card's rows of a dense matrix -> y[0, nrows) (packed rows); xn as gemv_kp
    // (ra, rb: only the card's rows [ra, rb), rb == 0: all; y is then row ra's output)
    void gemv_part(int t, const std::string &wn, const act_t *x, act_t *y, unsigned xn = 0, unsigned ra = 0,
                   unsigned rb = 0) {
        const auto &e = we(wn);
        const auto &dp = wgt[t].at(wn);
        if (!dp.packed) throw std::runtime_error("tensor-parallel slice needs packed rows: " + wn);
        if (!rb) rb = dp.nrows;
        if (ra >= rb || rb > dp.nrows) throw std::runtime_error("gemv_part rows: " + wn);
        const uint8_t *w = (const uint8_t *)dp.p + (size_t)ra * pk41::packed_row_bytes(e.type, (size_t)e.cols);
        gemv_kp(t, e, w, x, y, rb - ra, xn, (unsigned)e.cols, wn);
    }
    template <typename EX = ops41sycl::NoRows> void route_shared_tp(int c, const std::string &p, EX ex = {}) {
        const auto &eg = we(p + "ffn_gate_shexp.weight"), &eu = we(p + "ffn_up_shexp.weight");
        const auto &dg = wgt[c].at(p + "ffn_gate_shexp.weight"), &du = wgt[c].at(p + "ffn_up_shexp.weight");
        if (!o.small_fast || g.experts % 32 != 0 || g.experts > 512 || !dg.packed || !du.packed || eg.type != eu.type ||
            eg.cols != eu.cols || eg.cols != 5120 || dg.nrows != du.nrows)
            throw std::runtime_error("tensor parallel needs the fused router + shared gate/up launch: " + p);
        const unsigned rows = dg.nrows;
        if (eg.type == iq3::Type::Q8_0)
            route_with_shared(c, p, ops41sycl::GemvQ8P<160, Act>{rows, 0}, (const uint8_t *)dg.p, (const uint8_t *)du.p, ex);
        else if (eg.type == iq3::Type::Q5_K)
            route_with_shared(c, p, ops41sycl::GemvQ5KP<20, Act>{rows, 0}, (const uint8_t *)dg.p, (const uint8_t *)du.p, ex);
        else
            throw std::runtime_error("tensor parallel: shared expert format " + p);
    }
    void tp_wait_mark(long v) {
        for (long i = 0; tp_mark.load(std::memory_order_acquire) < v; ++i) {
            if (tp_abort.load()) throw std::runtime_error("lead card failed");
            if (i > 256) std::this_thread::yield();
        }
    }
    // OWN_QB_OFF, helper c (phase 0, after the q_a / kv norms, before its own query-b): the heavy card's heads
    // [h0, h1) of query-b into qbst in q_b's launch form (RowsP<RowsPair<NoRows, DenseRows<GemvQ8P<40> /
    // GemvQ6KP<5>>>>: each row is one sub-group running the same row() over the same packed row bytes and the same
    // replicated s.qn as the heavy card's launch, so the same bits whatever rows a launch covers), the heavy card's
    // own query rope kernel on them (RowsP<RopeRows>, the same cos / sin row), then the one-way push into its s.q
    // (arena offset xq) and the flags (QbPush, no wait here)
    void qbo_send(int c, const std::string &p, const float *cb, const float *sbp, uint32_t seq) {
        const QbOff &q = qbo[c];
        const std::string wn = p + "attn_q_b.weight";
        const auto &e = we(wn);
        const unsigned nhh = (unsigned)(q.h1 - q.h0), nr = nhh * (unsigned)g.hd;
        const uint8_t *w = nullptr;
        if (q.own_w) {
            const auto &dp = wgt[c].at(wn);
            if (!dp.packed || (unsigned)((q.h1 - qst0[c]) * g.hd) > dp.nrows)
                throw std::runtime_error("OWN_QB_OFF: own query-b rows " + wn);
            w = (const uint8_t *)dp.p +
                (size_t)(q.h0 - qst0[c]) * g.hd * pk41::packed_row_bytes(e.type, (size_t)e.cols);
        } else {
            const auto &dp = wgt[c].at(qbo_wname(wn)); // (heads [hx0, hx1), a superset of [h0, h1))
            if (!dp.packed || dp.nrows != (unsigned)((q.hx1 - q.hx0) * g.hd) || q.h0 < q.hx0 || q.h1 > q.hx1)
                throw std::runtime_error("OWN_QB_OFF: extra query-b rows " + wn);
            w = (const uint8_t *)dp.p +
                (size_t)(q.h0 - q.hx0) * g.hd * pk41::packed_row_bytes(e.type, (size_t)e.cols);
        }
        auto &s = sc[c];
        gemv_kp_ex(c, e, w, s.qn, qbst[c], nr, 0, (unsigned)e.cols, wn, ops41sycl::NoRows{});
        launch_rows<0>(c, (size_t)nhh, 0,
                       ops41sycl::RowsP<ops41sycl::RopeRows<Act>>{{qbst[c], cb, sbp, nhh, (unsigned)g.hd, false}});
        const ops41sycl::QbPush k{(unsigned)(xq + (size_t)q.h0 * g.hd), nr / 4, 128u + 16u * (unsigned)c, seq};
        const float *src = qbst[c];
        float *peer = (float *)xpeer[c][q.to];
        const sycl::nd_range<1> nr1((size_t)o.qb_off_wg * 256, 256);
        auto ev = qs[c].submit([&](sycl::handler &hh) {
            hh.parallel_for(nr1, [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] { k(it, src, peer); });
        });
        kev(c, kname<ops41sycl::QbPush>(), ev);
    }
    // OWN_QB_OFF, heavy card c: the query rope of its kept heads [h0, h1) after both helpers' flags reached seq
    // (QbWaitRope: the same rope rows as RowsP<RopeRows>, launched as launch_rows does; XSPIN polls, then the
    // poison word and xerr like the exchanges)
    void qbo_wait_rope(int c, const float *cb, const float *sbp, uint32_t seq) {
        const QbOff &q = qbo[c];
        const unsigned nk = (unsigned)(q.h1 - q.h0);
        const ops41sycl::QbWaitRope<Act> k{{sc[c].q + (size_t)q.h0 * g.hd, cb, sbp, nk, (unsigned)g.hd, false},
                                           (unsigned)q.from[0], (unsigned)q.from[1], o.qb_off_wg, seq, XSPIN};
        launch_rows<0>(c, (size_t)nk, 0, k, xarena[c], xerr[c]);
    }
#ifndef OWN41_ACT_BF16
    // ---- OWN_QB_OFF_M (qb-off-2): blocks of 2..6 tokens (tpm_layer's query-b) --------------------------------------
    // k heads per helper for a block of M tokens (0: off; OWN_MT_SMALL's block forms only)
    int qbm_k(unsigned M) const { return M >= 2 && M <= 6 && mt_small && o.tp > 1 ? (int)o.qb_off_m[M] : 0; }
    // helper c, before its own query-b: the k heads of its heavy neighbour for the block's M tokens (rows inside its
    // own slice when own_w, else its extra copy; the WS form of its own 4,096-row launch), into its arena staging
    // xqm (token t at xqm + t * k * hd), then QbmFlag publishes them (seq into the heavy card's flag word)
    void qbm_send(int c, const std::string &p, const act_t *qn, unsigned M, int k, uint32_t seq) {
        const QbOff &q = qbo[c];
        const int H = q.to;
        const bool left = qbo[H].from[0] == c;
        const int h0 = left ? thq0[H] : thq1[H] - k;
        const std::string wn = p + "attn_q_b.weight";
        const auto &e = we(wn);
        const size_t prb = pk41::packed_row_bytes(e.type, (size_t)e.cols);
        const unsigned rows = (unsigned)k * (unsigned)g.hd;
        const uint8_t *w = nullptr;
        if (q.own_w) {
            const auto &dp = wgt[c].at(wn);
            if (!dp.packed || h0 < qst0[c] || (unsigned)((h0 + k - qst0[c]) * g.hd) > dp.nrows)
                throw std::runtime_error("OWN_QB_OFF_M: own query-b rows " + wn);
            w = (const uint8_t *)dp.p + (size_t)(h0 - qst0[c]) * g.hd * prb;
        } else {
            const auto &dp = wgt[c].at(qbo_wname(wn));
            if (!dp.packed || h0 < q.hx0 || h0 + k > q.hx1) throw std::runtime_error("OWN_QB_OFF_M: extra query-b rows " + wn);
            w = (const uint8_t *)dp.p + (size_t)(h0 - q.hx0) * g.hd * prb;
        }
        act_t *y = (act_t *)(xarena[c] + xqm);
        const size_t ys = (size_t)k * g.hd;
        auto rows_of = [&](auto dk) {
            const bool ok = mt_ws && ops41sycl::qbm_ws_rows(dk, 4096u, w, qn, (size_t)g.qrank, y, ys, M, (unsigned)MTA,
                                                           [&](const auto &d) {
                                                               using D = std::decay_t<decltype(d)>;
                                                               launch_rows<0>(c, d.n(), 0, ops41sycl::RowsP<D>{d});
                                                           });
            if (!ok) throw std::runtime_error("OWN_QB_OFF_M: no weight-stationary form for " + wn + " (OWN_MT_WS)");
        };
        if (e.type == iq3::Type::Q8_0 && e.cols == 1280) rows_of(ops41sycl::GemvQ8P<40, Act>{rows, 0});
        else if (e.type == iq3::Type::Q6_K && e.cols == 1280) rows_of(ops41sycl::GemvQ6KP<5, Act>{rows, 0});
        else throw std::runtime_error("OWN_QB_OFF_M: query-b of 1,280 Q8_0 / Q6_K columns only: " + wn);
        const ops41sycl::QbmFlag k1{128u + 16u * (unsigned)c + 8u, seq};
        float *peer = (float *)xpeer[c][H];
        auto ev = qs[c].submit([&](sycl::handler &hh) {
            hh.parallel_for(sycl::nd_range<1>(32, 32),
                            [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(32)]] { k1(it, peer); });
        });
        kev(c, kname<ops41sycl::QbmFlag>(), ev);
    }
    // heavy card c: its pull rows for the block (into q = the block's query rows at the card's first head)
    ops41sycl::QbmPull qbm_pull(int c, act_t *q, unsigned M, int k, uint32_t seq) const {
        const QbOff &h = qbo[c];
        const unsigned nh = (unsigned)(thq1[c] - thq0[c]), hd = (unsigned)g.hd;
        ops41sycl::QbmPull pl{};
        pl.q = q;
        pl.qs = obs(); // (obpad-1: the block's q rows)
        pl.d0[0] = 0, pl.d0[1] = (nh - (unsigned)k) * hd;
        pl.soff = (unsigned)xqm; // (qbm_send's staging: token t at xqm + t * k * hd)
        for (int s = 0; s < 2; ++s) {
            pl.fw[s] = 128u + 16u * (unsigned)h.from[s] + 8u;
            pl.from[s] = (unsigned)h.from[s];
        }
        pl.m = M, pl.k = (unsigned)k, pl.hd = hd, pl.seq = seq, pl.spin = XSPIN;
        constexpr unsigned PER = ops41sycl::QbmPull::WG * ops41sycl::QbmPull::J; // words per work-group and round
        pl.g = (M * (unsigned)k * hd + PER - 1) / PER;
        return pl;
    }
    // dense_m's launch for a QbmHeavy rider: the pull's 2 g work-groups first, then RowsPair<B, D> (the launch dense_m
    // would have made) from work-group 2 g on; the peer pointers stay direct kernel arguments. Forms outside the checks'
    // WS picks (OWN_MT_WS=0, or no OWN_MT_CK_FIN pick under the finish): dense_m's usual launch, then the pull as its
    // own launch (other rows of q; the rope launch follows both; after the rows, so the card does not idle for the
    // helpers' flags first; same values, no new instantiations of the matrix rows)
    template <typename B, typename D> void qbm_heavy_launch(int c, const ops41sycl::QbmHeavy<B> &h, const D &d) {
        const QbOff &q = qbo[c];
        const float *pa = (const float *)xpeer[c][q.from[0]], *pb = (const float *)xpeer[c][q.from[1]];
        const size_t PW = (size_t)h.pull.nwg() * (ops41sycl::QbmPull::WG / 32); // the pull's work-groups (launch_rows: 16 rows each)
        if constexpr (ops41sycl::qbm_ws_v<D>) {
            using RP = ops41sycl::RowsPair<B, D>;
            const ops41sycl::QbmHeavyK<RP> k{h.pull, RP{h.base, d}};
            launch_rows<0>(c, PW + k.rows.n(), 0, k, xarena[c], pa, pb, xerr[c]);
        } else {
            if constexpr (std::is_same_v<B, ops41sycl::NoRows>) launch_rows<0>(c, d.n(), 0, ops41sycl::RowsP<D>{d});
            else {
                const ops41sycl::RowsPair<B, D> rp{h.base, d};
                launch_rows<0>(c, rp.n(), 0, ops41sycl::RowsP<ops41sycl::RowsPair<B, D>>{rp});
            }
            launch_rows<0>(c, PW, 0, ops41sycl::QbmPullK{h.pull}, xarena[c], pa, pb, xerr[c]);
        }
    }
    // the block's query-b rows of card c [ra, rb) into y (tpm_layer): dense_m's packed 1,280-column forms
    template <typename RD>
    void qbm_q_b(int c, const std::string &wn, const act_t *x, act_t *y, unsigned ra, unsigned rb, const RD &rd) {
        const auto &e = we(wn);
        const auto &dp = wgt[c].at(wn);
        if (!dp.packed || e.cols != 1280 || ra >= rb || rb > dp.nrows)
            throw std::runtime_error("OWN_QB_OFF_M: packed query-b rows of 1,280 columns expected: " + wn);
        const void *wr = (const uint8_t *)dp.p + (size_t)ra * pk41::packed_row_bytes(e.type, (size_t)e.cols);
        const size_t Q = obs(); // (obpad-1: the block's q rows)
        if (e.type == iq3::Type::Q8_0) dense_m(c, ops41sycl::GemvQ8P<40, Act>{rb - ra, 0}, wr, x, (size_t)g.qrank, y, Q, 0, rd);
        else if (e.type == iq3::Type::Q6_K)
            dense_m(c, ops41sycl::GemvQ6KP<5, Act>{rb - ra, 0}, wr, x, (size_t)g.qrank, y, Q, 0, rd);
        else throw std::runtime_error("OWN_QB_OFF_M: query-b of Q8_0 / Q6_K only: " + wn);
    }
#endif
    // one layer = phases 0..5; a phase ends where the cards exchange (1-4)
    void tp_phase(int L, int c, int ph) {
        auto &s = sc[c];
        if (xw_on[c]) xw_ph[c] = L * 10 + ph; // OWN_XWAIT label
        const std::string p = "blk." + std::to_string(L) + ".";
        const int cr = cr_of(L);
        const bool yarn = cr > 0;
        const int si = src_index(L);
        const bool lead = c == 0;
        const bool host_work = cr && index_slot(L) >= 0 && tlen[c][si] > 512 && !o.dev_index; // the lead's host top-k
        const int nh = thq1[c] - thq0[c];
        const size_t qo = (size_t)thq0[c] * g.hd;
        // this layout's q_b rows among the card's (OWN_TP_HEADS_MIN: the card holds two layouts' rows)
        const unsigned qbr0 = (unsigned)((thq0[c] - qst0[c]) * g.hd), qbr1 = (unsigned)((thq1[c] - qst0[c]) * g.hd);
        switch (ph) {
        case 0: {
            if (L == 1 || L == 14) {
                engram_tp(L, c);
                prof("engram", c);
            }
            // the attention's pre-norm takes the previous FFN's pre-mix (cur_pre), so this sublayer's stream
            // mix is first read at hc_post: its dot rows ride in q_a's launch, its finish in q_b's
            const bool ride = hc_rides(c, p + "hc_attn_") && wgt[c].at(p + "attn_q_a.weight").packed;
            if (!ride) {
                hc_mix(c, p + "hc_attn_", s.pre_a, s.post_a, s.comb_a);
                prof("hc_mix", c);
            }
            bool dots_done = false; // the mix's dot rows already ran (in the norm's launch)
            if (x_ready[c]) { // the previous FFN's hc_post already collapsed the streams into s.x (HcPostPreP)
                // OWN_K7: the previous layer's ffn-rows exchange brought this mix's partials
                if (k7p[c].site == 2 && k7p[c].layer == L && ride && o.norm_dots && o.smallk_dots && attn_in_diet(c, p))
                    dots_done = k7_norm(c, s.x, p + "attn_norm.weight", s.xn, p + "hc_attn_");
                if (!dots_done && ride && o.norm_dots && o.smallk_dots && attn_in_diet(c, p))
                    dots_done = norm_dots_sk(c, s.x, p + "attn_norm.weight", s.xn, p + "hc_attn_");
                if (!dots_done && ride && o.norm_dots && attn_in_diet(c, p))
                    dots_done = norm_ex(c, s.x, p + "attn_norm.weight", s.xn, hc_dots(c, p + "hc_attn_"));
                if (!dots_done) rmsnorm(c, s.x, p + "attn_norm.weight", g.h, s.xn);
                x_ready[c] = false;
            } else {
                pre_norm(c, (const float *)s.cur_pre, p + "attn_norm.weight");
            }
            k7p[c].site = 0; // OWN_K7: the partials of a mix never outlive its consumer
            prof("hc_pre_norm", c);
            if (ride && attn_in_diet(c, p)) {
                // four launches: query-a + key/value rows (+ the mix's dot rows); both norms; query-b rows
                // (+ the mix's finish + the key's rope); the query's rope
                if (cpos(c) < 0 || cpos(c) >= max_seq) throw std::runtime_error("position beyond max_seq");
                const float *cb = rope_t(c, yarn, false, cpos(c)), *sbp = rope_t(c, yarn, true, cpos(c));
                // qkv-1 (OWN_QKV_SPLIT bit 2): this card's share of the q_a + kv rows (+ the dot rows) into the arena,
                // the all-gather, then both norms read every card's rows there; off: today's pair launch into s.qa / s.kv
                const float *qa_in = (const float *)s.qa, *kv_in = (const float *)s.kv;
#ifndef OWN41_ACT_BF16
                if (qkv_on(c, p, 1u)) {
                    if (dots_done) qkv_share1(c, p, s.xn, ops41sycl::NoRows{});
                    else qkv_share1(c, p, s.xn, hc_dots(c, p + "hc_attn_"));
                    xchg(c, (unsigned)xqk, QKN, 1u, qkr0[c], qkr1[c], 0, 0, XP_QKV);
                    qa_in = xarena[c] + xqk, kv_in = qa_in + g.qrank;
                } else
#endif
                {
                    const bool pair_ok = dots_done ? gemv_pair_ex(c, p + "attn_q_a.weight", s.qa, p + "attn_kv.weight",
                                                                  s.kv, s.xn, ops41sycl::NoRows{})
                                                   : gemv_pair_ex(c, p + "attn_q_a.weight", s.qa, p + "attn_kv.weight",
                                                                  s.kv, s.xn, hc_dots(c, p + "hc_attn_"));
                    if (!pair_ok) throw std::runtime_error("query-a / key-value pair launch: " + p);
                }
                if (o.smallk) { // both norms in one work-group of 8 sub-groups (the same scales)
                    launch_wgl<16>(c, 1, 256, ops41sycl::SkNormPairW{}, qa_in,
                                   wp<float>(c, p + "attn_q_a_norm.weight"), (float *)s.qn, kv_in,
                                   wp<float>(c, p + "attn_kv_a_norm.weight"), (float *)s.kvn);
                } else {
                    using NR = ops41sycl::RowsPair<ops41sycl::NormRows<1280, 4>, ops41sycl::NormRows<512, 2>>;
                    const NR nr{{qa_in, wp<float>(c, p + "attn_q_a_norm.weight"), s.qn},
                                {kv_in, wp<float>(c, p + "attn_kv_a_norm.weight"), s.kvn}};
                    norm_rows_launch(c, ops41sycl::RowsP<NR>{nr}, nr.n());
                }
                prof("attn_q_a", c);
                // OWN_QB_OFF: a helper first computes, ropes and pushes its heavy neighbour's heads; a heavy card
                // runs only its kept heads' rows [h0, h1) (off: qk0 = qk1 = 0, today's launches)
                const uint32_t qseq = o.qb_off ? ++qbo_seq[c] : 0u;
                if (o.qb_off && qbo[c].role == 2) qbo_send(c, p, cb, sbp, qseq);
                const bool qh = o.qb_off && qbo[c].role == 1;
                const unsigned qk0 = qh ? (unsigned)((qbo[c].h0 - thq0[c]) * g.hd) : 0u,
                               qk1 = qh ? (unsigned)((thq1[c] - qbo[c].h1) * g.hd) : 0u;
                if (o.fin_move) { // the mix's finish rides in output-b's launch instead (case 2)
                    gemv_part_ex(c, p + "attn_q_b.weight", s.qn, s.q + qo + qk0,
                                 ops41sycl::RopeRows<Act>{s.kvn, cb, sbp, 1u, (unsigned)g.hd, false}, qbr0 + qk0,
                                 qbr1 - qk1);
                    fin_attn[c] = true;
                } else {
                    gemv_part_ex(c, p + "attn_q_b.weight", s.qn, s.q + qo + qk0,
                                 ops41sycl::RowsPair<ops41sycl::HcFinishRows, ops41sycl::RopeRows<Act>>{
                                     hc_finish(c, p + "hc_attn_", s.pre_a, s.post_a, s.comb_a),
                                     ops41sycl::RopeRows<Act>{s.kvn, cb, sbp, 1u, (unsigned)g.hd, false}},
                                 qbr0 + qk0, qbr1 - qk1);
                }
                if (qh) qbo_wait_rope(c, cb, sbp, qseq); // the helpers' heads: waited for here, before any attention
                else
                    launch_rows<0>(c, (size_t)nh, 0,
                                   ops41sycl::RowsP<ops41sycl::RopeRows<Act>>{
                                       {s.q + qo, cb, sbp, (unsigned)nh, (unsigned)g.hd, false}});
                prof("attn_q_b", c);
            } else {
                if (o.qb_off) throw std::runtime_error("OWN_QB_OFF needs the fused attention launches (" + p + ")");
                if (ride) gemv_ex(c, p + "attn_q_a.weight", s.xn, s.qa, hc_dots(c, p + "hc_attn_"));
                else gemv(c, p + "attn_q_a.weight", s.xn, s.qa);
                rmsnorm(c, s.qa, p + "attn_q_a_norm.weight", g.qrank, s.qn);
                prof("attn_q_a", c);
                if (ride)
                    gemv_part_ex(c, p + "attn_q_b.weight", s.qn, s.q + qo,
                                 hc_finish(c, p + "hc_attn_", s.pre_a, s.post_a, s.comb_a), qbr0, qbr1);
                else gemv_part(c, p + "attn_q_b.weight", s.qn, s.q + qo, 0, qbr0, qbr1);
                rope(c, s.q + qo, nh, g.hd, cpos(c), yarn, false);
                prof("attn_q_b", c);
                gemv(c, p + "attn_kv.weight", s.xn, s.kv);
                rmsnorm(c, s.kv, p + "attn_kv_a_norm.weight", g.hd, s.kvn);
                rope(c, s.kvn, 1, g.hd, cpos(c), yarn, false);
                prof("attn_kv", c);
            }
            if (cr && is_kv_source(L)) { // every card publishes for itself: no host round trip
                publish_tp(L, c, si, yarn);
                prof("publish", c);
            }
            if (cr && index_slot(L) >= 0) {
                const long len = tlen[c][si];
                if (len <= 512) { // all rows in order (index()'s short path), filled on every card
                    launch(c, 512, 64, ops41sycl::CidxFill{(int)len, 512}, cidx_mirror[c][index_slot(L)]);
                    if (lead && L == 20) {
                        cand_host.assign(len, 1);
                        cand_valid = true;
                    }
                    if (L == 20) dcand_ok[c] = false; // every row a candidate: layers 24-36 are short too
                } else if (o.dev_index) {
                    dev_index(L, c, si, yarn, len);
                } else if (lead) { // scores + top-k on the host; the others copy the list (tp_mark)
                    index(L, c, si, yarn, len);
                    tp_mark.store(tp_stepn * 64 + L + 1, std::memory_order_release);
                }
                prof("index", c);
            }
            break;
        }
        case 1: {
            if (g.hd != 512) throw std::runtime_error("tensor parallel: head dim");
            int n_idx = 128;
            // OWN_ATT_T: the window append runs in the score launch (SparseScoreT WIN) or in the one launch
            // (SparseOutF WIN), the softmax in the output's (not with OWN_PF: its prefetch work-groups ride the score
            // and output launches)
            const bool att2 = o.att_t && o.att_out_c && !o.pf;
            if (cr) {
                if (!lead && host_work && !tp_th.empty()) tp_wait_mark(tp_stepn * 64 + L + 1);
                sync_rows(c, si);
                sync_cidx(c, isrc_for(L));
                // kvshard-1 (OWN_KV_SHARD): at an index layer the list's rows into the staging rows (token 0's); this
                // and the layers up to the next index layer read them through the slot list
                if (o.kv_shard && index_slot(L) >= 0) kvs_fetch(c, si, cidx_mirror[c][isrc_for(L)], 1u, 0, 0);
                if (!att2)
                    launch(c, (size_t)std::max(g.hd, 512), 64, ops41sycl::WindowAppendP<Act>{128, g.hd, (int)cpos(c), 512},
                           ring[c][L], (const act_t *)s.kvn, s.widx, s.idxs_cat,
                           o.kv_shard ? (const int32_t *)kvs_sl[c] : (const int32_t *)cidx_mirror[c][isrc_for(L)]);
                n_idx += 512;
                // OWN_ATT_TRIM: below 512 compressed rows the list is rows 0..len-1, then -1: the attention runs
                // over the window and the first len rounded up to 32 (the slots left out are skipped ones)
                if (o.att_trim && tlen[c][si] < 512) n_idx = att_trim_n(tlen[c][si]);
            } else if (!att2) {
                launch(c, (size_t)std::max(g.hd, 128), 64, ops41sycl::WindowAppendP<Act>{128, g.hd, (int)cpos(c), 0},
                       ring[c][L], (const act_t *)s.kvn, s.widx, s.idxs_cat, (const int32_t *)nullptr);
            }
            const bool att1 = att2 && att_f_on(nh, n_idx, 1); // ... in one launch (below, at the output)
            const uint16_t *kvw = ring[c][L], *kvc = cr ? (o.kv_shard ? kvs_stg[c] : ckv_mirror[c][si]) : ring[c][L];
            // (kvshard-1: the list the attention reads is the staging rows' slot list)
            const int32_t *cl = !cr ? (const int32_t *)nullptr
                                    : o.kv_shard ? (const int32_t *)kvs_sl[c] : (const int32_t *)cidx_mirror[c][isrc_for(L)];
            if (!al16(kvw) || !al16(kvc)) throw std::runtime_error("tensor parallel: kv alignment");
            const float *sinks = wp<float>(c, p + "attn_sinks.weight") + thq0[c];
            const int32_t *ix = (const int32_t *)s.idxs_cat;
            // the attention reads little: output-a's and output-b's rows are pulled into the cache meanwhile
            const Pf pfa = pf_of(c, p + "attn_output_a.weight", hl[0].oa0[c] - ost0[c], hl[0].oa1[c] - ost0[c]),
                     pfb = pf_of(c, p + "attn_output_b.weight");
            if (att1) {
            } else if (att2) {
                score_tw(c, nh, n_idx, (int)cpos(c), cr ? 512 : 0, (const act_t *)(s.q + qo), ring[c][L], kvc,
                         (const act_t *)s.kvn, cl, s.widx, s.idxs_cat, s.attn_w);
            } else if (n_idx == 128) {
                launch_sg_pf(c, (size_t)nh * n_idx / 32, pfa, ops41sycl::SparseScoreP<512>{n_idx, nh, 128, g.hd},
                             (const act_t *)(s.q + qo), kvw, kvc, ix, s.attn_w);
                launch_sg(c, nh, ops41sycl::SparseSoftmaxP<128>{nh}, sinks, ix, s.attn_w);
            } else {
                auto score_hg = [&](auto hgc) {
                    constexpr unsigned HG = decltype(hgc)::value;
                    launch_sg_pf(c, (size_t)(nh / HG) * (n_idx / 32), pfa,
                                 ops41sycl::SparseScoreHG<512, HG>{n_idx, nh, 128, g.hd}, (const act_t *)(s.q + qo),
                                 kvw, kvc, ix, s.attn_w);
                };
                if (o.att_hg == 1 || nh % 4) score_hg(std::integral_constant<unsigned, 1>{});
                else if (o.att_hg == 2) score_hg(std::integral_constant<unsigned, 2>{});
                else score_hg(std::integral_constant<unsigned, 4>{});
                if (n_idx >= 640) launch_sg(c, nh, ops41sycl::SparseSoftmaxP<640>{nh}, sinks, ix, s.attn_w);
                else if (!o.att_pk || !softmax_pk<160>(c, nh, n_idx, sinks, ix, s.attn_w))
                    launch_sg(c, nh, ops41sycl::SparseSoftmaxPN<640>{nh, n_idx}, sinks, ix, s.attn_w);
            }
            if (cpos(c) < 0 || cpos(c) >= max_seq) throw std::runtime_error("position beyond max_seq");
            const float *cb = rope_t(c, yarn, false, cpos(c)), *sbp = rope_t(c, yarn, true, cpos(c));
            if (att1) { // OWN_ATT_T, one launch: the window append, score, softmax and output (attn_w: raw scores)
                out_f<128, true>(c, nh, n_idx, 128, 1, 0, 0, (const act_t *)(s.q + qo), ring[c][L], kvc, s.idxs_cat,
                                 (const act_t *)s.kvn, cl, s.widx,
                                 (int)cpos(c), cr ? 512 : 0, sinks, s.attn_w, s.of + qo,
                                 o.rope_out ? (float *)(s.obuf + qo) : nullptr, cb, sbp);
            } else if (att2) { // OWN_ATT_T, two launches: the softmax in this one (attn_w: the raw scores)
                out_je<128>(c, nh, n_idx, 128, false, 1, 0, 0, kvw, kvc, ix, sinks, (const float *)s.attn_w, s.of + qo,
                            o.rope_out ? (float *)(s.obuf + qo) : nullptr, cb, sbp);
            } else if (o.att_out_c && !pfb.p) { // OWN_ATT_OUT_C (no prefetch work-groups in this form)
                using SC = ops41sycl::SparseOutJC<512, 16, 128>;
                SC so{n_idx, nh, 128};
                if (o.rope_out) {
                    so.ry = (float *)(s.obuf + qo);
                    so.cosb = cb;
                    so.sinb = sbp;
                }
                launch_wgl<SC::SLM>(c, SC::groups(nh), SC::WG, so, kvw, kvc, ix, (const float *)s.attn_w, s.of + qo);
            } else {
                ops41sycl::SparseOutJB<512, 1, 16> so{n_idx, nh, 128};
                if (o.rope_out) { // the inverse rope in the output's store (f32 activations: obuf is f32 too)
                    so.ry = (float *)(s.obuf + qo);
                    so.cosb = cb;
                    so.sinb = sbp;
                }
                launch_sg_pf(c, (size_t)nh * g.hd / 64, pfb, so, kvw, kvc, ix, (const float *)s.attn_w, s.of + qo);
            }
            prof("sparse_attn", c);
            if (!o.rope_out)
                launch(c, (size_t)nh * g.hd, 64, ops41sycl::ToActRopeA<Act>{(unsigned)nh, (unsigned)g.hd, 64u, true},
                       (const float *)(s.of + qo), s.obuf + qo, cb, sbp);
            const HeadLay &h = hl[0];
            arm_xtail(c, xoa, (unsigned)g.ototal, 1, h.oa0[c], h.oa1[c], XP_OA);
            oa_run(c, h, 1, [&](unsigned r0, unsigned r1) {
                gemv_part(c, p + "attn_output_a.weight", s.obuf + (size_t)(r0 / (g.ototal / 8)) * g.oin, s.oa + r0,
                          (unsigned)g.ototal / 8, r0 - ost0[c], r1 - ost0[c]);
            });
            prof("attn_o_a", c);
            xl2_arm(c, 1, p + "attn_output_b.weight");
            end_xtail(c);
            prof("xchg", c);
            break;
        }
        case 2:
            arm_xtail(c, xob, (unsigned)g.h, 1, td0[c], td1[c], XP_H);
            if (fin_attn[c]) {
                gemv_part_ex(c, p + "attn_output_b.weight", s.oa, s.ob + td0[c],
                             hc_finish(c, p + "hc_attn_", s.pre_a, s.post_a, s.comb_a));
                fin_attn[c] = false;
            } else {
                gemv_part(c, p + "attn_output_b.weight", s.oa, s.ob + td0[c]);
            }
            prof("attn_o_b", c);
            xl2_arm(c, 2, p + "ffn_gate_inp.weight");
            xl2_arm(c, 2, p + "ffn_gate_shexp.weight");
            xl2_arm(c, 2, p + "ffn_up_shexp.weight");
            if (o.k7 && k7_site1(c, L)) // OWN_K7: the FFN mix's partials ride the output-b exchange
                k7a[c] = {true, 1, L, wp<float>(c, p + "hc_ffn_fn.weight"), s.post_a, s.comb_a};
            end_xtail(c);
            if (k7a[c].on) throw std::runtime_error("OWN_K7: the output-b exchange did not take the partials");
            prof("xchg", c);
            break;
        case 3: {
            // the FFN's pre-norm takes the attention's pre-mix (pre_a): the FFN mix is first read at the
            // next hc_post, so its dot rows ride in the router launch, its finish with the shared rows
            const bool ride = hc_rides(c, p + "hc_ffn_");
            bool ffn_dots_done = false; // the FFN mix's dot rows already ran (in the norm's launch)
            bool fl_router = false;     // fl-1 bit 1: the router rows ran too (in the norm's launch)
            if (ride && post_pre_ok()) { // hc_post and the FFN's stream collapse in one launch
                if (k7p[c].site == 1 && k7p[c].layer == L) // OWN_K7: + the wait for the peers' partials
                    k7_post_pre(c, streams[c], (const act_t *)s.ob, (const float *)s.post_a, (const float *)s.comb_a,
                                (const float *)nullptr, (float *)nullptr, (const float *)s.pre_a, s.x);
                else
                    launch(c, (size_t)g.h, 64, ops41sycl::HcPostPreP<Act>{g.h}, streams[c], (const act_t *)s.ob,
                           (const float *)s.post_a, (const float *)s.comb_a, (const float *)nullptr, (float *)nullptr,
                           (const float *)s.pre_a, s.x);
                prof("hc_post", c);
                if (k7p[c].site == 1 && k7p[c].layer == L) // OWN_K7: the output-b exchange brought this mix's partials
                    ffn_dots_done = k7_norm(c, s.x, p + "ffn_norm.weight", s.xn, p + "hc_ffn_");
                if (!ffn_dots_done && o.norm_dots && o.smallk_dots) ffn_dots_done = fl_router = fl_f1(c, p);
                if (!ffn_dots_done && o.norm_dots && o.smallk_dots)
                    ffn_dots_done = norm_dots_sk(c, s.x, p + "ffn_norm.weight", s.xn, p + "hc_ffn_");
                if (o.norm_dots && !ffn_dots_done)
                    ffn_dots_done = norm_ex(c, s.x, p + "ffn_norm.weight", s.xn, hc_dots(c, p + "hc_ffn_"));
                if (!ffn_dots_done) rmsnorm(c, s.x, p + "ffn_norm.weight", g.h, s.xn);
            } else {
                hc_post(c, s.post_a, s.comb_a, nullptr, nullptr);
                prof("hc_post", c);
                if (!ride) {
                    hc_mix(c, p + "hc_ffn_", s.pre_f, s.post_f, s.comb_f);
                    prof("hc_mix", c);
                }
                pre_norm(c, (const float *)(o.hc_legacy ? s.pre_f : s.pre_a), p + "ffn_norm.weight");
            }
            k7p[c].site = 0; // OWN_K7: the partials of a mix never outlive its consumer
            prof("hc_pre_norm", c);
            // with the expert gate + up launch the FFN mix's finish rides there (a long launch, finish first)
            const bool fin_pair = ride && o.fin_move && o.exp_pair &&
                                  routed_pair_fits(c, p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight");
            if (ride) {
                if (fl_router) {
                } else if (ffn_dots_done) gemv(c, p + "ffn_gate_inp.weight", s.xn, s.router, true);
                else gemv_ex(c, p + "ffn_gate_inp.weight", s.xn, s.router, hc_dots(c, p + "hc_ffn_"));
                if (fin_pair) route_shared_tp(c, p);
                else route_shared_tp(c, p, hc_finish(c, p + "hc_ffn_", s.pre_f, s.post_f, s.comb_f));
            } else {
                gemv(c, p + "ffn_gate_inp.weight", s.xn, s.router, true);
                route_shared_tp(c, p);
            }
            prof("router", c);
            if (fin_pair) {
                routed_pair(c, p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight", s.xn, s.ids, s.expg, s.expu,
                            hc_finish(c, p + "hc_ffn_", s.pre_f, s.post_f, s.comb_f));
            } else if (!o.exp_pair ||
                       !routed_pair(c, p + "ffn_gate_exps.weight", p + "ffn_up_exps.weight", s.xn, s.ids, s.expg, s.expu)) {
                routed_gemv(c, p + "ffn_gate_exps.weight", s.xn, s.ids, s.expg, false);
                prof("exp_gate", c);
                routed_gemv(c, p + "ffn_up_exps.weight", s.xn, s.ids, s.expu, false);
            }
            prof("exp_up", c);
            const int nm = tm1[c] - tm0[c];
            arm_xtail(c, xact, (unsigned)g.mid, 7, tm0[c], tm1[c], XP_ACT);
            launch(c, (size_t)7 * nm, 64, ops41sycl::SwigluBothS<Act>{6, nm, 10.0f, g.mid}, (const act_t *)s.expg,
                   (const act_t *)s.expu, s.act + tm0[c], (const float *)s.prob, (const act_t *)s.shg,
                   (const act_t *)s.shu, s.act + (size_t)6 * g.mid + tm0[c]);
            xl2_arm(c, 4, p + "ffn_down_shexp.weight");
            end_xtail(c);
            prof("xchg", c);
            break;
        }
        case 4: {
            const int nd = td1[c] - td0[c];
            bool fl_comb = false; // fl-1 bit 2: MoeCombineA rides the shared down rows
            if (!o.down_ex || !down_with_shared(c, p)) {
                routed_gemv(c, p + "ffn_down_exps.weight", s.act, s.ids, s.expd, true);
                prof("exp_down", c);
                fl_comb = fl_d1_ok(c, p, nd);
                if (!fl_comb) gemv_part(c, p + "ffn_down_shexp.weight", s.act + (size_t)6 * g.mid, s.shd);
            }
            arm_xtail(c, xob, (unsigned)g.h, 1, td0[c], td1[c], XP_H);
            if (fl_comb) fl_d1(c, p, nd, s.ob + td0[c]);
            else
                launch(c, nd, 32, ops41sycl::MoeCombineA<Act>{6, nd}, (const act_t *)s.expd, (const act_t *)s.shd,
                       s.ob + td0[c]);
            prof("shared", c);
            if ((o.xl2 & 8u) && L + 1 < o.layer_end) {
                const std::string pn = "blk." + std::to_string(L + 1) + ".";
                xl2_arm(c, 8, pn + "attn_q_a.weight");
                xl2_arm(c, 8, pn + "attn_kv.weight");
            }
            if (o.k7 && k7_site2(c, L)) // OWN_K7: the next attention mix's partials ride the ffn-rows exchange
                k7a[c] = {true, 2, L + 1, wp<float>(c, "blk." + std::to_string(L + 1) + ".hc_attn_fn.weight"), s.post_f,
                          s.comb_f};
            end_xtail(c);
            if (k7a[c].on) throw std::runtime_error("OWN_K7: the ffn-rows exchange did not take the partials");
            prof("xchg", c);
            break;
        }
        case 5: {
            // with the next attention's stream collapse (its mix = this FFN's pre-mix, copied to cur_pre here)
            // unless the next layer adds its engram row first, or nothing follows
            const int Ln = L + 1;
            if (post_pre_ok() && Ln != 1 && Ln != 14 && (Ln < o.layer_end || o.head)) {
                if (k7p[c].site == 2 && k7p[c].layer == Ln) // OWN_K7: + the wait for the peers' partials
                    k7_post_pre(c, streams[c], (const act_t *)s.ob, (const float *)s.post_f, (const float *)s.comb_f,
                                (const float *)s.pre_f, s.cur_pre, (const float *)s.pre_f, s.x);
                else
                    launch(c, (size_t)g.h, 64, ops41sycl::HcPostPreP<Act>{g.h}, streams[c], (const act_t *)s.ob,
                           (const float *)s.post_f, (const float *)s.comb_f, (const float *)s.pre_f, s.cur_pre,
                           (const float *)s.pre_f, s.x);
                x_ready[c] = true;
            } else {
                hc_post(c, s.post_f, s.comb_f, s.pre_f, s.cur_pre);
            }
            prof("hc_post", c);
            break;
        }
        }
    }
    // ---- kvshard-1 (OWN_KV_SHARD; Options::kv_shard; /home/steve/dsv41-work/kvshard/README.md) ----------------------
    // Row r of source s belongs to card ops41sycl::kvs_owner(r) = (r / R) % 6 (R = kv_shard_r) at row kvs_local(r) of
    // that card's chunk; every card keeps the newest kv_tail rows of each source too. Publishing (publish_tp,
    // tpm_publish) writes a row's tail slot on every card and its chunk row on its owner. At an index layer, once the
    // lists are final (one-token steps: tp_phase phase 1; blocks: tpm_layer PX_P1), kvs_fetch copies every listed row
    // into the staging rows in list order and writes the slot lists the attention reads instead of the lists; the
    // layers up to the next index layer read the same lists over the same source, so they reuse the staging rows.
    // Rows at or past kvs_tail0 are read from the tail, older rows from their owner's chunk (peers' pulled through the
    // IPC mapping, no handshake): an older row was published at least kv_tail - 512 rows earlier (a finished step or
    // block; every card has passed that step's exchanges since), and a row is rewritten (commit_block after a rejected
    // guess) only while it is within 512 rows of the newest (a block publishes at most MTB = 512 rows per source), so
    // a chunk row read is final; and the tail slots of rows at or past kvs_tail0 hold those rows: the rows a rejected
    // block wrote past the kept length land in slots of rows below rows - kv_tail + 512.
    long kvs_tail0(int c, int si) const { return std::max(0L, tlen[c][si] - (long)o.kv_tail + (long)MTB); }
    // card t's allocations (constructor): chunks (rows per source rounded up to whole rounds of 6 R), tails, staging
    void kvs_alloc(int t) {
        const size_t rows_c2 = (size_t)max_seq / 2 + 2, rows_c1 = (size_t)max_seq + 2, R = o.kv_shard_r, N = (size_t)o.tp;
        size_t rows = 0;
        for (int s = 0; s < 4; ++s) {
            const size_t cap = s == 3 ? rows_c1 : rows_c2; // (the mirrors' rows: layer 20 publishes at ratio 1)
            kvs_nloc[s] = (cap + N * R - 1) / (N * R) * R;
            kvs_coff[s] = rows;
            rows += kvs_nloc[s];
        }
        kvs_chunk[t] = dalloc<uint16_t>(t, rows * g.hd);
        for (int s = 0; s < 4; ++s) kvs_tail[t][s] = dalloc<uint16_t>(t, (size_t)o.kv_tail * g.hd);
        const size_t TB = (size_t)mtb_n();
        kvs_stg[t] = dalloc<uint16_t>(t, TB * 512 * g.hd);
        kvs_sl[t] = dalloc<int32_t>(t, TB * 512);
        if (o.kv_shard == 2) {
            kvs_mark[t] = dalloc<uint32_t>(t, rows_c1); // (zeroed: no launch's stamp is 0)
            kvs_cw[t] = dalloc<uint32_t>(t, 16);
            kvs_ct[t] = dalloc<uint64_t>(t, 48); // ([0..15] one-token, [16..31] blocks pulled, [32..47] halves pushed)
        }
        if (o.kv_push) { // kvshard push: the class words and the half's bases + counts
            kvp_tb[t] = dalloc<uint32_t>(t, TB * ops41sycl::KVP_K);
            kvp_hb[t] = dalloc<uint32_t>(t, 2 * ops41sycl::KVP_K + 2);
        }
        if (o.kv_dedup) { // kvdedup-1: rows_c1 bounds every source's rows (layer 20's mirror rows, ratio 1)
            kvd_nw = (unsigned)((rows_c1 + 31) / 32);
            kvd_nq = (unsigned)((rows_c1 + R - 1) / R);
            kvd_bm[t] = dalloc<uint32_t>(t, kvd_nw);
            kvd_wpc[t] = dalloc<uint32_t>(t, kvd_nw);
            kvd_wpt[t] = dalloc<uint32_t>(t, kvd_nw);
            kvd_cc[t] = dalloc<uint32_t>(t, kvd_nq);
            kvd_ct[t] = dalloc<uint32_t>(t, kvd_nq);
            kvd_cb[t] = dalloc<uint32_t>(t, kvd_nq);
            kvd_tq[t] = dalloc<uint32_t>(t, kvd_nq);
            kvd_en[t] = dalloc<uint32_t>(t, 4);
            kvd_row[t] = dalloc<uint32_t>(t, TB * 512);
        }
        if (t == 0)
            std::fprintf(stderr, "OWN_KV_SHARD=%u: per card %s GiB of chunks (%zu rows per chunk, %zu owners) + %s GiB of tails "
                                 "(%u rows x 4) + %s GiB of staging rows (%zu tokens x 512)%s; %s\n",
                         o.kv_shard, gib(rows * g.hd * 2).c_str(), R, N, gib((size_t)4 * o.kv_tail * g.hd * 2).c_str(), o.kv_tail,
                         gib(TB * 512 * g.hd * 2).c_str(), TB,
                         o.kv_shard == 2 ? "; check: the full mirrors kept, every staged row compared" : "; no full mirrors",
                         o.kv_push ? "OWN_KV_PUSH=1: prompt halves push the rows on the copy engines, the rest pulls"
                                   : "OWN_KV_PUSH=0: every fetch pulls");
    }
    // every card's chunk allocation mapped into every other card's context (tp_setup, after the arenas': the peers'
    // access was checked there)
    void kvs_map() {
        const int N = o.tp;
        for (int d = 0; d < N; ++d) {
            auto zxd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctxs[d]);
            ze_ipc_mem_handle_t h;
            if (zeMemGetIpcHandle(zxd, kvs_chunk[d], &h) != ZE_RESULT_SUCCESS)
                throw std::runtime_error("OWN_KV_SHARD: zeMemGetIpcHandle failed on card " + pci[d]);
            for (int c = 0; c < N; ++c) {
                if (c == d) { kvs_peer[c][d] = kvs_chunk[d]; continue; }
                auto zxc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctxs[c]);
                auto zdc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[c]);
                void *ptr = nullptr;
                if (zeMemOpenIpcHandle(zxc, zdc, h, 0, &ptr) != ZE_RESULT_SUCCESS || !ptr)
                    throw std::runtime_error("OWN_KV_SHARD: zeMemOpenIpcHandle failed: card " + pci[c] + " <- " + pci[d]);
                kvs_peer[c][d] = ptr;
                touch(c, ptr);
            }
        }
        // kvshard push (OWN_KV_PUSH): every card's staging rows into every peer's context too (the copy lists' targets)
        for (int d = 0; d < N && o.kv_push; ++d) {
            auto zxd = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctxs[d]);
            ze_ipc_mem_handle_t h;
            if (zeMemGetIpcHandle(zxd, kvs_stg[d], &h) != ZE_RESULT_SUCCESS)
                throw std::runtime_error("OWN_KV_PUSH: zeMemGetIpcHandle (staging rows) failed on card " + pci[d]);
            for (int c = 0; c < N; ++c) {
                if (c == d) { kvs_speer[c][d] = kvs_stg[d]; continue; }
                auto zxc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(ctxs[c]);
                auto zdc = sycl::get_native<sycl::backend::ext_oneapi_level_zero>(devs[c]);
                void *ptr = nullptr;
                if (zeMemOpenIpcHandle(zxc, zdc, h, 0, &ptr) != ZE_RESULT_SUCCESS || !ptr)
                    throw std::runtime_error("OWN_KV_PUSH: zeMemOpenIpcHandle (staging rows) failed: card " + pci[c] + " <- " + pci[d]);
                kvs_speer[c][d] = ptr;
                touch(c, ptr);
            }
        }
        for (int c = 0; c < N; ++c) qs[c].wait();
    }
    // the listed rows of m tokens of source si (token t's list at cl + t * 512) into card c's staging rows from row so
    // on and their slots into kvs_sl[c] + so (one launch); OWN_KV_SHARD=2: the check's compare and fold after it
    // (set 0: one-token steps' totals, 1: blocks'). Every launch on card c's queue, no host wait.
    void kvs_fetch(int c, int si, const int32_t *cl, unsigned m, size_t so, int set) {
        ops41sycl::KvGather k{};
        for (int d = 0; d < o.tp; ++d) k.set_ch((unsigned)d, (const uint16_t *)kvs_peer[c][d] + kvs_coff[si] * g.hd);
        k.hd = (unsigned)g.hd, k.m = m, k.R = o.kv_shard_r, k.N = (unsigned)o.tp, k.TT = o.kv_tail;
        k.tail0 = kvs_tail0(c, si);
        k.so = so;
        // kvdedup-2 (OWN_KV_DEDUP_CK): a row listed again is staged once; check-sized blocks only (the search is over the
        // earlier tokens' entries: a pulled prompt block of up to 512 tokens would search up to 261K entries per entry)
        k.dd = o.kv_dedup_ck && m > 1 && m <= 8 ? 1u : 0u;
        if (so + (size_t)m * 512 > (size_t)mtb_n() * 512) throw std::runtime_error("OWN_KV_SHARD: staging rows");
        launch(c, (size_t)m * 512 * ops41sycl::KvGather::WG, ops41sycl::KvGather::WG, k, cl,
               (const uint16_t *)kvs_tail[c][si], kvs_stg[c], kvs_sl[c]);
        ++(set ? kvs_nm[c] : kvs_n1[c]);
        if (o.kv_shard != 2) return;
        kvs_check(c, si, cl, m, so, k.tail0, set, k.dd ? (const int32_t *)kvs_sl[c] : (const int32_t *)nullptr); // (kvdedup-2: by slot)
    }
    // OWN_KV_SHARD=2: a fetch's staged rows (m lists at cl, staging rows from so) against the full mirror on the card,
    // folded into totals set (0 one-token steps, 1 blocks pulled, 2 halves pushed). sl null: KvGather's layout (entry e
    // at row so + e: KvStageCmp, as kvshard-1); sl = the push form's slot lists (KvStageCmpP: the row each slot names)
    void kvs_check(int c, int si, const int32_t *cl, unsigned m, size_t so, long tail0, int set, const int32_t *sl) {
        if (++kvs_stamp[c] == 0u) kvs_stamp[c] = 1u; // (the marks start at 0: no launch's number)
        const ops41sycl::KvStageCmp q{(unsigned)g.hd, m, o.kv_shard_r, (unsigned)o.tp, o.kv_tail, (unsigned)c, kvs_stamp[c],
                                      tail0, so};
        if (!sl)
            launch(c, (size_t)m * 512 * ops41sycl::KvStageCmp::WG, ops41sycl::KvStageCmp::WG, q, cl,
                   (const uint16_t *)kvs_stg[c], (const uint16_t *)ckv_mirror[c][si], kvs_mark[c], kvs_cw[c]);
        else
            launch(c, (size_t)m * 512 * ops41sycl::KvStageCmpP::WG, ops41sycl::KvStageCmpP::WG, ops41sycl::KvStageCmpP{q}, cl,
                   sl, (const uint16_t *)kvs_stg[c], (const uint16_t *)ckv_mirror[c][si], kvs_mark[c], kvs_cw[c]);
        launch(c, 1, 1, ops41sycl::KvStageFold{}, kvs_cw[c], kvs_ct[c] + 16 * set);
    }
    // ---- kvshard push (OWN_KV_PUSH; Options::kv_push; /home/steve/dsv41-work/kvshard/README-push.md) -----------------
    // In OWN_PX prompt halves (px_layers, OWN_PX_BCS copy lists) the rows a card does not hold come as copy-engine
    // pushes from their owners instead of KvGather's pulls: no card reads another card's memory while reading a prompt
    // (the prompt path's rule since tp107; the host resets of 11-10..14 came with card-to-card reads). One-token steps
    // and blocks outside the halves keep KvGather. Every card takes the same branch at the same host-order place.
    bool kvs_push_on(int c) const { return o.kv_push && px_run[c] && bcs_blk(); }
    // A half's fetch at an index layer (tpm_layer PX_P1; m tokens' lists at cl, the same on every card after ix_wait;
    // staging rows from so). On qs[c]: KvPushCount + KvPushScan (the staging rows laid out by class: class d < 6 = the
    // rows card d owns (r < tail0), class 6 = the tail's; base / count per class into kvp_hb), the copy of kvp_hb to
    // the host, KvPushSlots (every entry's slot), KvPushCopy (the tail's rows and this card's own rows into their
    // staging rows). The host waits for its copy of kvp_hb (the one host wait: a copy engine copies sizes the host
    // gives it), then kvs_push queues the push of this card's run [so + base[c], so + base[c] + n[c]) into every
    // peer's staging rows at the same rows (after KvPushCopy: an own event signalled on qs in its order; the flags
    // after the rows), and qs[c] waits right away until every peer's push of this half has landed (bcs_wait:
    // XchgWaitB on the copy flags) before the attention reads the staging rows. OWN_PX_SERIAL=1 or not, nothing runs
    // on qs[c] between its push and that wait: the push never runs beside this card's compute (as the serial
    // exchanges). OWN_KV_SHARD=2: every staged row compared with the mirror after the wait (set 2).
    // Hazards: (a) peer d's push into this card's half-h staging rows at index layer L2 vs this card's attention of
    // half h at the layers before L2 reading them: d pushes after its qs passed its wait for this card's X1 of half h
    // at layer L2 - 1 (every layer has X1 per half), which this card signals after that attention; (b) this card's
    // run read by its copy engine vs this card's next KvPushCopy into it (next index layer): every peer saw the flag
    // (after the rows) before its attention, which comes before its X1 of that layer, which this card waits for
    // before it gets there; (c) halves A and B use disjoint staging rows (so = px_tok * 512); one-token steps after
    // the block start after every push landed (b). The push numbers are bseq's (one per half and index layer on every
    // card at the same host-order place: the same numbers everywhere; OWN_PX_CHECK sees them as kind 3 pushes).
    void kvs_fetch_push(int c, int si, const int32_t *cl, unsigned m, size_t so) {
        constexpr unsigned K = ops41sycl::KVP_K;
        if (!m || so + (size_t)m * 512 > (size_t)mtb_n() * 512 || m > (unsigned)mtb_n())
            throw std::runtime_error("OWN_KV_PUSH: staging rows");
        const unsigned R = o.kv_shard_r, N = (unsigned)o.tp, hd = (unsigned)g.hd;
        const long tail0 = kvs_tail0(c, si);
        uint32_t *tb = kvp_tb[c];
        sycl::event eh;
        if (o.kv_dedup) { // kvdedup-1: one staging row per distinct listed row (kernels KvDd*: the same slots' bytes)
            const unsigned nw = kvd_nw, nq = kvd_nq;
            launch(c, nw, 256, ops41sycl::KvDdZero{nw}, kvd_bm[c], kvd_en[c]);
            launch(c, (size_t)m * 512, 256, ops41sycl::KvDdMark{m, nw}, cl, kvd_bm[c], kvd_en[c]);
            launch(c, (size_t)nq * ops41sycl::KvDdChunk::WG, ops41sycl::KvDdChunk::WG, ops41sycl::KvDdChunk{R, nw, tail0},
                   (const uint32_t *)kvd_bm[c], kvd_wpc[c], kvd_wpt[c], kvd_cc[c], kvd_ct[c]);
            launch(c, ops41sycl::KvDdScan::WG, ops41sycl::KvDdScan::WG, ops41sycl::KvDdScan{nq, N}, (const uint32_t *)kvd_cc[c],
                   (const uint32_t *)kvd_ct[c], kvd_cb[c], kvd_tq[c], (const uint32_t *)kvd_en[c], kvp_hb[c]);
            eh = qs[c].memcpy(kvp_h[c], kvp_hb[c], sizeof kvp_h[c]);
            launch(c, (size_t)m * 512, 256, ops41sycl::KvDdSlots{m, R, nw, tail0, so}, cl, (const uint32_t *)kvd_bm[c],
                   (const uint32_t *)kvd_wpc[c], (const uint32_t *)kvd_wpt[c], (const uint32_t *)kvd_cb[c],
                   (const uint32_t *)kvd_tq[c], kvs_sl[c]);
            launch(c, nw, 256, ops41sycl::KvDdRows{m, R, N, (unsigned)c, nw, tail0, so}, (const uint32_t *)kvd_bm[c],
                   (const uint32_t *)kvd_wpc[c], (const uint32_t *)kvd_wpt[c], (const uint32_t *)kvd_cb[c],
                   (const uint32_t *)kvd_tq[c], kvd_row[c]);
            constexpr unsigned G = 1024;
            launch(c, (size_t)G * ops41sycl::KvDdCopy::WG, ops41sycl::KvDdCopy::WG,
                   ops41sycl::KvDdCopy{hd, m, R, N, o.kv_tail, (unsigned)c, G, so}, (const uint32_t *)kvp_hb[c],
                   (const uint32_t *)kvd_row[c], (const uint16_t *)kvs_tail[c][si],
                   (const uint16_t *)kvs_chunk[c] + kvs_coff[si] * g.hd, kvs_stg[c]);
        } else {
        launch(c, (size_t)m * ops41sycl::KvPushCount::WG, ops41sycl::KvPushCount::WG, ops41sycl::KvPushCount{m, R, N, tail0},
               cl, tb);
        launch(c, ops41sycl::KvPushScan::WG, ops41sycl::KvPushScan::WG, ops41sycl::KvPushScan{m}, tb, kvp_hb[c]);
        eh = qs[c].memcpy(kvp_h[c], kvp_hb[c], sizeof kvp_h[c]);
        launch(c, (size_t)m * ops41sycl::KvPushSlots::WG, ops41sycl::KvPushSlots::WG,
               ops41sycl::KvPushSlots{m, R, N, tail0, so}, cl, (const uint32_t *)tb, kvs_sl[c]);
        launch(c, (size_t)m * 512 * ops41sycl::KvPushCopy::WG, ops41sycl::KvPushCopy::WG,
               ops41sycl::KvPushCopy{hd, m, R, N, o.kv_tail, (unsigned)c, tail0, so}, cl, (const int32_t *)kvs_sl[c],
               (const uint16_t *)kvs_tail[c][si], (const uint16_t *)kvs_chunk[c] + kvs_coff[si] * g.hd, kvs_stg[c]);
        }
        { // (KvPushSlots / KvPushCopy keep the card busy meanwhile; counted as twait counts a host wait)
            const int64_t tw0 = tl_on[c] ? tl_now() : 0;
            const double t0 = tp_hostprof ? now_s() : 0.0;
            eh.wait();
            if (tp_hostprof) tph_wait[c] += now_s() - t0;
            if (tw0) tl_hw[c].push_back({tl_step[c], tw0, tl_now()});
        }
        const uint32_t *h = kvp_h[c];
        bool ok = h[0] == 0;
        for (unsigned k = 0; k < K; ++k) { // the classes tile [0, rows) in order, inside the half's staging rows
            const uint64_t end = (uint64_t)h[k] + h[K + k];
            ok &= end <= (uint64_t)m * 512 && (k + 1 < K ? end == h[k + 1] : true) && (k > N ? h[K + k] == 0 : true);
        }
        if (!ok) {
            char b[160];
            std::snprintf(b, sizeof b, "OWN_KV_PUSH: card %d: the class bases / counts read back are not a layout (base 0 %u, "
                                       "own %u + %u, last %u + %u)", c, h[0], h[c], h[K + c], h[K - 1], h[2 * K - 1]);
            throw std::runtime_error(b);
        }
        const uint32_t seq = kvs_push(c, so + h[c], h[K + c]);
        bcs_wait(c, seq);
        ++kvs_np[c];
        const unsigned long long all = (unsigned long long)h[K - 1] + h[2 * K - 1];
        kvp_all[c] += all, kvp_tl[c] += h[K + N], kvp_own[c] += h[K + c];
        kvd_ent[c] += h[2 * K]; // (kvdedup-1: the list entries those rows stand for; 0 without it)
        kvp_max[c] = std::max<unsigned long long>(kvp_max[c], h[K + c]);
        if (o.kv_shard == 2) kvs_check(c, si, cl, m, so, tail0, 2, (const int32_t *)kvs_sl[c]);
    }
    // card c's staging rows [r0, r0 + n) into every peer's staging rows at the same rows on c's copy engine (bcs_push's
    // pattern: after everything queued on qs[c] so far, through an own event signalled on qs's native list in its
    // order; one in-order copy list), then the push number into each peer's copy flag word (arena word xbf + 16 c,
    // after the rows: the same list), then the event reset for its next use. n = 0 (no listed row of c's): the flags
    // only (every card pushes at the same places: the numbers stay the same everywhere). Returns the number.
    uint32_t kvs_push(int c, size_t r0, size_t n) {
        const uint32_t seq = ++bseq[c];
        if (seq >= BTBL) throw std::runtime_error("OWN_PX_BCS: push numbers past the table");
        if (r0 + n > (size_t)mtb_n() * 512) throw std::runtime_error("OWN_KV_PUSH: a push past the staging rows");
        ze_event_handle_t ev = bcs_ev[c][bcs_ei[c]++ % BNE];
        ze_command_list_handle_t cl = bcs_cl[c];
        zcheck(zeCommandListAppendSignalEvent(bcs_ql[c], ev), "signal on the queue");
        zcheck(zeCommandListAppendWaitOnEvents(cl, 1, &ev), "copy list wait");
        const size_t hd = (size_t)g.hd, bytes = n * hd * sizeof(uint16_t);
        for (int k = 1; k < o.tp; ++k) {
            const int d = (c + k) % o.tp; // (each card starts with a different peer)
            if (bytes)
                zcheck(zeCommandListAppendMemoryCopy(cl, (uint16_t *)kvs_speer[c][d] + r0 * hd, kvs_stg[c] + r0 * hd, bytes,
                                                     nullptr, 0, nullptr),
                       "kv rows copy");
        }
        for (int k = 1; k < o.tp; ++k) {
            const int d = (c + k) % o.tp;
            zcheck(zeCommandListAppendMemoryCopy(cl, (uint32_t *)xpeer[c][d] + xbf + 16 * c, bcs_tbl[c] + seq, 4, nullptr, 0,
                                                 nullptr),
                   "flag copy");
        }
        zcheck(zeCommandListAppendEventReset(cl, ev), "event reset");
        ++bcs_pushes[c];
        px_note(c, seq, 3, 0);
        return seq;
    }
    // at exit (the destructor, queues drained): fetch counts; OWN_KV_SHARD=2: the check's totals, read once
    void kvs_report() {
        long bad = 0;
        for (int c = 0; c < o.tp; ++c) {
            std::fprintf(stderr, "OWN_KV_SHARD=%u: card %d: %ld one-token / %ld block fetches pulled, %ld halves pushed\n",
                         o.kv_shard, c, kvs_n1[c], kvs_nm[c], kvs_np[c]);
            if (o.kv_push && kvs_np[c]) {
                const double a = kvp_all[c] ? (double)kvp_all[c] : 1.0;
                std::fprintf(stderr, "OWN_KV_PUSH: card %d: %llu rows staged in %ld halves (tail %.1f %%, own chunk %.1f %%, "
                                     "peers' pushes %.1f %%); pushed %llu rows to each of %d peers (%s GiB out in all), "
                                     "%llu rows at most per half\n",
                             c, kvp_all[c], kvs_np[c], 100.0 * (double)kvp_tl[c] / a, 100.0 * (double)kvp_own[c] / a,
                             100.0 * (double)(kvp_all[c] - kvp_tl[c] - kvp_own[c]) / a, kvp_own[c], o.tp - 1,
                             gib((size_t)kvp_own[c] * (size_t)g.hd * 2 * (size_t)(o.tp - 1)).c_str(), kvp_max[c]);
                if (o.kv_dedup)
                    std::fprintf(stderr, "OWN_KV_DEDUP=1: card %d: %llu list entries with a row staged as %llu distinct rows "
                                         "(%.1f x fewer)\n",
                                 c, kvd_ent[c], kvp_all[c], kvd_ent[c] / a);
            }
            if (o.kv_shard != 2 || !kvs_ct[c]) continue;
            uint64_t h[48] = {};
            try {
                qs[c].memcpy(h, kvs_ct[c], sizeof h).wait();
            } catch (...) {
                std::fprintf(stderr, "OWN_KV_SHARD=2: card %d: the counts could not be read\n", c);
                ++bad;
                continue;
            }
            for (int set = 0; set < 3; ++set) {
                const uint64_t *v = h + 16 * set;
                std::fprintf(stderr, "OWN_KV_SHARD=2 check: card %d %s: %llu lists, %llu rows compared (tail %llu, own chunk "
                                     "%llu, peers %llu), %llu words differ; distinct rows per list %.1f on average, %llu at most\n",
                             c, set == 2 ? "halves pushed" : set ? "blocks pulled" : "one-token", (unsigned long long)v[7],
                             (unsigned long long)v[0], (unsigned long long)v[2], (unsigned long long)v[3],
                             (unsigned long long)v[4], (unsigned long long)v[1], v[7] ? (double)v[5] / (double)v[7] : 0.0,
                             (unsigned long long)v[6]);
                bad += v[1] != 0;
            }
        }
        if (o.kv_shard == 2) std::fprintf(stderr, "OWN_KV_SHARD=2 check: %s\n", bad ? "MISMATCH" : "ALL SAME");
    }
    // publish() on card c, appending to its own mirrors (same kernels, same BF16 rounding; kvshard-1: its tail, the
    // owner's chunk)
    void publish_tp(int L, int c, int si, bool yarn) {
        auto &s = sc[c];
        const std::string p = "blk." + std::to_string(L) + ".";
        long gpos;
        if (cr_of(L) == 1) {
            gemv(c, p + "attn_compressor_kv.weight", s.xn, s.cw);
            rmsnorm(c, s.cw, p + "attn_compressor_norm.weight", g.hd, s.latent);
            gpos = cpos(c);
        } else {
            gemv(c, p + "attn_compressor_kv.weight", s.xn, s.cw);
            gemv(c, p + "attn_compressor_gate.weight", s.xn, s.scg);
            const int slot = (int)(cpos(c) % 2);
            launch(c, g.hd, 32, ops41sycl::ToF32A<Act>{g.hd}, (const act_t *)s.cw,
                   s.kv_state + (size_t)si * 2 * g.hd + (size_t)slot * g.hd);
            launch(c, g.hd, 32, ops41sycl::ToF32A<Act>{g.hd}, (const act_t *)s.scg,
                   s.score_state + (size_t)si * 2 * g.hd + (size_t)slot * g.hd);
            if (cpos(c) % 2 == 0) return;
            gpos = cpos(c) - 1;
            if (!o.small_fast || g.hd > 1024) throw std::runtime_error("tensor parallel: compressor pool form");
            if (o.smallk && g.hd == 512) // one channel per item, the statistic bracketed (the same outputs)
                launch_local<1024>(c, 512, ops41sycl::SkCompressPoolW<Act>{2, g.hd},
                                   (const float *)(s.kv_state + (size_t)si * 2 * g.hd),
                                   (const float *)(s.score_state + (size_t)si * 2 * g.hd),
                                   wp<float>(c, p + "attn_compressor_norm.weight"), s.latent);
            else
                launch_local<1024>(c, 32, ops41sycl::CompressPoolP<Act>{2, g.hd},
                                   (const float *)(s.kv_state + (size_t)si * 2 * g.hd),
                                   (const float *)(s.score_state + (size_t)si * 2 * g.hd),
                                   wp<float>(c, p + "attn_compressor_norm.weight"), s.latent);
        }
        gemv(c, p + "indexer.attn_k.weight", s.latent, s.kk);
        rmsnorm(c, s.kk, p + "indexer.k_norm.weight", 128, s.kk);
        rope(c, s.kk, 1, 128, gpos, yarn, false);
        rope(c, s.latent, 1, g.hd, gpos, yarn, false);
        const size_t cap = si == 3 ? (size_t)max_seq + 2 : (size_t)max_seq / 2 + 2;
        if ((size_t)tlen[c][si] + 1 > cap) throw std::runtime_error("compressed cache full (max_seq)");
        if (o.kv_shard) { // kvshard-1: the row into its tail slot, its owner's chunk (OWN_KV_SHARD=2: and the mirror)
            const long r = tlen[c][si];
            const size_t hd = (size_t)g.hd;
            uint16_t *own = ops41sycl::kvs_owner(r, o.kv_shard_r, (unsigned)o.tp) == (long)c
                                ? kvs_chunk[c] + (kvs_coff[si] + (size_t)ops41sycl::kvs_local(r, o.kv_shard_r, (unsigned)o.tp)) * hd
                                : (uint16_t *)nullptr;
            uint16_t *mir = o.kv_shard == 2 ? ckv_mirror[c][si] + (size_t)r * hd : (uint16_t *)nullptr;
            launch(c, (size_t)std::max(g.hd, 128), 64, ops41sycl::PubAppendS<Act>{g.hd, 128, (int)r}, (const act_t *)s.latent,
                   (const act_t *)s.kk, kvs_tail[c][si] + (size_t)(r % (long)o.kv_tail) * hd, own, mir, ik_mirror[c][si]);
        } else
            launch(c, (size_t)std::max(g.hd, 128), 64, ops41sycl::PubAppendA<Act>{g.hd, 128, (int)tlen[c][si]},
                   (const act_t *)s.latent, (const act_t *)s.kk, ckv_mirror[c][si], ik_mirror[c][si]);
        ++tlen[c][si];
    }
    // engram rows for this step's two engram layers: decoded and uploaded at step start
    // (the queue is empty then), so layers 1 and 14 do not drain it
    void tp_engram_upload(int c) {
        auto l = iq3::layout(iq3::Type::Q5_K);
        for (int li = 0; li < 2; ++li) {
            const int L = li == 0 ? 1 : 14;
            if (L < o.layer_begin || L >= o.layer_end || !eng_base[li]) continue;
            if ((long)comp_ids.size() <= cpos(c)) throw std::runtime_error("comp_ids behind position");
            int64_t ids[24];
            engram_hash((int)cpos(c), li, ids);
            const unsigned fl = eng_flip[c][li]++ & 1;
            if (o.eng_dev) {
                uint8_t *raw = h_engr[c][li][fl].data();
                for (int k = 0; k < 24; ++k)
                    std::memcpy(raw + (size_t)k * l.bytes, eng_base[li] + (size_t)ids[k] * l.bytes, l.bytes);
                const auto q0 = std::chrono::steady_clock::now();
                if (o.eng_cq) { // the copy on the card's copy queue; the decode launch waits for it by event
                    const sycl::event ce = cqs[c].memcpy(tengr[c][li], raw, (size_t)24 * l.bytes);
                    const ops41sycl::EngRowsA<Act> k{24u};
                    const uint8_t *src = tengr[c][li];
                    act_t *dst = teng[c][li];
                    auto e = qs[c].submit([&](sycl::handler &hh) {
                        hh.depends_on(ce);
                        hh.parallel_for(sycl::nd_range<1>((size_t)24 * 256, 256), [=](sycl::nd_item<1> it) { k(it, src, dst); });
                    });
                    kev(c, kname<ops41sycl::EngRowsA<Act>>(), e);
                    eng_tq[c] += std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
                    continue;
                }
                auto ce = qs[c].memcpy(tengr[c][li], raw, (size_t)24 * l.bytes);
                if (tl_on[c]) tl_add(c, "copy: engram rows, host to card", ce);
                launch(c, (size_t)24 * 256, 256, ops41sycl::EngRowsA<Act>{24u}, (const uint8_t *)tengr[c][li], teng[c][li]);
                eng_tq[c] += std::chrono::duration<double>(std::chrono::steady_clock::now() - q0).count();
                continue;
            }
            std::vector<act_t> &rows = h_eng[c][li][fl];
            for (int k = 0; k < 24; ++k) {
                const uint8_t *row = eng_base[li] + (size_t)ids[k] * l.bytes;
                for (int i = 0; i < 256; ++i) rows[k * 256 + i] = Act::wr(iq3::decode(iq3::Type::Q5_K, row, i));
            }
            auto ce = qs[c].memcpy(teng[c][li], rows.data(), rows.size() * sizeof(act_t));
            if (tl_on[c]) tl_add(c, "copy: engram rows, host to card", ce);
        }
    }
    // eng_split: engram_kv depends on the token only, so at step start each card computes its rows of both
    // engram layers and pushes them to every peer (no wait); a later exchange's wait covers them (the
    // peers' flags for it come after this push in their queues), else engram_tp waits for this one
    void tp_engram_kv(int c) {
        if (!o.eng_split) return;
        bool any = false;
        for (int li = 0; li < 2; ++li) {
            const int L = li == 0 ? 1 : 14;
            if (L < o.layer_begin || L >= o.layer_end || !eng_base[li]) continue;
            gemv_part(c, "blk." + std::to_string(L) + ".engram_kv.weight", teng[c][li],
                      xarena[c] + xeng + (size_t)li * 5 * g.h + te0[c]);
            any = true;
        }
        if (any) eng_seq[c] = xchg(c, xeng, 5u * (unsigned)g.h, 2, te0[c], te1[c], 1, 0, XP_ENG);
    }
    void engram_tp(int L, int c) {
        const int li = L == 1 ? 0 : 1;
        const std::string p = "blk." + std::to_string(L) + ".";
        const float *kv = sc[c].kvbuf;
        if (o.eng_split) {
            // loads: the rows arrive only by this copy; stores: a later exchange's wait already covers them
            if (use_pull(XP_ENG, 2) || xseq[c] == eng_seq[c])
                xchg(c, xeng, 5u * (unsigned)g.h, 2, te0[c], te1[c], 2, eng_seq[c], XP_ENG);
            kv = xarena[c] + xeng + (size_t)li * 5 * g.h;
        } else {
            gemv(c, p + "engram_kv.weight", teng[c][li], sc[c].kvbuf);
        }
        if (!o.small_fast || g.h % 32) throw std::runtime_error("tensor parallel: engram gate form");
        if (ops41sycl::g_eng_ff && o.smallk && g.h == 5120) // run_wg<16> unrolled, fma squares, kv rows prefetched
            launch_wgl<8 * 16 + 2>(c, 4, 512, ops41sycl::SkEngramGateW<16>{g.h}, streams[c], kv,
                                   wp<float>(c, p + "engram_gate.weight"));
        else if (ops41sycl::g_eng_ff) // OWN_ENG_FF: the bracket over 16 sub-groups per stream (the same gate bit for bit)
            launch_wgl<8 * 16 + 2>(c, 4, 512, ops41sycl::EngramGateW<16>{ops41sycl::EngramGateP{g.h}}, streams[c], kv,
                                   wp<float>(c, p + "engram_gate.weight"));
        else
            launch_sg(c, 4, ops41sycl::EngramGateP{g.h}, streams[c], kv, wp<float>(c, p + "engram_gate.weight"));
    }
    void tp_embed(int c, int32_t token, bool wait = true) {
        const auto &te = we("token_embd.weight");
        const uint8_t *row = (const uint8_t *)wgt[c].at("token_embd.weight").p + (size_t)token * wrb(te);
        launch(c, g.h, 32, ops41sycl::EmbedRowA<Act>{te.type, g.h}, row, sc[c].x);
        if (o.pre_k) {
            launch(c, g.h, 32, ops41sycl::Broadcast4PA<Act>{g.h}, (const act_t *)sc[c].x, streams[c], sc[c].cur_pre);
        } else {
            launch(c, g.h, 32, ops41sycl::Broadcast4A<Act>{g.h}, (const act_t *)sc[c].x, streams[c]);
            float pm[4] = {1, 0, 0, 0};
            auto ce = qs[c].memcpy(sc[c].cur_pre, pm, 16);
            if (tl_on[c]) tl_add(c, "copy: pre-mix, host to card", ce);
        }
        if (wait) twait(c);
    }
    // final norm + this card's logits rows + its argmax candidates (to the host)
    void tp_head(int c) {
        auto &s = sc[c];
        const int H_ = g.h;
        if (!x_ready[c]) // else the last FFN's HcPostPreP already collapsed the streams into s.x
            launch(c, H_, 32, ops41sycl::HcPreA<Act>{H_}, (const act_t *)streams[c], (const float *)s.cur_pre, s.x);
        x_ready[c] = false;
        rmsnorm(c, s.x, "output_norm.weight", H_, s.xn);
        gemv_part(c, "output.weight", s.xn, tlog[c]);
        const int nl = tv1[c] - tv0[c], G = (nl + AM_CH - 1) / AM_CH;
        launch_sg(c, G, ops41sycl::ArgmaxP1O{nl, AM_CH, tv0[c], g.vocab}, (const float *)tlog[c], tam_v[c], tam_i[c]);
        h_amv[c].resize(G);
        h_ami[c].resize(G);
        auto ce = qs[c].memcpy(h_amv[c].data(), tam_v[c], (size_t)G * 4);
        if (tl_on[c]) tl_add(c, "copy: argmax values, card to host", ce);
        ce = qs[c].memcpy(h_ami[c].data(), tam_i[c], (size_t)G * 4);
        if (tl_on[c]) tl_add(c, "copy: argmax ids, card to host", ce);
        twait(c);
        prof("head", c);
    }
    // ArgmaxP2's comparison over every card's candidates: the order-free
    // definition (largest non-NaN value, lowest index among equals)
    int32_t tp_argmax() const {
        float bv = -INFINITY;
        int bi = 0x7fffffff;
        for (int c = 0; c < o.tp; ++c)
            for (size_t k = 0; k < h_amv[c].size(); ++k) {
                const float ov = h_amv[c][k];
                const int oi = h_ami[c][k];
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
        return bi;
    }
    void tp_card_step(int c) {
        const double t0 = now_s();
        if (tl_path) tl_begin(c); // OWN_TIMELINE: answer steps OWN_TIMELINE_STEPS
        if (xw_path) xw_begin(c); // OWN_XWAIT: this step's exchanges from slot 0
        commit_pending(c);
        x_ready[c] = false; // a step that failed part-way must not leave it set
        fin_attn[c] = false;
        xt[c].on = xt[c].pending = false;
        if (o.eng_spread) engram_ask_share(c); // eng-spread-1: this card's share of the step's row requests
        auto eng = [&] {
            const auto e0 = std::chrono::steady_clock::now();
            rusage r0{}, r1{};
            getrusage(RUSAGE_THREAD, &r0);
            tp_engram_upload(c);
            getrusage(RUSAGE_THREAD, &r1);
            eng_ru_add(c, r0, r1);
            eng_t[c] += std::chrono::duration<double>(std::chrono::steady_clock::now() - e0).count();
            ++eng_n[c];
            if (o.eng_gate & 2u) eng_gate(c); // eng-gate-1, one-token steps
        };
        if (!o.eng_late) eng();
        if (o.layer_begin == 0) tp_embed(c, tp_tok, !o.eng_late); // late: the rows' copy is later, nothing to wait for
        else twait(c);
        if (c == o.prof_card) prof_begin(c);
        if (!o.eng_late) {
            tp_engram_kv(c);
            prof("engram", c);
        }
        bool eng_done = !o.eng_late;
        for (int L = o.layer_begin; L < o.layer_end; ++L) {
            if (!eng_done && L >= 1) { // after layer 0's launches: the host reads the rows while the card runs them
                eng();
                tp_engram_kv(c);
                prof("engram", c);
                eng_done = true;
            }
            for (int ph = 0; ph < 6; ++ph) tp_phase(L, c, ph);
        }
        if (o.head && !skip_head) tp_head(c);
        else twait(c);
        if (tl_path) tl_end(c);
        tph_step[c] += now_s() - t0;
    }
    void tp_worker(int c) {
        long seen = 0;
        for (;;) {
            if (!tp_poll(o.tp_spin_us, [&] { return tp_quit.load() || tp_gen.load() != seen; })) {
                std::unique_lock<std::mutex> lk(tp_mu);
                tp_cv.wait(lk, [&] { return tp_quit.load() || tp_gen.load() != seen; });
            }
            if (tp_quit) return;
            seen = tp_gen.load();
            tpd_wake[c] = now_s();
            const double tpd_e0 = eng_t[c], tpd_q0 = eng_tq[c], tpd_s0 = eng_tsh[c], tpd_g0 = eg_wait[c];
            long tpd_r0[4];
            for (int k = 0; k < 4; ++k) tpd_r0[k] = eng_ru[c][k];
            try {
                if (dr_step) dr_card_step(c);
                else if (mt_n > 0) tpm_card_step(c);
                else tp_card_step(c);
            } catch (const std::exception &e) {
                tp_abort = true;
                std::lock_guard<std::mutex> lk(tp_mu);
                if (tp_err.empty()) tp_err = "card " + pci[c] + ": " + e.what();
            }
            tpd_eng[c] = eng_t[c] - tpd_e0;
            tpd_engq[c] = eng_tq[c] - tpd_q0;
            tpd_engs[c] = eng_tsh[c] - tpd_s0;
            tpd_gate[c] = eg_wait[c] - tpd_g0;
            for (int k = 0; k < 4; ++k) tpd_ru[c][k] = eng_ru[c][k] - tpd_r0[k];
            tpd_end[c] = now_s();
            if (tp_left.fetch_sub(1) == 1) {
                std::lock_guard<std::mutex> lk(tp_mu);
                tp_done_cv.notify_all();
            }
        }
    }
    // trace a vector whose row slices live on different cards: card c's
    // [a_c, b_c) x mult floats, read at src_c + a_c * mult (or at src_c when local)
    void tr_gather(int L, int tag, const int *a, const int *b, size_t mult, size_t n, bool local,
                   const float *const *src) {
        if (!tracing()) return;
        std::vector<float> f(n);
        for (int c = 0; c < o.tp; ++c) {
            const size_t k = (size_t)(b[c] - a[c]) * mult;
            qs[c].memcpy(f.data() + (size_t)a[c] * mult, src[c] + (local ? 0 : (size_t)a[c] * mult), k * 4).wait();
        }
        trw(L, tag, f.data(), n);
    }
    // the tp=1 trace records in the same order (serial mode only)
    void tp_trace(int L, int ph) {
        if (!tracing()) return;
        const int H_ = g.h;
        auto &s = sc[0];
        const float *src[TILES] = {};
        switch (ph) {
        case 0:
            if (L == 1 || L == 14) tra(L, TT_ENGRAM, 0, streams[0], 4 * (size_t)H_);
            trf(L, TT_ATTN_MIX_PRE, 0, s.pre_a, 4);
            trf(L, TT_ATTN_MIX_POST, 0, s.post_a, 4);
            trf(L, TT_ATTN_MIX_COMB, 0, s.comb_a, 16);
            tra(L, TT_ATTN_IN, 0, s.xn, H_);
            for (int c = 0; c < o.tp; ++c) src[c] = sc[c].q;
            tr_gather(L, TT_Q, thq0, thq1, g.hd, (size_t)g.qh * g.hd, false, src);
            tra(L, TT_KV, 0, s.kvn, g.hd);
            break;
        case 1:
            if (cr_of(L)) // (kvshard-1: the list itself; the attention's list holds the staging rows' slots)
                tri(L, TT_CIDX, 0, o.kv_shard ? (const int32_t *)cidx_mirror[0][isrc_for(L)] : (const int32_t *)(s.idxs_cat + 128), 512);
            for (int c = 0; c < o.tp; ++c) src[c] = sc[c].of;
            tr_gather(L, TT_ATTN_O, thq0, thq1, g.hd, (size_t)g.qh * g.hd, false, src);
            tra(L, TT_ATTN_OA, 0, s.oa, g.ototal);
            break;
        case 2:
            tra(L, TT_ATTN_OUT, 0, s.ob, H_);
            break;
        case 3:
            tra(L, TT_STREAMS_ATTN, 0, streams[0], 4 * (size_t)H_);
            trf(L, TT_FFN_MIX_PRE, 0, s.pre_f, 4);
            tra(L, TT_FFN_IN, 0, s.xn, H_);
            break;
        case 4:
            trf(L, TT_ROUTE_LOGITS, 0, s.router, g.experts);
            tri(L, TT_ROUTE_IDS, 0, s.ids, 6);
            trf(L, TT_ROUTE_PROB, 0, s.prob, 6);
            for (int c = 0; c < o.tp; ++c) src[c] = sc[c].shd;
            tr_gather(L, TT_SHARED_DOWN, td0, td1, 1, H_, true, src);
            tra(L, TT_FFN_OUT, 0, s.ob, H_);
            break;
        case 5:
            tra(L, TT_STREAMS_FFN, 0, streams[0], 4 * (size_t)H_);
            break;
        }
    }
    // one host thread for every card in phase order (trace runs): every card's
    // kernels of a phase, exchanges included, are queued before any host wait
    void tp_step_serial(int32_t token) {
        for (int c = 0; c < o.tp; ++c) {
            commit_pending(c);
            x_ready[c] = fin_attn[c] = false;
            xt[c].on = xt[c].pending = false;
        }
        for (int c = 0; c < o.tp; ++c) tp_engram_upload(c);
        if (o.layer_begin == 0) {
            for (int c = 0; c < o.tp; ++c) tp_embed(c, token);
            tra(0, TT_EMBED, 0, streams[0], 4 * (size_t)g.h);
        }
        prof_begin(o.prof_card);
        for (int c = 0; c < o.tp; ++c) {
            tp_engram_kv(c);
            prof("engram", c);
        }
        for (int L = o.layer_begin; L < o.layer_end; ++L)
            for (int ph = 0; ph < 6; ++ph) {
                // (OWN_QB_OFF: phase 0's helpers first, so no heavy card's queue waits for a card not yet submitted)
                for (int i = 0; i < o.tp; ++i) tp_phase(L, ph == 0 ? qbo_ord[i] : i, ph);
                // fin_move: the attention mix is final only after phase 2; the records of phases 0-1 are
                // read then (in the same order; nothing they read changes before phase 3)
                if (o.fin_move && ph < 2) continue;
                if (o.fin_move && ph == 2) {
                    tp_trace(L, 0);
                    tp_trace(L, 1);
                }
                tp_trace(L, ph);
            }
        if (o.head && !skip_head) {
            for (int c = 0; c < o.tp; ++c) tp_head(c);
            tra(40, TT_FINAL_N, 0, sc[0].xn, g.h);
            const float *src[TILES] = {};
            for (int c = 0; c < o.tp; ++c) src[c] = tlog[c];
            tr_gather(40, TT_LOGITS, tv0, tv1, 1, g.vocab, true, src);
        } else {
            for (int c = 0; c < o.tp; ++c) qs[c].wait();
        }
    }
#include "backend_sycl_v41_mt.inc"
#include "backend_sycl_v41_draft.inc"
    int32_t decode_step_tp(int32_t token) {
        if (!o.eng_spread || tp_th.empty() || tracing()) engram_prefetch();
        ++tp_stepn;
        tp_tok = token;
        if (!tp_th.empty() && !tracing()) { // traced steps run phase by phase from this thread (workers parked)
            tp_abort = false;
            tp_go();
            tp_join();
            if (!tp_err.empty()) throw std::runtime_error("tensor-parallel step: " + tp_err);
        } else {
            tp_step_serial(token);
        }
        for (int c = 0; c < o.tp; ++c) {
            if (xerr[c][2]) // OWN_XLL (sycl_v41_xll.hpp): xerr[c][2] / [3] = the first failure code and its exchange number
                throw std::runtime_error("card " + pci[c] + ": one-trip exchange (OWN_XLL) failed, code 0x" +
                                         [](unsigned v) { char b[16]; std::snprintf(b, sizeof b, "%x", v); return std::string(b); }(xerr[c][2]) +
                                         " at exchange " + std::to_string(xerr[c][3]) +
                                         " (1 + d: card d's rows never came; 0x100 + d: a newer unit of card d; 0x200 / 0x300 + d: card d's flag never came)");
            if (xerr[c][0])
                throw std::runtime_error("card " + pci[c] + ": card-to-card exchange timed out waiting for card " +
                                         std::to_string((int)xerr[c][0] - 1) + " (one-token step at position " +
                                         std::to_string(pos) + ", step " + std::to_string(tp_stepn) + "; " + tpd_report() + ")");
            if (xerr[c][1]) throw std::runtime_error("card " + pci[c] + ": attention (one launch) timed out waiting for its score tiles");
        }
        if (xw_path) // OWN_XWAIT records of this step (main thread: every card is done)
            for (int c = 0; c < o.tp; ++c) xw_collect(c);
        if (tl_path) tl_step_done(); // OWN_TIMELINE
        const int32_t next = o.head && !skip_head ? tp_argmax() : -1;
        ++pos;
        if (tp_hostprof && !tp_th.empty() && ++tph_n % 32 == 0) {
            std::fprintf(stderr, "host per step (ms), %ld steps: ", tph_n);
            for (int c = 0; c < o.tp; ++c)
                std::fprintf(stderr, " card%d %.2f (blocked %.2f, busy %.2f)", c, tph_step[c] / 32 * 1e3,
                             tph_wait[c] / 32 * 1e3, (tph_step[c] - tph_wait[c]) / 32 * 1e3);
            std::fprintf(stderr, "\n");
            for (int c = 0; c < o.tp; ++c) tph_step[c] = tph_wait[c] = 0;
        }
        return next;
    }
#else
    void tp_setup() { throw std::runtime_error("tensor parallel needs the f32-activation build"); }
    int32_t decode_step_tp(int32_t) { throw std::runtime_error("tensor parallel needs the f32-activation build"); }
  public:
    int32_t decode_block_tp(const int32_t *, int) { throw std::runtime_error("tensor parallel needs the f32-activation build"); }
  private:
    void tp_worker(int) {}
#endif

    // tok_p >= 0: the token at position p (not yet in comp_ids); ahead: the tokens after comp_ids' end (the
    // prompt's next block, read ahead of its step: engram_ask_ahead)
    void engram_hash(int p, int li, int64_t *ids24, long long tok_p = -2,
                     const std::vector<int64_t> *ahead = nullptr) const {
        const long nc = (long)comp_ids.size();
        for (int i = 1; i <= 3; ++i) {
            uint64_t rolling = 0;
            for (int sh = 0; sh <= i; ++sh) {
                const long q = p - sh;
                long long tk = sh == 0 && tok_p >= 0 ? tok_p
                               : q < 0 ? eng_pad
                               : q < nc ? comp_ids[q]
                               : ahead && q - nc < (long)ahead->size() ? (*ahead)[q - nc] : eng_pad;
                if (tk == -1) tk = eng_pad;
                rolling ^= (uint64_t)(tk * eng_mult[li][sh]);
            }
            int64_t r = (int64_t)rolling;
            for (int h = 0; h < 8; ++h) {
                int64_t pr = eng_primes[li][i - 1][h];
                int64_t v = r % pr;
                if (v < 0) v += pr;
                ids24[(i - 1) * 8 + h] = v + eng_off[li][(i - 1) * 8 + h];
            }
        }
    }
    // engram (layers 1/14): 24 hashed rows from the NVMe Q5_K table, decoded
    // on host, projected and gated on the layer's card.
    void engram_host(int L, int t) {
        auto &s = sc[t];
        int li = L == 1 ? 0 : 1;
        if ((long)comp_ids.size() <= pos) throw std::runtime_error("comp_ids behind position");
        int64_t ids[24];
        engram_hash((int)pos, li, ids);
        auto l = iq3::layout(iq3::Type::Q5_K);
        std::vector<act_t> &rows = h_eng[t][li][eng_flip[t][li]++ & 1]; // persistent: the upload below does not wait
        for (int c = 0; c < 24; ++c) {
            const uint8_t *row = eng_base[li] + (size_t)ids[c] * l.bytes;
            for (int i = 0; i < 256; ++i)
                rows[c * 256 + i] = Act::wr(iq3::decode(iq3::Type::Q5_K, row, i));
        }
        const std::string p = "blk." + std::to_string(L) + ".";
        auto ev = qs[t].memcpy(s.eng_rows, rows.data(), rows.size() * sizeof(act_t));
        if (h2d_wait) ev.wait();
        gemv(t, p + "engram_kv.weight", s.eng_rows, s.kvbuf);
#ifndef OWN41_ACT_BF16
        if (o.small_fast && g.h % 32 == 0) {
            launch_sg(t, 4, ops41sycl::EngramGateP{g.h}, streams[t], (const act_t *)s.kvbuf,
                      wp<float>(t, p + "engram_gate.weight"));
            return;
        }
#endif
        launch(t, 4, 4, ops41sycl::EngramGateA<Act>{g.h}, streams[t], (const act_t *)s.kvbuf,
               wp<float>(t, p + "engram_gate.weight"));
    }

    // ropedev-1 at load (before the upload: the start's host copies are done while the cards are quiet): the
    // frequencies to every card; then every window of [0, max_seq) computed on the first card (RopeFillD) and compared
    // float for float with the host's own rope_fill; each difference becomes a fix-up (the host's value) that RopeFixD
    // writes after every refill. The refills then equal the host's tables by construction (test_rope_fill: 2 of
    // 134,217,728 floats differ over 1,048,576 positions).
    void rope_dev_setup() {
        const double t0 = now_s();
        std::vector<double> f64(rwf[1]); // yarn then base
        f64.insert(f64.end(), rwf[0].begin(), rwf[0].end());
        int tv = -1;
        for (int t = 0; t < TILES; ++t) {
            if (!active[t]) continue;
            if (tv < 0) tv = t;
            rwfd[t] = dalloc<double>(t, 64, false);
            qs[t].memcpy(rwfd[t], f64.data(), 64 * sizeof(double)).wait();
        }
        const size_t W4 = (size_t)4 * RW * 32;
        float *scr = sycl::malloc_device<float>(W4, qs[tv]);
        if (!scr) throw std::runtime_error("OWN_ROPE_DEV: scratch allocation failed");
        std::vector<float> dv(W4), hv(W4);
        std::vector<uint32_t> fpos, fidx;
        std::vector<float> fval;
        long done = 0; // positions [0, done) compared
        while (done < (long)max_seq) {
            const long w0 = std::min(done, (long)max_seq - RW);
            launch(tv, (size_t)RW * 32, 256, ops41sycl::RopeFillD{(int)w0, (unsigned)RW}, (const double *)rwfd[tv], scr);
            qs[tv].memcpy(dv.data(), scr, W4 * 4).wait();
            float *cy = hv.data(), *sy = cy + (size_t)RW * 32, *cbs = sy + (size_t)RW * 32, *sbs = cbs + (size_t)RW * 32;
            rope_fill(cy, sy, 1, w0, RW);
            rope_fill(cbs, sbs, 0, w0, RW);
            for (size_t k = 0; k < W4; ++k) {
                const long pos = w0 + (long)((k % ((size_t)RW * 32)) / 32);
                if (pos < done || std::memcmp(&dv[k], &hv[k], 4) == 0) continue;
                fpos.push_back((uint32_t)pos);
                fidx.push_back((uint32_t)(k / ((size_t)RW * 32) * 32 + k % 32));
                fval.push_back(hv[k]);
            }
            done = w0 + RW;
        }
        sycl::free(scr, qs[tv]);
        rfx_n = (unsigned)fpos.size();
        const size_t m = std::max<size_t>(rfx_n, 1);
        fpos.resize(m), fidx.resize(m), fval.resize(m);
        for (int t = 0; t < TILES; ++t) {
            if (!active[t]) continue;
            rfx_pos[t] = dalloc<uint32_t>(t, m, false);
            rfx_idx[t] = dalloc<uint32_t>(t, m, false);
            rfx_val[t] = dalloc<float>(t, m, false);
            qs[t].memcpy(rfx_pos[t], fpos.data(), m * 4);
            qs[t].memcpy(rfx_idx[t], fidx.data(), m * 4);
            qs[t].memcpy(rfx_val[t], fval.data(), m * 4).wait();
        }
        std::fprintf(stderr, "OWN_ROPE_DEV: every rope window of %d positions computed on card %s and compared with the "
                             "host's: %u floats differ, written by fix-ups (%.1f s)\n", max_seq, pci[tv].c_str(), rfx_n,
                     now_s() - t0);
        for (unsigned j = 0; j < rfx_n && j < 8; ++j)
            std::fprintf(stderr, "OWN_ROPE_DEV: fix-up position %u table %u slot %u\n", fpos[j], fidx[j] >> 5, fidx[j] & 31u);
    }
    void build_rope_tables() {
        // cos/sin for 32 pair slots per position; yarn (theta 160000, factor
        // 16, beta 32/1, orig 65536) and base. Exact copy of the CPU runner.
        int P = max_seq;
        std::vector<float> cy((size_t)P * 32), sy((size_t)P * 32), cb((size_t)P * 32), sb((size_t)P * 32);
        auto fill = [&](std::vector<float> &c, std::vector<float> &s, int yarn, bool rows = true) {
            const int dim = 64;
            double base = yarn ? 160000.0 : 10000.0;
            std::vector<double> f(dim / 2);
            for (int i = 0; i < dim / 2; ++i) f[i] = 1.0 / std::pow(base, (2.0 * i) / dim);
            if (yarn) {
                double orig = 65536.0, factor = 16.0, beta_fast = 32.0, beta_slow = 1.0;
                auto corrected = [&](double rot) {
                    return dim * std::log(orig / (rot * 2 * M_PI)) / (2 * std::log(base));
                };
                double low = std::max(std::floor(corrected(beta_fast)), 0.0);
                double high = std::min(std::ceil(corrected(beta_slow)), (double)dim - 1);
                for (int i = 0; i < dim / 2; ++i) {
                    double ramp = std::clamp((i - low) / std::max(high - low, 1e-3), 0.0, 1.0);
                    double smooth = 1 - ramp;
                    f[i] = f[i] / factor * (1 - smooth) + f[i] * smooth;
                }
            }
            rwf[yarn ? 1 : 0] = f; // (ropewin-1: rope_fill's frequencies)
            if (!rows) return;
            for (int p = 0; p < P; ++p)
                for (int i = 0; i < 32; ++i) {
                    c[(size_t)p * 32 + i] = (float)std::cos(p * f[i]);
                    s[(size_t)p * 32 + i] = (float)std::sin(p * f[i]);
                }
        };
        rwin = o.rope_win && (long)P > 2 * RW; // ropewin-1 (OWN_ROPE_WIN)
        if (rwin) {
            fill(cy, sy, 1, false);
            fill(cb, sb, 0, false);
            if (o.rope_dev) rope_dev_setup();
            for (int t = 0; t < TILES; ++t) {
                if (!active[t]) continue;
                rwdev[t][0] = dalloc<float>(t, (size_t)4 * RW * 32, false);
                rwdev[t][1] = dalloc<float>(t, (size_t)4 * RW * 32, false);
                rw0[t] = -1;
                rope_ensure(t, 0);
                qs[t].wait();
            }
            std::fprintf(stderr, "OWN_ROPE_WIN: rope tables as a %ld-position window per card, two copies (%.2f GiB less per card)\n",
                         RW, (double)((size_t)P - 2 * RW) * 32 * 4 * 4 / (1u << 30));
            return;
        }
        fill(cy, sy, 1);
        fill(cb, sb, 0);
        for (int t = 0; t < TILES; ++t) {
            if (!active[t]) continue;
            cos_yarn[t] = dalloc<float>(t, (size_t)P * 32, false);
            sin_yarn[t] = dalloc<float>(t, (size_t)P * 32, false);
            cos_base[t] = dalloc<float>(t, (size_t)P * 32, false);
            sin_base[t] = dalloc<float>(t, (size_t)P * 32, false);
            qs[t].memcpy(cos_yarn[t], cy.data(), cy.size() * 4);
            qs[t].memcpy(sin_yarn[t], sy.data(), sy.size() * 4);
            qs[t].memcpy(cos_base[t], cb.data(), cb.size() * 4);
            qs[t].memcpy(sin_base[t], sb.data(), sb.size() * 4);
            qs[t].wait(); // host vectors are locals
        }
    }
};

} // namespace own41
#endif
