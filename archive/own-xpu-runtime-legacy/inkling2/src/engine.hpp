// engine.hpp: the Inkling-2 forward pass on one card, one sequence. Activations are F32 and token-major
// ([ntok][n], the ggml order with ne0 contiguous); the K/V cache is FP16. Follows src/models/inkling2.cpp of the
// reference tree step by step (line numbers in the comments; the full write-up is notes/inkling2-forward.md).
// This first version aims at being right, not fast: plain kernels, one launch per step, no graphs.
#pragma once
#include "dump.hpp"
#include "model.hpp"
#include "attn_tiles.hpp"
#include "attn_flash.hpp"
#include "fused.hpp"
#include "tok_tiles.hpp"
#include "multi.hpp"
#include "xmx_moe.hpp"
#include "xmx_moe_down_tail.hpp"
#include "xmx_nvfp4_dec.hpp"
#include "attn_win_short.hpp"
#include "xmx_esimd.hpp"
#include "xmx_q.hpp"
#include <unordered_map>
#include <set>
#include <map>
#include <array>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <mutex>
#include <optional>
#include <thread>
#include "warm.hpp"
#include "shard_plan.hpp"
#ifdef INK_WIDE_MULTI
#include "multi_plan.hpp"
#include "xmx_moe_wide.hpp"
#include "xmx_moe_wide_v2.hpp"
#include "xmx_moe_wide_v3.hpp"
#include "ctl_wide_batch.hpp"
#include "xmx_q_wide.hpp"
#include "xmx_q_wide_direct.hpp"
#include "swa_ring_wide.hpp"
#include "xmx_dense_wide.hpp"
#include "xmx_dense_wide_r2.hpp"
#include <iterator>
#include <span>
#endif
#include "live_plan.hpp"
#include "attn_prep_opt.hpp" // every build: attn_prep_dc (INK_PREP_DC); attn_prep_tiles<8, false> under non-wide INK_PREP_RT_LONG=1; attn_prep_tiles<8, true> under INK_WIDE_MULTI only
#ifndef INK_WIDE_MULTI
#include "attn_prep_nopriv.hpp" // Win #58D: zero-private-stack ApoDcNoPrivK & ApoRtNoPrivK<8, true> (INK_APO_NOPRIV=1)
#endif
#include "ops.hpp"
#include "xmx_small3_ppair.hpp"
#include "moe_route_opt.hpp"
#ifdef INK_WIDE_MULTI
#include "moe_route_plan_wide.hpp"
#endif
#include "xmx_q_direct.hpp"
#include "xmx_prod2_ppair.hpp"
#include "moe_route_group_opt.hpp"
#include "mix_live_opt.hpp"
#include "mix_live_nopriv.hpp"
#include "mix_save_nopriv.hpp"
#include "loop_mix_nopriv.hpp"
#include "rms_norm3_nopriv.hpp"
#include "ctl_out_pack64.hpp"
#include "ctl_down_fused.hpp"
#include "ctl_down_fused_m.hpp"
#include "wide_softcap_argmax.hpp"
#ifdef INK_WIDE_MULTI
#include "wide_q6_out.hpp"
#include "ctl_down_fused_wide.hpp"
#include "ctl_down_wide_tok4_tiled.hpp"
#include "ctl_out_pack64_wide.hpp"
#include <optional>
#include "wide_router_f32h.hpp"
#include "wide_attn_win_norm.hpp"
#include "wide_attn_win_short.hpp"
#include "wide_attn_prep.hpp"
#include "mix_pe_nopriv_wide.hpp"
#ifndef INK_NO_FMA
#include "wide_ej_tail.hpp"
#endif
#endif
#include "xmx_moe_fold_opt.hpp"
#include "attn_in_pe_only.hpp"
#include "router_wide_plan.hpp"
#include "xmx_q_down_tail.hpp"
#ifndef INK_WIDE_MULTI
#include "xmx_q6e_compact.hpp"
#include "xmx_q6c_dense.hpp"
#include "xmx_esimd_m28.hpp"
#include "xmx_dense_r2.hpp"
#include "xmx_dense_pipe.hpp"
#include "xmx_nvfp4_scale_pack.hpp"
#include "xmx_nvfp4_scale_pack_ext.hpp"
#include "xmx_nvfp4_slm.hpp"
#include "xmx_q_slm.hpp"
#include "out_q6_m28.hpp"
#include "router_m8_ksplit.hpp"
#include "tp2_moe.hpp"
#include "tp_down_combine.hpp"
#include "tp2_combine_all8.hpp"
#include "nff_split_plan.hpp"
#include "df2_inj_gemv.hpp"
#include "xmx_slm_gu_1bar.hpp"
#include "tp2_down_combine_m28.hpp"
#include "w60c_router_df2_fuse.hpp"
#include "ctl_down_direct_m.hpp"
#include "nvfp4_gate_m1_c1c23.hpp"
#include "nvfp4_gu_m24_slm4k.hpp"
#include "nvfp4_dn_strip_tail.hpp"
#include "attn_prep_win_m18.hpp"
#include "router_m1_prob_fuse.hpp"
#endif
#include "xmx_small3_scale4.hpp"
#include "ffn_tail_reuse_par.hpp"
#include "ffn_tail_fast_m68_wide.hpp"
#include "ctl_out_norm_fused.hpp"
#include "mix_ctl_down_fused.hpp"
#include "attn_win_norm_once.hpp"
#include <cmath>

namespace ink {

struct Engine {
    Device &d;
    const GGUF &g;
    Model m;
    Dumper dump;
    int T;        // most tokens per forward step (ubatch)
    int cap;      // KV capacity in positions
    bool all_logits;
    int n_past = 0;
    std::vector<float> logits; // host copy: vocab floats per returned token
    // the applications this engine runs: a0 .. a1 - 1 of the 48 (one engine: all of them). A split over two engines
    // (tools/ink_pipe.cpp): the first ends at a1 < 48 and has no output; the second starts at a0 > 0 and takes the rows
    // it reads from the first's applications through carry_out() / carry_in(). Every application computes what it
    // computes in one engine, so the logits are the same bits
    int a0 = 0, a1 = 0;
    bool split() const { return a0 > 0 || a1 < m.hp.n_app; }
    // a split in one driver (ink_run INK_SPLIT): the second engine's step() runs the first one's (prev) and takes its
    // rows first, its accept() and reset() the first one's too; the driver uses the second engine only. pull = false:
    // the caller moves the rows itself (feed's pipeline on two cards)
    Engine *prev = nullptr;
    bool pull = true;
    // cache sharing (INK_SHARD=<S>, a chain of two engines; notes/2026-11-26-two-card-1m-plan.md): positions 0 .. S - 1 of
    // every full-context application are also held by the other engine (shard_Kp / shard_Vp there, keys [S][kd], values
    // transposed [kd][S]), which reads those blocks for a writing step's rows and folds them into the attention state
    // (attn_flash_sum to = 1); the owner folds its blocks from S on from that state. The same values: blocks of 128 keys
    // folded in order, the state carried at a boundary of 128-block groups (S a multiple of 16,384), as the chunked fold
    // at long contexts. Only rows at S + rel_extent or later (no bias term on the other engine's keys)
    // Two layouts: moved (INK_SHARD, two engines: no card memory added; positions below S leave the owner, prompt steps
    // need shard_end first) and copies (INK_SHARD_COPY=<s>, any number of engines: each keeps its whole cache, and the
    // n - 1 others hold copies of its slices, partner r of shard_ring positions shard_off[r] .. shard_off[r + 1] - 1,
    // whole 16,384-position groups in position order (src/shard_plan.hpp: uniform or balanced over all the engines); any
    // step can run, a rewind below shard_S only drops them). Partners read their slices at once; the fold goes slice by
    // slice in block order.
    Engine *next = nullptr;
    int shard_S = 0;                 // positions the partners fold (moved: S; copies: shard_off.back())
    std::vector<int> shard_off;      // partner r folds positions shard_off[r] .. shard_off[r + 1] - 1 (shard_ring.size() + 1)
    bool shard_copy = false;
    int shard_n0 = 0;                // n_past when shared
    std::vector<Engine *> shard_ring; // the partners in block order
    std::vector<sycl::half *> shard_Kp, shard_Vp, Kbuf, Vbuf; // (Kbuf / Vbuf: the own buffers; Kc / Vc S positions before)
    size_t shard_vld = 0;                                     // (shard_Vp's row stride)
    std::vector<sycl::half *> shard_cK, shard_cV;             // copies: the buffers for the others' slices, one per full app index
    size_t shard_cvld = 0; int shard_cpos = 0;                // (their value-row stride and positions)
    float *shard_q = nullptr, *shard_sink = nullptr;
    std::vector<float> shard_h; // (rows on their way between two cards)
    Engine *partner() const { return next ? next : prev; }
    std::vector<float> chost; // (the rows on their way, host memory)
    // the physical layers applications lo .. hi - 1 run
    static std::vector<bool> layers_of(const HParams &h, int lo, int hi) {
        std::vector<bool> r(h.n_phys, false);
        for (int il = lo; il < hi; ++il) r[h.phys(il)] = true;
        return r;
    }
    // a tensor the engine for applications lo .. hi - 1 leaves off the card: those of the physical layers it does not
    // run (but their mix query rows: a block's saved mix scores, mix_tab, cover every query of the model), the output
    // matrix when it ends early, the token embedding when it starts late
    static bool unused_tensor(const HParams &h, int lo, int hi, const Tensor &t) {
        if (hi < h.n_app && t.name == "output.weight") return true;
        if (lo > 0 && t.name == "token_embd.weight") return true;
        if (t.name.compare(0, 4, "blk.") != 0 || (lo == 0 && hi == h.n_app)) return false;
        const int ip = std::atoi(t.name.c_str() + 4);
        const auto need = layers_of(h, lo, hi);
        if (ip < 0 || ip >= h.n_phys || need[ip]) return false;
        return t.name.find("_res_query.") == std::string::npos;
    }
    // the lbuf slots applications a .. 47 and the output read from applications 0 .. a - 1: the block bookkeeping of
    // step() replayed (blocks, the prelude's, the previous pass's bank, the current rows)
    static std::vector<int> carry_slots(const HParams &h, int a) {
        std::vector<int> blocks, pre, bank;
        int cur = 0, pcur = -1, blast = -1;
        const int nloop = h.passes > 1 ? h.loop_len() : 0;
        for (int il = 0; il < a; ++il) {
            const int ip = h.phys(il);
            if (nloop > 0 && ip == h.core_start) {
                if ((il - h.core_start) / nloop == 0) { pre = blocks; pcur = cur; }
                else {
                    bank.assign(blocks.begin() + pre.size() + 1, blocks.end());
                    blast = cur;
                    blocks = pre;
                    cur = pcur;
                }
            }
            if (ip % h.res_block == 0) blocks.push_back(cur);
            cur = il + 1;
        }
        std::set<int> s(blocks.begin(), blocks.end());
        s.insert(pre.begin(), pre.end());
        s.insert(bank.begin(), bank.end());
        for (int k : {cur, pcur, blast}) if (k >= 0) s.insert(k);
        return std::vector<int>(s.begin(), s.end());
    }

    // persistent state
    std::vector<sycl::half *> Kc, Vc; // per application [cap][n_kv_head*head_dim]; Vc transposed when vld > 0
    int vld = 0;                      // V cache [n_kv_head*head_dim][vld] (INK_VT=0: [cap][n_kv_head*head_dim])
    static constexpr int PVB_RING_MIN = 128;
    int ring_w = 0;                   // windowed applications' ring size (positions)
    std::vector<int> kvl, kmask;      // per application: V cache stride, cache slot mask
    float *conv = nullptr;            // two copies (previous call, this call) of [n_app][6656*3], channel-major
    int conv_n = 0;                   // floats per application
    int cpar = 0;                     // which copy holds the state of the previous call
    // several sequences on one card (INK_SEQS, at most SB_MAX): the members above (Kc, Vc, conv, cpar) with n_past,
    // last_tok, samp and samp_seed are the bound sequence's; seqs[s] holds sequence s's while another is bound (bind()).
    // step_rows() runs one token of each of several sequences in one step (notes in README: several conversations)
    struct SeqState {
        std::vector<sycl::half *> Kc, Vc;
        float *conv = nullptr;
        int cpar = 0, n_past = 0;
        int32_t last_tok = -1;
        ops::SampleArgs samp;
        uint64_t samp_seed = 0;
    };
    std::vector<SeqState> seqs;
    int bound = 0;
    fz::SeqRow *mrow_dev = nullptr;   // step_rows: [n_app][rows] on the card
    std::vector<fz::SeqRow> mrow_host;
    bool mrows = false;               // the step's rows are of different sequences (mrow_host / mrow_dev)
#ifdef INK_WIDE_MULTI
    multi::WideConfig wide_cfg;
    bool split_pipe_completion_failed = false;
    uint64_t split_pipe_submissions = 0; // submissions in the current/most recent run; zero identifies pure preflight failure
    bool ring9_active = false;
    std::vector<char> ring9;          // one flag per application; full-attention applications stay false
    sycl::half *stK = nullptr, *stV = nullptr; // one shared 2,048-position staging pair
#endif
    bool mr_batch = !std::getenv("INK_MR_BATCH") || std::atoi(std::getenv("INK_MR_BATCH")); // their attention in one launch
#ifdef INK_WIDE_MULTI
    // Actual full-attention groups launched by the current step_rows, recorded at its first full-attention layer.
    std::vector<int> multi_attn_groups;
    int multi_attn_layer = -1;
    void multi_note_attn(int il, int rows) {
        if (multi_attn_layer < 0) multi_attn_layer = il;
        if (multi_attn_layer == il) multi_attn_groups.push_back(rows);
    }
#endif
    // per-step buffers
    int32_t *ids = nullptr;
    std::vector<float *> lbuf;        // lbuf[0] = normed embedding, lbuf[il+1] = l_out of application il
    float *mixb = nullptr, *inp[3] = {}, *msg[4] = {}, *mm2[2] = {};
    float *Q = nullptr, *Kr = nullptr, *Vr = nullptr, *Kx = nullptr, *Vx = nullptr, *dynK = nullptr, *dynV = nullptr;
    float *R = nullptr, *Rc = nullptr, *sinks = nullptr, *tab = nullptr, *P = nullptr, *att = nullptr, *gate = nullptr;
    float *ob = nullptr, *attn_out = nullptr, *ffn_inp = nullptr, *fx = nullptr, *ctl_h = nullptr, *ctl_z = nullptr;
    float *ctl_g = nullptr, *ctl_f = nullptr, *ctl_y = nullptr, *rlog = nullptr, *wts = nullptr;
    float *hb = nullptr, *yk = nullptr, *moe = nullptr, *ffn_out = nullptr, *tau = nullptr, *fin = nullptr, *lg = nullptr;
    int32_t *eids = nullptr;
    int ldp = 0;
    size_t p_floats = 0; // P's size (the score rows, or attn_win_tile's slices if more)
#ifdef INK_WIDE_MULTI
    size_t p_alloc_floats = 0; // the whole P allocation, including the dense/expert aliases
    size_t xd_alloc_floats = 0;
    size_t lg_alloc_floats = 0;
#endif
    int prow = 0; // score rows (tokens) P holds; a step's attention runs in chunks of prow tokens
    float *mix_inv = nullptr, *mix_sc = nullptr;
    // the loop mixes of a whole pass at its start (their states are fixed for the pass): INK_LOOP_PRE=0 one per layer
    bool loop_pre = true;
    // steps of up to this many tokens compute the pass's loop mixes in two launches (writing steps and checks: fewer
    // launches); longer steps mix per layer into mm2 (the same values), so lmix_out holds 48 x lp_tok tokens, not 48 x T
    // (216 MiB at 512-token steps; INK_LOOP_PRE_TOK)
    int lp_tok = 16;
    // longer steps: the pass's loop mix scores still in one launch at its start (mix_scores_many: the bank is read once
    // for all 48 queries instead of once per layer call; the same scores), each layer's outputs from them
    // (ops::mix_out with the table's stride); INK_LOOP_SC=0: mix() per layer call (before)
    bool loop_sc = true;
    int loop_nq = 0;
    float *lmix_inv = nullptr, *lmix_sc = nullptr, *lmix_out = nullptr;
    size_t lmix_inv_floats = 0, lmix_sc_floats = 0, lmix_out_floats = 0;
    // one-token steps: the three attention controls of a layer in three launches instead of nine (INK_CTL_BATCH=0)
    bool ctl_batch = true;
    // INK_CTL_REUSE: the three-module ctl_norm_tiles -> dense_t -> ctl_out_r64 chain keeps cur's first half for mods 1,2
    bool ctl_reuse_on = live_env_flag("INK_CTL_REUSE", true);
    bool route_sg = true;
    bool route_group = live_env_flag("INK_ROUTE_GROUP", true); // 2-8 tokens: route + metadata in one work-group
    bool moe_split_once = live_env_flag("INK_MOE_SPLIT_ONCE", true); // prompt tiles: split each token once, scatter via sloc
    bool ffn_reuse = live_env_flag("INK_FFN_REUSE", true); // same-sequence 2-8-token tails: each combine once via SLM
    // INK_DOWN_TAIL: one-token NVFP4 steps run the XFull down product and the whole plain ffn_tail in one launch
    // (xmx_moe_down_tail.hpp dt::down_tail<1, 0>: the same words; INK_DOWN_TAIL=0 off, strict 0/1)
    bool down_tail_on = live_env_flag("INK_DOWN_TAIL", true);
    // INK_NVFP4_PPAIR: one-token NVFP4 moe_gate_up & moe_down_tail use packed-pair UE4M3 decode + direct DPAS builtin
    // + ALD=1 sub-group block read (xmx_nvfp4_dec.hpp nvd::gate_up/down_tail<1, BI, 1>; INK_NVFP4_PPAIR=0 off, strict 0/1)
    bool nvfp4_ppair_on = live_env_flag("INK_NVFP4_PPAIR", true);
    // INK_ATTN_SHORT: single-sequence windowed decode/DSpark steps whose rows have <= 512 keys run WG=512 short geometry
    // (attn_win_short.hpp fz::attn_win_fused_short<512, CS>, 2 WGs/Xe-core; INK_ATTN_SHORT=0 off, strict 0/1)
    bool attn_short_on = live_env_flag("INK_ATTN_SHORT", true);
    // INK_S3P: 2..8-token NVFP4 DSpark/multi-seq steps use PPAIR + direct SG16 DPAS builtins with hybrid A-loads (ABR=0x3:
    // block reads for M=1,2, 2D joint_matrix_load for M=4,8; xmx_small3_ppair.hpp s3p::small3p; strict 0/1)
    bool s3p_on = live_env_flag("INK_S3P", true);
    // INK_ROUTE_OPT: standalone 128-expert K=8 moe_route uses lane-sorted queue + parallel stores (moe_route_opt.hpp; strict 0/1)
    bool route_opt_on = live_env_flag("INK_ROUTE_OPT", true);
    // INK_XQ_DIRECT: one-token layers 20-23 XQ experts pass packed 8-word B directly into dpas1 with pipelined us4 A reads
    // (xmx_q_direct.hpp xqd::full1<MODE, 5>; strict 0/1)
    bool xq_direct_on = live_env_flag("INK_XQ_DIRECT", true);
    // Win #31 (R15+R16) strict 0/1 single-card levers (all default 1, 0 extra VRAM, 0 new spills):
    // INK_PROD2_PPAIR: prompt NVFP4 super-tiles use packed-pair UE4M3 decode (xmx_prod2_ppair.hpp pp2::PROD)
    bool prod2_ppair_on = live_env_flag("INK_PROD2_PPAIR", true);
    // INK_ROUTE_GRP_OPT: 2..8-token 128-expert K=8 fused route+group uses lane-sorted + SLM mask (moe_route_group_opt.hpp)
    bool route_grp_opt_on = live_env_flag("INK_ROUTE_GRP_OPT", true);
    // INK_MIX_LIVE: live depth-mix specialization NS=2..5 (mix_live_opt.hpp mlo::MIX_NS_RMS)
    bool mix_live_on = live_env_flag("INK_MIX_LIVE", true);
    // Win #56C strict 0/1 lever (default 1, 0 B priv / 0 B spill across 16 kernels, 0-ULP bit-exact):
    // INK_MIX_NOPRIV: zero-private-stack MixLiveNoPrivK replacing 7,680 B private MixLiveK
    bool mix_nopriv_on = live_env_flag("INK_MIX_NOPRIV", true);
    // Win #58C strict 0/1 levers (default 1, 0 B priv / 0 B spill across 11 live kernels, 0-ULP bit-exact):
    // INK_MIX_SAVE_NOPRIV: zero-private-stack save-bearing mix kernels replacing 10,496 B private fz::mix_fused_v<9>
    // INK_MIX_DUP_SAVE_SKIP: suppress duplicate prelude_cur table saves (apps 18 & 30) when already saved unmodified in same step
    bool mix_save_nopriv_on = live_env_flag("INK_MIX_SAVE_NOPRIV", true);
    bool mix_dup_save_skip_on = live_env_flag("INK_MIX_DUP_SAVE_SKIP", true);
    // Win #58D strict 0/1 lever (default 1, 0 B priv / 0 B spill across ApoDcNoPrivK & ApoRtNoPrivK<8,true>, 0-ULP bit-exact):
    // INK_APO_NOPRIV: zero-private-stack scalarized attn_prep replacing 256 B private ApoDcK / ApoRtK<8, false>
    bool apo_nopriv_on = live_env_flag("INK_APO_NOPRIV", true);
    // Win #59G strict 0/1 lever (default 1, 0 B priv / 0 B spill across Scores/Out4/OutAll, 0-ULP bit-exact; standard + wide):
    // INK_LOOP_MIX_NOPRIV: zero-private-stack LoopMixScoresNoPrivK / LoopMixOutAllNoPrivK (M>=4) / LoopMixOut4NoPrivK
    bool loop_mix_nopriv_on = live_env_flag("INK_LOOP_MIX_NOPRIV", true);
    // Win #57D strict 0/1 lever (default 1, 0 B priv / 0 B spill across 2 kernels, 0-ULP bit-exact):
    // INK_RMS3_NOPRIV: zero-private-stack RmsNorm3NoPrivK replacing 8,960 B private fz::rms_norm_multi on 3-job rms_norm3
    bool rms3_nopriv_on = live_env_flag("INK_RMS3_NOPRIV", true);
    // INK_CTL64_PACK: coalesced rank-64 K_F32H control output (ctl_out_pack64.hpp CTL64_PACK16; packed in-place in 2nd half)
    bool ctl64_pack_on = live_env_flag("INK_CTL64_PACK", true);
    // INK_CTL_DOWN_FUSED: fused 1-row ctl_norm + K_F32H loop_down (-48 launches/step; ctl_down_fused.hpp attn RWG=8, mlp RWG=2)
    bool ctl_down_fused_on = live_env_flag("INK_CTL_DOWN_FUSED", true);
    // Win #32 (R17) strict 0/1 single-card levers (all default 1, 0 extra VRAM, 0 new spills):
    // INK_CTL_DOWN_M: fused multi-row (M=2..8) ctl_norm + K_F32H loop_down (-48 launches/check; TOK1 attn RWG=8, mlp RWG=4)
    bool ctl_down_m_on = live_env_flag("INK_CTL_DOWN_M", true);
    // INK_MOE_FOLD_OPT: live-slot-parallel NVFP4 gate/up fold (xmx_moe_fold_opt.hpp ROW_C2, 0 SLM, 0 barriers)
    bool moe_fold_opt_on = live_env_flag("INK_MOE_FOLD_OPT", true);
    // INK_ATTN_IN_PE: PE-only multi-row (M=2..8) attention-input norms suppressing dead y/yl stores (-47 xe_split/check)
    bool attn_in_pe_on = live_env_flag("INK_ATTN_IN_PE", true);
    // INK_ROUTER_WIDE: single-pass certified K_F32H router GEMV at M=5..7 (router_wide_plan.hpp MR_IL, 0 new kernels)
    bool router_wide_on = live_env_flag("INK_ROUTER_WIDE", true);
    // INK_XQ_DOWN_TAIL: fused 1-token layers 20-23 XQ (Q5_0/IQ4_NL) moe_down + ffn_tail (-4 launches/plain step)
    bool xq_down_tail_on = live_env_flag("INK_XQ_DOWN_TAIL", true);
    // Win #34 (R18) strict 0/1 single-card levers (all default 1, 0 new spills):
    // INK_Q6C: compact Q6C 3,360 B/tile layout for the 18 Q6_K attention matrices (-33.33 MB VRAM; single-card only)
    bool q6c_on = live_env_flag("INK_Q6C", true);
    // INK_S3P_SCALE4: aligned 32-bit 4-scale-per-word fetch in narrow NVFP4 MoE M=2..8 (xmx_small3_scale4.hpp)
    bool s3p_scale4_on = live_env_flag("INK_S3P_SCALE4", true);
    // INK_FFN_TAIL_PAR: slot-parallel NVFP4 YSeg ffn_tail for M=2..5 (ffn_tail_reuse_par.hpp WG4_2BAR)
    bool ffn_tail_par_on = live_env_flag("INK_FFN_TAIL_PAR", true);
    // INK_ATTN_WIN_NORM: in-place probability normalization once before P.V in saturated >512-key SWA (attn_win_norm_once.hpp LONG_NORM)
    bool attn_win_norm_on = live_env_flag("INK_ATTN_WIN_NORM", true);
    // Win #52C strict 0/1 lever (default 1, 0 new kernels, 0-ULP bit-exact):
    // INK_FXLS_SKIP_XMX: skip dead scattered fxls lane-order stores on XMX MoE layers (NVFP4P / K_XQ) for M=2..8
    bool fxls_skip_xmx = live_env_flag("INK_FXLS_SKIP_XMX", true);
    // Win #59E strict 0/1 lever (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_WIDE_SOFTCAP_ARGMAX: fuse in-place softcap + greedy argmax pass 1+2 for full-vocab nl >= 8 (wide c=8..32 & 1xB70 M=8)
    bool wide_softcap_argmax_on = live_env_flag("INK_WIDE_SOFTCAP_ARGMAX", true);
    // Win #60D-3a/3b & #60E strict 0/1 levers (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact; standard + wide):
    // INK_FFN_TAIL_FAST: FfnTailWideNoSlmK<8> (wide W>=9 flat yk) & FfnTailReuseFastK (1x DF2 M=4..8)
    // INK_CTL_OUT_NORM: fused CtlOut + RMSNorm [+ PE split] (wide Attn TOK2/TOK4 & FFN TOK1; DF2 Attn M=8 TOK1)
    bool ffn_tail_fast_on = live_env_flag("INK_FFN_TAIL_FAST", true);
    bool ctl_out_norm_on = live_env_flag("INK_CTL_OUT_NORM", true);
    // Win #61D-1a strict 0/1 lever (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact; standard + wide):
    // INK_MIX_CTL_DOWN: fused mix + ctl_down (M=1 Attn NM=3 SPLIT_8 non-save; M=1 FFN NM=1 SPLIT_2;
    //                   M=2..8 FFN NM=1 SPLIT_4; Wide W=9..32 FFN NM=1 DIRECT_16 TOK1)
    bool mix_ctl_down_on = live_env_flag("INK_MIX_CTL_DOWN", true);
    int wsam_ids_ready_n = 0;
    const int32_t *wsam_ids_out = nullptr;
    const float *wsam_ids_lg = nullptr;
    size_t wsam_ids_ld = 0;
    void wsam_reset_ready() noexcept { wsam_ids_ready_n = 0; wsam_ids_out = nullptr; wsam_ids_lg = nullptr; wsam_ids_ld = 0; }
    std::set<const uint8_t *> ctl64_packed;                              // slots already repacked in-place
    std::set<std::pair<const uint8_t *, const uint8_t *>> ctl64_pairs;   // validated disjoint (ga.p, fo.p) pairs eligible for PACK16
    std::vector<rgo::BufCaps> rgo_caps;     // precomputed Device allocation capacities per physical layer for moe_route_group_opt
    // Win #32/#34/#35 verified device-owned extents (flat per-layer / W::w_bytes / sorted d.owned spans; 0 hot-loop hash/linear scans):
    size_t xS_floats = 0, xHp_u16 = 0, grp_tiles_cap = 0, grp_slots_cap = 0, xdPe_u16 = 0;
    std::vector<uint64_t> mix_qall_host;
    std::vector<size_t> mix_qall_ext;
    std::vector<size_t> mfo_escale_floats;
    std::vector<size_t> xq_down_s_floats, xq_conv_w_floats;
    std::vector<size_t> aip_attn_q_floats, aip_attn_norm_floats, aip_q_norm_floats, aip_k_norm_floats, aip_v_norm_floats;
    std::vector<size_t> ffn_norm_floats, ffn_q_floats;
    size_t mixb_floats = 0;
    size_t xP_u16 = 0, xnp_u16 = 0, xnh_u16 = 0, xst_cap = 0, yk_floats = 0;
    size_t eids_cap = 0, wts_cap = 0, cst_floats = 0, conv_slot_floats = 0, act_e_bytes = 0;
    size_t tab_floats = 0, q_floats = 0, sinks_floats = 0, gate_floats = 0, att_floats = 0;
#ifdef INK_WIDE_MULTI
    // Win #37 (R19) strict 0/1 wide lever: single-launch fused wide-MoE route + group + chunk plan (moe_route_plan_wide.hpp)
    bool route_plan_wide_on = live_env_flag("INK_ROUTE_PLAN_WIDE", true);
    // Win #60B-1b & #60B-2a strict 0/1 wide levers (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_WIDE_FLASH_DEC_SAME: flip Wide full-attention attn_flash_dec from <3,1,0> to <3,1,1> (exp computed once in SLM)
    // INK_WIDE_DENSE_R2: 2-row-block activation-reuse XWideEJR2<2,{1,2},9> on Wide w:attn_in_xe (cols=2304)
    bool wide_flash_dec_same_on = live_env_flag("INK_WIDE_FLASH_DEC_SAME", true);
    bool wide_dense_r2_on = live_env_flag("INK_WIDE_DENSE_R2", true);
    // Win #61B, #61D-1b, #61D-2b strict 0/1 wide levers (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_WIDE_ATTN_SHORT: dynamic WGT={128,256,512,1024} fused prep+SWA attn (+ B2-PE direct xdPw) & unfused WGT<=256
    // INK_WIDE_MIX_PE: RmsPeNoPrivK + MixPeNoPrivK<2..5,false/true> directly into xdPw on Wide W=9..32 (-24 xw_split/step)
    // INK_CTL_DOWN_WIDE_TOK4: CtlDownWideTok4TiledK<16,3,false> for Wide NM=3 ctl_down_fused3_w at W>=12
    bool wide_attn_short_on = live_env_flag("INK_WIDE_ATTN_SHORT", true);
    bool wide_mix_pe_on = live_env_flag("INK_WIDE_MIX_PE", true);
    bool ctl_down_wide_tok4_on = live_env_flag("INK_CTL_DOWN_WIDE_TOK4", true);
    // Win #62B-1b, #62B-2a, #62B-3 strict 0/1 wide levers (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_WIDE_WO_NT4: XWideWoTailK<4,1> (WG=12, grf_size<128>) for MP=32 wide w:attn_output + attn_tail
    // INK_WIDE_XQ_DIRECT: XSmallQWideD direct-B BF16-DPAS for Wide L20-23 XQ MoE gate|up & down
    // INK_WIDE_ATTN_PF: K-only L3 entry prefetch for WideAttnWinShortK (WGT=128 W<=24, WGT=256 W<=32)
    bool wide_wo_nt4_on = live_env_flag("INK_WIDE_WO_NT4", true);
    bool wide_xq_direct_on = live_env_flag("INK_WIDE_XQ_DIRECT", true);
    bool wide_attn_pf_on = live_env_flag("INK_WIDE_ATTN_PF", true);
    mrpw::BufBytes mrpw_base_caps{};
    std::vector<size_t> mrpw_bias_bytes;
    // Win #42 verified device-owned extents for wide_router_f32h & wide_ej_tail (0 per-step scans, 0 extra VRAM)
    size_t fx_floats = 0, rlog_floats = 0, xdPw_u16 = 0, mrow_dev_count = 0;
    // Round 24-B verified device-owned extents for wide_attn_win_norm & wide_attn_prep (0 per-step scans, 0 extra VRAM)
    size_t rc_floats = 0, tau_all_floats = 0;
    std::vector<size_t> awp_k_halves, awp_v_halves;
#ifndef INK_NO_FMA
    std::vector<size_t> xwt_wo_bytes, xwt_conv_w_floats;
#endif
#endif
#ifndef INK_WIDE_MULTI
    // Win #35 (R18) strict 0/1 single-card lever (default 1, 0 new spills; auto-skips if VRAM headroom < 2.5 GiB):
    // INK_NVSP: certified in-place SEP_PACK NVFP4 residual scale packing + load-time pre-unpacked RAW8 prompt sidecar
    bool nvsp_on = live_env_flag("INK_NVSP", true);
    // Win #58A strict 0/1 lever (default 1, 0 new kernels, 0-ULP bit-exact):
    // INK_NVFP4_PARTIAL_PACK: visit-prioritized partial NVFP4 scale-pack admission (3x core -> prelude -> postlude)
    bool nvsp_partial_on = live_env_flag("INK_NVFP4_PARTIAL_PACK", true);
    // Win #59J strict 0/1 lever (default 1, 0 new kernels, 0 new spills, 0-ULP bit-exact):
    // INK_NVFP4_SCRATCH_PACK: 2-tier hybrid NVFP4 scale packing — packs remaining non-sidecar layers in-place (0 B
    // extra weight VRAM) backed by one shared 40.5 MiB RAW8 prompt scratch (nvsp::launch_prod2_via_scratch)
    bool nvsp_scratch_on = live_env_flag("INK_NVFP4_SCRATCH_PACK", true);
    // Win #50A strict 0/1 lever (default 1, 0 new spills, 0-ULP bit-exact):
    // INK_XSMALL3_SLM: WG-flipped parallel-K SLM-folded NVFP4 MoE (GU nseg=9 direct Hp, DN nseg=5 direct flat yk)
    bool xsmall3_slm_on = live_env_flag("INK_XSMALL3_SLM", true);
    // Win #52B strict 0/1 lever (default 1, 0 B private / 0 B spill, 0-ULP bit-exact):
    // INK_XSMALL_Q_SLM: direct-decode parallel-K SLM-folded L20-23 XQ MoE (GU M=2..7 or TP, DN M=2..8 all)
    bool xsmall_q_slm_on = live_env_flag("INK_XSMALL_Q_SLM", true);
    // Win #39 (R21-B) strict 0/1 single-card lever (default 1, 0 new spills):
    // INK_XDM28: 1-block rolled streaming + parallel-row SLM fold + MR=8 fused EjTail for M=2..8 ESIMD dense & WO
    bool xdm28_on = live_env_flag("INK_XDM28", true);
    // Win #50B-v2 + #55A strict 0/1 lever (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_XWO_G2: G2 K-group-folding ESIMD WO (M=1 cols>=1536, M=2..8 cols=3072) & TP=2/TP=4 M=6..8 w:attn_in_xe
    bool xwo_g2_on = live_env_flag("INK_XWO_G2", true);
    // Win #53D strict 0/1 lever (default 1, 0 spills, 0-ULP bit-exact):
    // INK_XDENSE_PIPE: XWoPipe (WO_G1_COAL_TAIL: M=1 cols<=1536, M=2..8 cols<=1536 or ntok>=4 TAIL / ntok>=8)
    //                  & XInPipeM1 (M=1 w:attn_in_xe: IN_G3_BALANCED total_rows>=3072, IN_G1_PIPE total_rows<3072)
    bool xdense_pipe_on = live_env_flag("INK_XDENSE_PIPE", true);
    // Win #51B + Win #52A strict 0/1 lever (default 1, 0 new spills, 0-ULP bit-exact):
    // INK_OUT_Q6: streaming K_Q6_KP w:output kernel for M=2..8 (R2_STREAM M=2..7, R4_STREAM_256 M=8; 1xB70, TP=2, TP=4)
    bool out_q6_on = live_env_flag("INK_OUT_Q6", true);
    // Win #51D strict 0/1 lever (default 1, 0 new spills, 0-ULP bit-exact):
    // INK_ROUTER_KS5: 5-way K-split grf_size<128> certified K_F32H router GEMV for M=2..7
    bool router_ks5_on = live_env_flag("INK_ROUTER_KS5", true);
    // Win #55B strict 0/1 lever (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_TP_DOWN_COMBINE: fused M=1 moe_down + tp2_combine across all 48 apps (44 NVFP4 + 3 Q5_0 + 1 IQ4_NL) on TP=2/TP=4
    bool tp_down_combine_on = live_env_flag("INK_TP_DOWN_COMBINE", true);
    // Win #57A strict 0/1 lever (default 1, 0 B priv / 0 B spill across 5 SG_BCAST kernels, 0-ULP bit-exact):
    // INK_TP_COMBINE_ALL8: barrier-free, SLM-free all-8-slot TP local combine on n_ff-split TP=2/TP=4 (e_lo==0 && e_hi==128)
    bool tp_combine_all8_on = live_env_flag("INK_TP_COMBINE_ALL8", true);
    // Win #56A strict 0/1 lever (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_DF2_INJ_GEMV: register-only Q8_0P R2_IL4_G128 GEMV for M=4..8 replacing 1,024 B private GemvMR<Q8_0P,2,8>
    bool df2_inj_gemv_on = live_env_flag("INK_DF2_INJ_GEMV", true);
    // Win #56B strict 0/1 lever (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_SLM_GU_1BAR: 1-barrier dual-branch SLM NVFP4 gate|up for scnt<=4 (same 4,608 B SLM)
    bool slm_gu_1bar_on = live_env_flag("INK_SLM_GU_1BAR", true);
    // Win #60A, #60C-1, #60D-1 strict 0/1 levers (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_TP2_DOWN_COMB_M23: fused FULLK_32 NVFP4 moe_down + tp2_combine for n_ff-split TP M=2..3
    // INK_ROUTER_PROB_FUSE: parallel sigmoid+bias fused into RouterKSplitProbK<2..7>/RouterMR4ProbK(M=8) + RouteGroupPreProbK
    // INK_CTL_DOWN_DIRECT: 2-barrier direct-row CtlDownFusedMDirectK<16,3> for ctl_down_fused3 at M=5..8
    bool tp2_down_comb_m23_on = live_env_flag("INK_TP2_DOWN_COMB_M23", true);
    bool router_prob_fuse_on = live_env_flag("INK_ROUTER_PROB_FUSE", true);
    bool ctl_down_direct_on = live_env_flag("INK_CTL_DOWN_DIRECT", true);
    // Win #61A-3 & #61A-4 strict 0/1 levers (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_NVGU_M1_K9: XGateM1K9PairedK (K9_9SG, 9 SG16s/WG) for M=1 NVFP4 SEP_PACK moe_gate_up across all widths
    // INK_NVGU_M24_SMALL: XGuM24K9PairedSmallK<4> (K9_9SG_M24, 1-bar M<=4) for M=2..4 NVFP4 SEP_PACK moe_gate_up
    bool nvgu_m1_k9_on = live_env_flag("INK_NVGU_M1_K9", true);
    bool nvgu_m24_small_on = live_env_flag("INK_NVGU_M24_SMALL", true);
    // Win #62A-1, #62C-1, #62C-4 strict 0/1 levers (default 1, 0 B priv / 0 B spill, 0-ULP bit-exact):
    // INK_NVDN_STRIP_TAIL: XSmall3SlmDnStripTail<1,{0,4},2> for M=5..8 TP=4 NVFP4 SEP_PACK moe_down (nff in {256,320})
    // INK_ATTN_PREP_WIN_M18: fused single-seq SWA AttnPrepWinM18K at 1-wave sweet spot (nk>512 M=1..4; 448<=nk<=512 M in {2,4,6,8})
    // INK_ROUTER_M1_PROB_FUSE: parallel M=1 sigmoid+bias fused RouterM1ProbK + RouteM1PreProbK (1x & n_ff-split TP)
    bool nvdn_strip_tail_on = live_env_flag("INK_NVDN_STRIP_TAIL", true);
    bool attn_prep_win_m18_on = live_env_flag("INK_ATTN_PREP_WIN_M18", true);
    bool router_m1_prob_fuse_on = live_env_flag("INK_ROUTER_M1_PROB_FUSE", true);
    float *rprob = nullptr, *rscore = nullptr;
    size_t rprob_floats = 0, rscore_floats = 0;
    size_t xdP_bytes = 0, ob_bytes = 0, xqX_floats = 0;
    size_t nonwide_fx_floats = 0, nonwide_fxl_floats = 0, nonwide_finl_floats = 0, nonwide_lg_floats = 0;
    std::vector<size_t> wo_conv_w_floats;
    std::vector<nvsp::CertView> nvsp_view_gu, nvsp_view_dn;
    std::vector<uint32_t *> nvsp_raw8_gu, nvsp_raw8_dn;
    std::vector<size_t> nvsp_raw8_gu_u32, nvsp_raw8_dn_u32;
    uint32_t *nvsp_scratch = nullptr;
    size_t nvsp_scratch_u32 = 0, grp_ecount_cap = 0;
#endif
    size_t xe_y_bytes[8] = {};
    std::vector<size_t> swa_k_halves, swa_v_halves;
    std::vector<size_t> awp_q_clip_f, awp_k_conv_f, awp_v_conv_f, awp_rel_clip_f, awp_rel_bias_f;
    std::vector<size_t> gu_w_bytes, dn_w_bytes;
    // steps of at least att_tile tokens: attention scores and P.V as register tiles (attn_tiles.hpp, the bias computed
    // in place); INK_ATT_TILE (0 = never)
    int att_tile = 16;
    // writing steps: attn_scores_g + attn_softmax_sum + attn_pv_ti (INK_DEC_ATTN, default on); wmax: per row
    // (16 tokens x heads) the sub-group maxima of the scores, nsgmax per row; pinv: per row 1 / softmax total
    bool dec_attn = true;
    float *wmax = nullptr, *pinv = nullptr;
    float *pmaxb = nullptr; // per row the softmax maximum (prompt tiles with pv_exp)
    float *pvpart = nullptr; // attn_pv_bo_part's block sums: pv_rows tokens x heads x (cap / PVB + 2) blocks x head_dim
    // prompt chunks past 32K keys: the block-split P.V tiles take up to 64 score rows per launch (INK_PV_ROWS; 16 = one
    // launch per 16 rows as before). Each row's block sums do not depend on the other rows: the same values.
    int pv_rows = 16;
    int nsgmax = 0;
    // baseline v4 (2026-11-24): attention of the layers without a window in blocks of PVB keys with a running maximum
    // (attn_flash.hpp; INK_FLASH=0 = baseline v3's softmax over the whole row). Steps of at least flash_min tokens
    // (INK_FLASH_MIN) in one launch that keeps the scores in local memory; else attn_flash_dec (each block's scores in
    // local memory, its maximum and sum in pml) and attn_flash_sum. Every path gives the same values. With both on, only
    // the windowed layers use P, whose rows start at each row's window: P rows are the window wide, not the context
    bool q5k_tiles = !std::getenv("INK_Q5K_TILES") || std::atoi(std::getenv("INK_Q5K_TILES")) != 0;
    bool flash = true;
    bool flash_dec = true; // INK_FLASH_DEC=0: steps below flash_min keep scores in P (attn_scores_* + attn_flash_part)
    bool flash_lean = true; // INK_FLASH_LEAN=0: the prompt kernel without constant Q offsets, local block loads, rows' maxima
    // the last application's prompt tiles: only the query tiles the output needs (app47_live_q0; INK_ATT_LIVE=0 off)
    bool att_live = live_env_flag("INK_ATT_LIVE", true);
    // App 47's Q / R / sink / gate products and prep follow that same suffix. Both kill switches are strict 0/1;
    // INK_NO_PRUNE=1 also disables the incumbent downstream suffix pruning. Splits and multi-sequence configurations
    // fail closed even when their current step happens to contain one sequence.
    bool no_prune = live_env_flag("INK_NO_PRUNE", false);
    bool app47_qprune_on = live_env_flag("INK_APP47_QPRUNE", true);
    // App 47's live suffix of at most eight rows (the same lq0): block parts + fold instead of attn_flash_tile
    // (strict planner app47_flash_dec_blocks; INK_APP47_FLASH_DEC=0 off, strict 0/1)
    bool app47_flash_dec = live_env_flag("INK_APP47_FLASH_DEC", true);
    // the windowed writing steps' attention (attn_win_fused): sub-groups of 16 keys all past the row's position leave
    // out the score products, whose scores the mask replaces anyway (INK_WIN_SKIP_SG=0 off)
    bool win_skip_sg = live_env_flag("INK_WIN_SKIP_SG", true);
    // attn_prep's relative-bias table: only the distances the step's keys take (bias_live_dist; INK_BIAS_LIVE=0: all)
    bool bias_live = live_env_flag("INK_BIAS_LIVE", true);
    // INK_PREP_OPT: dump-off Kx/Vx stores are suppressed in attn_prep / attn_prep_sg
    bool prep_opt = live_env_flag("INK_PREP_OPT", true);
    // INK_PREP_DC: steps of 2..SB_MAX tokens with a relative-bias table (DSpark checks, small multi-sequence steps) run
    // attn_prep_opt.hpp's arm A (8 table segments per R work-group: one clip, one wg_sum per row) instead of fz::attn_prep,
    // the same words; one-token steps and >= 9 rows keep their incumbent prep (INK_PREP_DC=0 off, strict 0/1)
    bool prep_dc_on = live_env_flag("INK_PREP_DC", true);
#ifndef INK_WIDE_MULTI
    // Win #53B-bonus INK_PREP_RT_LONG=1 (default on, strict 0/1): non-wide M=6..8 long-context (nch >= 5, live bias
    // distance > 512) with nkvh >= 8 runs ApoRtK<8, false> (qkv_wg + tiled bias_tile<8>, S=2, bias_first=true, 0-ULP).
    bool prep_rt_long_on = live_env_flag("INK_PREP_RT_LONG", true);
#endif
    int dec_rows = 16;     // rows per attn_flash_dec launch, i.e. per read of the keys and values
    int dec_mem = 16;      // rows of the whole context the parts buffer holds (more rows go through it in chunks)
    size_t dec_cap = 0;    // the parts buffer's (row, block) entries per head
    float *fst = nullptr;  // the fold's state between chunks (dec_rows x heads x (head_dim + 2))
    int flash_min = 128;
    float *pml = nullptr;
    int pv_u = 64;             // attention P*V keys per batch (INK_PV_U: 16 = attn_pv_gate2, 32, 64, 128)
    // decode copies (gemv2.hpp dec_kind) of the expert weights in formats without a planar layout (layers 20-23), used
    // below the tile threshold: INK_DEC=0 reads the file layout
    std::vector<WView> gu_dec, dn_dec;      // expert routing with one sub-group per token (INK_ROUTE_SG=0: one work-group)
    float *ctl_h3 = nullptr, *ctl_z3 = nullptr;
    float *tau_all = nullptr;  // log-scaled position factor of every position
    int32_t *next_id = nullptr;
    MoeGroups grp;             // slots grouped by expert (steps of several tokens)
    float *Xt = nullptr, *Ht = nullptr; // transposed tiles of the token-parallel expert kernels (moe_group.hpp)
    // INK_XMX (default on; 0 = off): the NVFP4 layers' experts on the matrix engines with exact products for every step size (xmx_moe.hpp,
    // README "Matrix engines with exact products"): inputs in parts (xP), activations in parts (xHp, Xt / Ht share
    // their memory), segment sums of steps of 1-8 tokens (xS), super-tiles (xst), the one-token tiles (x1)
    bool xmx = true;
    uint16_t *xP = nullptr, *xHp = nullptr;
    float *xS = nullptr;
    size_t xpp = 0, xhpp = 0; // part strides of xP / xHp for steps of 1-8 tokens (rows by sorted position + 8)
    // prompt steps' expert products in passes of up to xch tokens (default T; INK_XMX_CHUNK=<tokens>): a row's products do
    // not depend on the other rows of its tile, so the same bits (passes of 256 in steps of 512: 1,095 -> 888 tok/s)
    int xch = 0;
    size_t xnp = 0, xnh = 0; // xP / xHp sizes (uint16 values); both live in P's memory (see the P allocation)
#ifdef INK_WIDE_MULTI
    xw::Wide wide_moe; // P, Hp, S and plan all carved from P once, for unpruned NVFP4 steps of 9-32 rows
    xqw::WideQ wide_xq; // compact P, Hp and plan for unpruned XQ steps; xqX / xqXG stay disjoint after the carve
#endif
    xm::Super xst;
    MoeGroups x1;
    int tile_bound = 0;
    int tile_min = 128;        // steps of at least this many tokens use the token-parallel kernels (INK_TILE_MIN)
    float *Xd = nullptr;       // transposed tiles of the dense token-parallel kernels (tok_tiles.hpp)
    // INK_XD_KEEP (default 1): products of one input in a row gather it into Xd once (the attention inputs of a prompt
    // step: 8 products of 3 inputs, or of 1 in the windowed layers); xd_src is the input Xd holds while xd_keep is set
    // Q6_KU prompt copies of the dense Q6_K matrices (not the output layer), read only by the prompt tiles: the codes
    // as bytes and the 16-value scales as floats, so a lane decodes them like Q8_0 (INK_Q6KU=0 off; none past
    // INK_Q6KU_CAP positions, default 500,000: ~97 MB)
    std::map<const Tensor *, WView> q6u;
    bool xd_keep_on = true, xd_keep = false;
    const float *xd_src = nullptr; int xd_n = 0, xd_cols = 0;
    // xdense (default since 2026-11-26, baseline v6; INK_XMX_DENSE=0: the FP32 kernels, baseline v5): the Q8_0 attention
    // matrices (q, k, v, gate, rel, output) and the bf16 ones (sink, k / v conv projections) on the matrix engines with
    // exact products, the same arithmetic for every step size (README "Q8_0 attention matrices on the matrix engines"):
    // the Q8_0 weights rewritten in place at load into the Q8E layout (kind K_Q8_0E), the bf16 ones copied into BFE
    // (K_BF16E), both read only by these kernels; steps of 9+ tokens: xd::dense on the input parts xdP (in P's memory:
    // no score is live during these products); 1-8: the ESIMD kernels (xd::dgroupej), one token on the fp32 input
    // (split inside), 2-8 on parts in xdPe (4 slots: the three attention inputs and one for mm).
    // xe_keep: the attention inputs of a prompt step are split once each
    static constexpr int XE_COLS = 3072;
    bool xdense = false;
    // xq6 (with xdense; default since 2026-11-26, baseline v7; INK_XMX_Q6=0: the FP32 kernels, baseline v6): the Q6_K
    // attention matrices in the Q6E layout (a float scale per 16 inputs, a chain per step), made at load from their
    // Q6_KU rows; their planar copies are freed and no Q6_KU prompt copy is kept for them
    bool xq6 = false;
    // xq (with xmx; default since 2026-11-26, baseline v8; INK_XMX_Q=0: the FP32 kernels, baseline v7): the experts of layers 20-23 (Q5_K / Q4_K / IQ4_XS gate|up, Q5_0 / IQ4_NL down) on the
    // matrix engines (xmx_q.hpp, K_XQ: their decode copies in the XQ layout, in place); xqX: block sums of the inputs by
    // token (Q4_K / Q5_K), xqXG: by tile for the prompt kernel
    bool xq = false;
    float *xqX = nullptr, *xqXG = nullptr;
    static bool q6e_fits(const W &w) {
        return w && w.kind == K_Q6_KP && w.t->ne[0] % 256 == 0 && w.t->ne[0] <= XE_COLS && w.t->rows() % 128 == 0;
    }
    uint16_t *xdP = nullptr, *xdPe = nullptr;
    bool xe_keep = false; const float *xe_src = nullptr; int xe_n = 0, xe_cols = 0;
    size_t xe_slot() const { return (size_t)3 * SB_MAX * XE_COLS; }
#ifdef INK_WIDE_MULTI
    // INK_WIDE_DENSE (wide_cfg.wide_dense; exactly 0, 1 or 2, default 2): the Q8E / BFE / Q6E matrices of unpruned steps
    // of 9-32 tokens on the compact wide kernels (xmx_dense_wide.hpp XWideEJ: xd::dense's bits for every row; Tier-1
    // 2026-11-28 card 0: 0 spills, 14/14 cases and 336/336 FMA vs INK_NO_FMA digests identical; the 351 projections of a
    // step 24.80 -> 5.38 ms at 16 tokens, 24.85 -> 6.77 ms at 32, fused). 9-16 tokens: wide16<2,1> on 16-token parts,
    // 17-32: wide32<2,2> on 32-token parts (only these two shapes, x local memory for 9 / 12 groups, are instantiated
    // here). 1: every eligible mm_xe call one job; 2: an application's attention inputs in one launch ("w:attn_in_xe",
    // each distinct input split once, as steps of 1-8 tokens) and every other mm_xe call one job (the attention output);
    // 0: xd::dense on 64 padded rows as before. Pruned suffixes, steps past 32 tokens, the other matrices (layer 22's
    // Q5_K attn_q) and INK_XMX_DENSE=0 keep their paths.
    // xdPw: the wide parts, multi::WIDE_PE_SLOTS slots of 3 parts x 32 tokens x XE_COLS values (2.25 MiB, 256-byte
    // aligned; slots 0-2: the distinct attention inputs, slot 3: single products), made last in the constructor
    uint16_t *xdPw = nullptr;
    static_assert(XE_COLS == xdw::NGM * 256, "engine: the wide parts hold the widest Q8E / BFE / Q6E input");
    static size_t xw_slot() { return multi::wide_pe_slot_elems(XE_COLS); }
    // one-job products under xe_keep (the attention inputs, which do not change there): the inputs split into slots 0-2
    const float *xw_src[3] = {nullptr, nullptr, nullptr};
    int xw_ns = 0, xw_n = 0, xw_mp = 0, xw_cols = 0;
    void xw_keep_reset() { xw_ns = 0; xw_src[0] = xw_src[1] = xw_src[2] = nullptr; }
    bool wide_dense_at(int ntok, int dispatch_n) const {
        return wide_cfg.wide_dense != 0 && xdPw && ntok == dispatch_n && multi::wide_dense_rows(ntok);
    }
#endif
    int dense_min = 16;        // steps of at least this many tokens use them for the dense matrices (INK_DENSE_MIN)
    bool multi_proj = true;    // one-token steps: the attention-input matrices in one launch (INK_MULTI=0: one each)
    static constexpr int XD_COLS = 4608; // widest dense input (loop down: 2 x 2304)
    int n_logit_rows = 1;      // logits rows the last step left in lg
    bool host_logits = true;   // copy the logits to the host after each step (false: next_token() reads them on the card)
    bool mix_v1 = std::getenv("INK_MIX_V1") && std::atoi(std::getenv("INK_MIX_V1")); // the one-launch mix (slower)
    // saved states' mix scores in a table (fz::mix_fused): INK_MIX_TAB=0 computes every state's score in each mix
    bool mix_tab = true;
    // fz::mix_fused's short path for mixes of up to 5 states and its two left-out barriers (INK_MIX_FAST, exactly 0 or
    // 1, default 1; the same values); read here so that a bad value stops the engine before its first step
    bool mix_fast = fz::mix_fast_on();
    // warm (INK_WARM=0 off): in one-token steps the attention mix (fz::mix_fused, latency-bound) carries INK_WARM_WG
    // extra work-groups (default 12) that read the first INK_WARM_MB (default 3) of the attention input weights into
    // L2, so the matrix kernel after it finds them there (card 3: 12.14 -> 11.99 ms per token; values unchanged).
    // (A warm kernel on a second queue does not run beside the main queue on this card: reads nobody needs cost their
    // full time, 2026-11-23.)
    int warm_on = 1;
    bool route_stats = std::getenv("INK_ROUTE_STATS") && std::atoi(std::getenv("INK_ROUTE_STATS"));
    float *fxl = nullptr; // the feed-forward input of one token in lane order
    // steps of 2-8 tokens (INK_SB=0 off): the attention inputs in lane order (3 inputs x SB_MAX tokens), read by one
    // multi-matrix launch for all tokens (multi.hpp gemv_multi_m)
    static constexpr int SB_MAX = 8;
#ifdef INK_WIDE_MULTI
    static constexpr int MAX_SEQS = multi::MAX_SEQS;
#endif
    bool sb_on = true;
    int sb_r = 2, sb_sgw = 2; // rows per sub-group (INK_SB_R), sub-groups per work-group (INK_SB_SGW)
    // 2-8 tokens, the large register file for the attention inputs and the output layer (multi.hpp GemvMultiM BIG):
    // rows per sub-group INK_MM_R (attention inputs, 5-8 tokens), INK_MM_R4 (2-4 tokens), INK_MM_OUT_R (output layer);
    // INK_MM_BIG=0 = before (the same values)
    int mm_big = 1; // 2: only steps of 5-8 tokens
    int mm_r = 2, mm_r4 = 2, mm_out_r = 2;
    // INK_MM_MULTI=<rows per sub-group>: mm() of 2-8 tokens through gemv_multi_m (one job, plain inputs) for matrices of
    // >= INK_MM_MULTI_MINROWS (256) rows instead of gemv_v's blocks of vectors (0 = before; the same values)
    int mm_multi = 0, mm_multi_minrows = 256;
    // INK_MM_WO=<rows per sub-group>: the attention output product of 2-8 tokens from a lane-order copy of its input
    // (attl, one small relayout launch) through gemv_multi_m (0 = gemv_v's blocks of vectors as before; the same values)
    int mm_wo = 2;
    // INK_WO_TAIL (default 2; anything but 0, 1 or 2 is refused): a one-token step's attention output (Q8E, 3,072 inputs,
    // n_embd rows) through xd::wo_q8, the general ESIMD launch's arithmetic for that one job; 1: attn_tail after it as
    // before, 2: attn_tail's values made inside it (one launch less, ob not written). 0 = before. Steps of more tokens,
    // checks (keep_states), rows of other sequences and dumps keep mm + attn_tail (wo_tail_at)
    int wo_tail = wo_tail_parse(std::getenv("INK_WO_TAIL"));
    uint8_t wo_said_mask = 0;
    // INK_WO_MR_PE / INK_WO_MR_TAIL (each default 1; anything but 0 or 1 is refused): the attention output of a step of
    // 2-8 tokens of one sequence (checks included; wo_mr_at). PE: the attention's final kernels (attn_win_fused,
    // attn_flash_sum's last fold) also write the product's PE parts (xd::splite's layout and values) into mm_xe's slot, so
    // the split launch before the product goes. TAIL: attn_tail's values made inside the product (xd::EjTail: ob not
    // written, no attn_tail launch). Either alone or both; every other step or path keeps mm + attn_tail
    bool wo_mr_pe = live_env_flag("INK_WO_MR_PE", true);
    bool wo_mr_tail = live_env_flag("INK_WO_MR_TAIL", true);
    uint8_t wo_mr_said = 0;
    float *attl = nullptr;
    float *ainl = nullptr;
    bool sb_moe = true;     // INK_SB_MOE=0: steps of 2-8 tokens use the 8-slot grouped expert kernels
    int sb_np = 1, sb_dr = 2; // NVFP4 small steps: gate|up row pairs (INK_SB_NP), down rows (INK_SB_DR) per sub-group
    float *fxls = nullptr;  // the feed-forward input of 2-8 tokens in lane order (SB_MAX rows)
    // checking guesses (check / accept): every token but the last of the step also writes its convolution states,
    // token t at cst + t * n_app * conv_n (all applications); the choice after each row goes to cids
    float *cst = nullptr;
    int32_t *cids = nullptr;
    // guesser hooks (dspark.hpp): feat [4][T][n_embd] gets the stream entering visits feat_vis[0..2] and the final normed
    // rows of every step; on_drafter_step(pos0, ntok) injects them. on_step is a separate observer: one disables dead-prefix
    // pruning. drafter_ring is the largest allocated drafter ring, or 0 when any layer is unbounded.
    float *feat = nullptr;
    int feat_vis[3] = {-1, -1, -1};
    // steps of 1-8 tokens: the final norm also writes lane-order rows (finl) for the lane-order output kernels
    // (INK_OUT_LANE=0 off); argmax scratch of the two-launch argmax (ops::argmax_rows2)
    bool out_lane = true, att_share = true, tile_sm = true;
    // prompt tiles of layers without a window: the softmax writes only each row's maximum and 1 / total, P.V computes the
    // exponentials as it reads the scores (INK_PV_EXP=0 off; the same values, P written once less)
    bool pv_exp = true;
    int att_share_min = 4096; // INK_ATT_SHARE_MIN: keys from which checks share key reads
    float *finl = nullptr, *amx_v = nullptr;
    int32_t *amx_i = nullptr;
    std::function<void(int, int)> on_step;
    std::function<void(int, int)> on_drafter_step;
    std::function<void(int)> on_drafter_accept;
    std::function<void()> on_drafter_reset;
    int drafter_ring = 0;
    bool keep_states = false;
    int chk_n = 0;          // tokens of the last check
    static long parse_env_clamped_long(const char *name, long def_val, long lo, long hi) {
        const long eff_hi = std::max(lo, hi);
        const char *e = std::getenv(name);
        if (!e || !e[0]) return std::max(lo, std::min(eff_hi, def_val));
        errno = 0;
        char *ep = nullptr;
        const long v = std::strtol(e, &ep, 10);
        if (ep == e) return std::max(lo, std::min(eff_hi, def_val));
        if (errno == ERANGE) return v < 0 ? lo : eff_hi;
        return std::max(lo, std::min(eff_hi, v));
    }
    // Exact DSpark full-layer KV slot sizing shared by TP admission and Drafter::full_cache() (B=8, CH=128).
    static constexpr int DSP_B = 8, DSP_CH = 128;
    static int dspark_resolve_win_full(int cap, int ub) {
        const int64_t cap64 = (int64_t)cap, ub64 = (int64_t)ub;
        int64_t wf = (cap64 + DSP_B + DSP_CH > 16384) ? std::max<int64_t>(0, 16384 - (128 + ub64 + DSP_B + DSP_CH)) : 0;
        if (std::getenv("INK_DSP_WIN"))
            wf = (int64_t)parse_env_clamped_long("INK_DSP_WIN", 0L, 0L, std::max<long>(0L, (long)cap));
        if (wf >= cap64) wf = 0;
        return (int)wf;
    }
    static uint64_t dspark_full_kv_slots(int cap, int ub, int win_full) {
        if (cap < 0 || ub < 0) throw std::runtime_error("dspark: negative cap/ub");
        if (win_full <= 0) return (uint64_t)cap + (uint64_t)(DSP_B + DSP_CH);
        const uint64_t need = (uint64_t)win_full + (uint64_t)ub + (uint64_t)(128 + DSP_B + DSP_CH);
        uint64_t ringf = 128u;
        while (ringf < need) {
            if (ringf > (1ull << 29)) throw std::runtime_error("INK_TP: drafter ring size overflow");
            ringf <<= 1;
        }
        return ringf;
    }
#ifndef INK_WIDE_MULTI
    // Win #45-#48: Symmetric Lockstep 2xB70 TP=2 / 4xB70 TP=4 MoE + Full-Attn + Output (INK_TP2 / INK_TP4;
    // ordinary pageable host memory ONLY — zero P2P, zero pinned/USM-host)
    int tp2_rank = -1;                              // 0 (leader) or 1..tp2_world-1 (peer) when attached, -1 when off
    int tp2_world = 1;                              // 1 when off, 2 (INK_TP2) or 4 (INK_TP4) when attached
    int tp2_slice_rank = -1;                        // 0..tp2_slice_world-1 when constructed with TP sliced weights, -1 when full
    int tp2_slice_world = 1;                        // 1 when full, 2 or 4 when constructed with TP sliced weights
    int tp2_slice_cut = tp2m::CUT_DEFAULT;          // expert split cut (64 for TP=2, 32 for TP=4)
    int tp2_e_lo = 0;                               // inclusive local expert start
    int tp2_e_hi = 0;                               // exclusive local expert end
    int tp2_ne_local = 0;                           // local expert count (e_hi - e_lo)
    // Win #54: n_ff-Split Row/Col-Parallel MoE TP (576+576 TP=2, 320+320+256+256 TP=4, align=64; strict 0/1, default 1)
    bool tp_nff_split_on = live_env_flag("INK_TP_NFF_SPLIT", true);
    bool tp2_nff_split = false;                     // true when constructed with n_ff-split MoE TP weights
    int tp2_nff_f0 = 0;                             // inclusive local n_ff start when tp2_nff_split
    int tp2_nff_local = 0;                          // local intermediate width (nff_loc) when tp2_nff_split
    tp2m::FullAttnSliceCfg tp2_attn_cfg{};          // Win #47/#48: dynamic mask & dims for 8-full-app-only head-parallel TP
    bool tp2_full_attn_on = false;                  // true when constructed with full-app attention weight & KV slices
    tp2m::Bridge *tp2 = nullptr;                    // driver-owned shared ordinary-host staging bridge
    Engine *tp2_peers[tp2m::TP_MAX]{};              // rank 0 holds [0]=this, [1..tp2_world-1]=peers; nullptr on peers
    std::shared_ptr<tp2m::AsyncErrState> tp2_async; // latching sycl::async_handler state on d.q
    float *tp2_y_local = nullptr;                   // [SB_MAX, E] local partial combine (decode)
    float *tp2_y_peer = nullptr;                    // [SB_MAX, E] peer partial (TP=2) or host-reduced sum (TP=4)
    float *tp2_amx_val = nullptr;                   // [SB_MAX] local greedy argmax values
    Tensor tp2_out_t{};                             // chunk-vocab Tensor descriptor for column-split w:output
    WView tp2_out_v{};                              // chunk-vocab WView for column-split w:output
    int tp2_out_valid = 0;                          // valid rows owned by this rank
    bool tp2_out_sliced = false;                    // true on peer ranks (rank > 0) when m.output was uploaded as 1/tp_world slice
    int tp2_lg_rows = 0;                            // allocated logit rows in lg (must match across ranks)
    int tp2_exch_idx = 0;                           // incremented per TP2 MoE exchange so h_y / h_y_pf alternate cleanly
    size_t tp2_moe_floats = 0;                      // verified device-owned float extent of moe [T * E]
    size_t tp2_rlog_floats = 0;                     // verified device-owned float extent of rlog [T * n_expert]
    std::vector<size_t> tp2_bias_floats;            // verified device-owned float extent of exp_probs_b per physical layer
    bool tp2_greedy_ready = false;                  // true when last step populated tp2->merged_ids via greedy fast path
    bool tp2_full_logits = false;                   // driver sets true when caller reads e.lg directly (e.g. INK_SAVE_GEN)
    bool tp2_peer_obs = false;                      // mirrored from rank 0 -> rank 1 so app47_live_spec agrees 100%
    bool tp2_peer_dump_out = false;                 // mirrored from rank 0 -> rank 1 so tp2_want_full agrees 100%
    // Win #53C: TP=4 M>=2 shared 4-way partitioned decode sum (ordinary pageable RAM; ZERO P2P/pinned, ZERO ze_event poll)
    bool tp_shared_sum_on = live_env_flag("INK_TP_SHARED_SUM", true);

    void tp2_sync() { tp2m::sync_queue(d, tp2_async.get()); }

    // Win #47/#48: dynamically compute the exclusive full-context physical layer mask from HParams::swa[] and validate
    // every head-parallel TP invariant (tp_world in {2, 4}, zero overlap with SWA physical layers, tile divisibility).
    static tp2m::FullAttnSliceCfg tp2_full_attn_cfg(const HParams &h, int tp_world = 2) {
        if (tp_world != 2 && tp_world != 4)
            throw std::runtime_error("INK_TP: tp_world must be 2 or 4");
        if (h.n_phys <= 0 || h.n_phys > 64 || h.n_app <= 0 || h.n_app > 128 || (int)h.swa.size() < h.n_app)
            throw std::runtime_error("INK_TP: model layer topology unsupported for full-attn TP");
        if (h.n_embd < tp2m::E_MIN || h.n_embd > tp2m::E_MAX || (h.n_embd % 256) != 0 ||
            h.n_head <= 0 || h.n_head > 256 || (h.n_head % tp_world) != 0 ||
            h.n_head_kv <= 0 || h.n_head_kv > 256 || (h.n_head_kv % tp_world) != 0 ||
            h.head_dim != 128 || h.n_conv != tp2m::CONV_W ||
            h.n_rel <= 0 || h.n_rel > 64 || h.rel_extent <= 0 || h.rel_extent > 65536)
            throw std::runtime_error("INK_TP: attention head shape unsupported for full-attn TP");
        const int64_t nh64 = (int64_t)h.n_head, nkvh64 = (int64_t)h.n_head_kv;
        const int64_t hd64 = (int64_t)h.head_dim, nc64 = (int64_t)h.n_conv, tw64 = (int64_t)tp_world;
        if (nh64 != 3 * nkvh64 || ((nh64 / tw64) * hd64) % 256 != 0 ||
            ((nkvh64 / tw64) * hd64) % 128 != 0 || ((nkvh64 / tw64) * nc64) % 8 != 0)
            throw std::runtime_error("INK_TP: attention tile divisibility unsupported for full-attn TP");
        uint64_t full_mask = 0, swa_mask = 0;
        for (int il = 0; il < h.n_app; ++il) {
            const int ip = h.phys(il);
            if (ip < 0 || ip >= h.n_phys || ip >= 64)
                throw std::runtime_error("INK_TP: physical layer index out of range for full-attn TP");
            const uint64_t bit = uint64_t{1} << (unsigned)ip;
            if (h.swa[il]) swa_mask |= bit;
            else full_mask |= bit;
        }
        if (full_mask == 0)
            throw std::runtime_error("INK_TP: model has no full-context attention layers");
        if ((full_mask & swa_mask) != 0)
            throw std::runtime_error("INK_TP: full-context and SWA apps share a physical layer; head-parallel TP requires disjoint physical layers");
        tp2m::FullAttnSliceCfg cfg{};
        cfg.enabled = true;
        cfg.full_phys_mask = full_mask;
        cfg.n_embd = h.n_embd;
        cfg.n_head = h.n_head;
        cfg.n_head_kv = h.n_head_kv;
        cfg.head_dim = h.head_dim;
        cfg.n_conv = h.n_conv;
        cfg.tp_world = tp_world;
        return cfg;
    }

    // Win #47 GGUF preflight: validate all full-context physical layer tensors (both sliced and unsliced) BEFORE
    // Weights::upload() / planarize() run any Q8/Q6 repacking.
    static void tp2_validate_gguf_full_attn(const GGUF &g, const HParams &h, const tp2m::FullAttnSliceCfg &cfg) {
        if (!cfg.enabled || cfg.full_phys_mask == 0)
            throw std::runtime_error("INK_TP2: invalid full-attn config in GGUF preflight");
        const int64_t E = (int64_t)h.n_embd;
        const int64_t nh = (int64_t)h.n_head, nkvh = (int64_t)h.n_head_kv, hd = (int64_t)h.head_dim;
        const int64_t qd = nh * hd, kd = nkvh * hd;
        for (int ip = 0; ip < h.n_phys && ip < 64; ++ip) {
            if ((cfg.full_phys_mask & (uint64_t{1} << (unsigned)ip)) == 0) continue;
            const std::string pfx = "blk." + std::to_string(ip) + ".";
            auto chk = [&](const char *suf, int64_t e0, int64_t e1, int req_type) {
                const std::string name = pfx + suf;
                const Tensor *t = g.find(name);
                const bool type_ok = !t ? false
                                        : ((req_type >= 0) ? ((int)t->type == req_type)
                                                           : (t->type == G_Q8_0 || t->type == G_Q6_K));
                if (!t || t->n_dims != 2 || t->ne.size() != 4 ||
                    t->ne[0] != e0 || t->ne[1] != e1 || t->ne[2] != 1 || t->ne[3] != 1 ||
                    !type_ok ||
                    t->row_bytes() == 0 || t->bytes != (uint64_t)e1 * t->row_bytes())
                    throw std::runtime_error("INK_TP2: GGUF full-attn tensor shape/type invalid: " + name);
            };
            chk("attn_q.weight", E, qd, -1);
            chk("attn_gate.weight", E, qd, -1);
            chk("attn_k.weight", E, kd, -1);
            chk("attn_v.weight", E, kd, -1);
            chk("attn_k_conv_proj.weight", E, nkvh * (int64_t)h.n_conv, (int)G_BF16);
            chk("attn_v_conv_proj.weight", E, nkvh * (int64_t)h.n_conv, (int)G_BF16);
            chk("attn_output.weight", qd, E, (int)G_Q8_0);
            chk("attn_sink_proj.weight", E, nh, (int)G_BF16);
            chk("attn_rel.weight", E, nh * (int64_t)h.n_rel, -1);
            chk("attn_rel_bias.weight", (int64_t)h.n_rel, (int64_t)h.rel_extent, (int)G_F32);
            chk("attn_q_clip.weight", hd, nh, (int)G_F32);
            chk("attn_rel_clip.weight", (int64_t)h.n_rel, nh, (int)G_F32);
            chk("attn_k_conv.weight", (int64_t)h.n_conv, kd, (int)G_F32);
            chk("attn_v_conv.weight", (int64_t)h.n_conv, kd, (int)G_F32);
            chk("attn_post_conv.weight", (int64_t)h.n_conv, E, (int)G_F32);
        }
        // Validate output.weight shape & byte extent before upload/slicing (HIGH #1).
        if (h.vocab_padded <= 0 || (h.vocab_padded % cfg.tp_world) != 0)
            throw std::runtime_error("INK_TP: vocab_padded must be positive and divisible by tp_world");
        const Tensor *tout = g.find("output.weight");
        if (!tout || tout->n_dims != 2 || tout->ne.size() != 4 ||
            tout->ne[0] != E || tout->ne[1] != (int64_t)h.vocab_padded || tout->ne[2] != 1 || tout->ne[3] != 1 ||
            tout->row_bytes() == 0 || tout->bytes != (uint64_t)h.vocab_padded * tout->row_bytes())
            throw std::runtime_error("INK_TP: GGUF output.weight shape/bytes invalid");
    }

    bool tp2_is_full_phys(int ip) const noexcept {
        return tp2_full_attn_on && ip >= 0 && ip < 64 && ((tp2_attn_cfg.full_phys_mask & (uint64_t{1} << (unsigned)ip)) != 0);
    }

    // Win #54: n_ff-Split Row/Col-Parallel MoE TP eligibility, GGUF preflight, and 3D strided weight slicer.
    static bool tp2_nff_split_eligible(const HParams &h, int tp_world) {
        if (tp_world != 2 && tp_world != 4) return false;
        if (h.n_ff <= 0 || h.n_ff > 65536 || (h.n_ff % 64) != 0 || (h.n_ff / 64) < tp_world) return false;
        if (h.n_embd <= 0 || h.n_expert != tp2m::NE_EXPERTS || h.n_used != tp2m::NU_SLOTS) return false;
        const nffsp::NffSplitPlan pl = nffsp::NffSplitPlan::make(nffsp::NffSplitCfg{h.n_ff, tp_world, 64});
        for (int r = 0; r < tp_world; ++r) {
            if (!nffsp::check_kernel_compat(h.n_embd, pl.rank(r).nff_loc, h.n_expert).all_ok_with_nvsp_ns4())
                return false;
        }
        return true;
    }

    static bool tp2_nff_split_active(const HParams &h, int tp_world) {
        const bool enabled = live_env_flag("INK_TP_NFF_SPLIT", true);
        return enabled && tp2_nff_split_eligible(h, tp_world);
    }

    static bool gguf_to_moe_fmt(uint32_t gtype, nffsp::MoEFormat &out) noexcept {
        switch (gtype) {
        case G_NVFP4:  out = nffsp::MoEFormat::NVFP4;  return true;
        case G_Q5_K:   out = nffsp::MoEFormat::Q5_K;   return true;
        case G_Q4_K:   out = nffsp::MoEFormat::Q4_K;   return true;
        case G_IQ4_XS: out = nffsp::MoEFormat::IQ4_XS; return true;
        case G_Q5_0:   out = nffsp::MoEFormat::Q5_0;   return true;
        case G_IQ4_NL: out = nffsp::MoEFormat::IQ4_NL; return true;
        default:       return false;
        }
    }

    static void tp2_validate_gguf_moe_nff(const GGUF &g, const HParams &h, int tp_world) {
        if (!tp2_nff_split_eligible(h, tp_world))
            throw std::runtime_error("INK_TP_NFF_SPLIT: model/world shape ineligible for n_ff-split MoE TP");
        const nffsp::NffSplitPlan pl = nffsp::NffSplitPlan::make(nffsp::NffSplitCfg{h.n_ff, tp_world, 64});
        int seen_gu = 0, seen_dn = 0;
        for (const Tensor &t : g.tensors) {
            const bool is_gu = nffsp::detail::ends_with(t.name, ".ffn_gate_up_exps.weight");
            const bool is_dn = nffsp::detail::ends_with(t.name, ".ffn_down_exps.weight");
            if (!is_gu && !is_dn) continue;
            nffsp::MoEFormat fmt{};
            if (!gguf_to_moe_fmt(t.type, fmt))
                throw std::runtime_error("INK_TP_NFF_SPLIT: unsupported GGUF MoE weight type for " + t.name);
            if (t.ne.size() < 4)
                throw std::runtime_error("INK_TP_NFF_SPLIT: malformed tensor ne[] for " + t.name);
            for (int r = 0; r < tp_world; ++r) {
                const nffsp::StridedSliceSpec sp = nffsp::slice_moe_nff_bounds(
                    t.name, fmt, t.n_dims, t.ne[0], t.ne[1], t.ne[2], t.ne[3],
                    t.bytes, h.n_embd, h.n_expert, pl, r);
                if (sp.kind == nffsp::MoETensorKind::NONE || sp.out_bytes == 0u)
                    throw std::runtime_error("INK_TP_NFF_SPLIT: empty slice for " + t.name);
            }
            if (is_gu) ++seen_gu;
            else ++seen_dn;
        }
        if (seen_gu == 0 || seen_gu != seen_dn)
            throw std::runtime_error("INK_TP_NFF_SPLIT: mismatched gate_up / down MoE weight count in GGUF");
    }

    static SliceFn tp2_make_slice_fn(int rank, int cut, const HParams &h, const tp2m::FullAttnSliceCfg &attn_cfg,
                                     int tp_world, bool use_nff_split) {
        SliceFn base_fn = tp2m::make_tp2_slice_fn(rank, cut, h.vocab_padded, attn_cfg, tp_world);
        if (!use_nff_split) return base_fn;
        if (!tp2_nff_split_eligible(h, tp_world))
            throw std::invalid_argument("tp2_make_slice_fn: model/world ineligible for n_ff-split");
        const nffsp::NffSplitPlan plan = nffsp::NffSplitPlan::make(nffsp::NffSplitCfg{h.n_ff, tp_world, 64});
        const int E = h.n_embd;
        const int ne = h.n_expert;
        return [rank, E, ne, plan, base_fn = std::move(base_fn)](const Tensor &t, TensorSlice &sl) -> bool {
            if (t.ne.size() < 4) return false;
            const bool is_gu = nffsp::detail::ends_with(t.name, ".ffn_gate_up_exps.weight");
            const bool is_dn = nffsp::detail::ends_with(t.name, ".ffn_down_exps.weight");
            if (is_gu || is_dn) {
                nffsp::MoEFormat fmt{};
                if (!gguf_to_moe_fmt(t.type, fmt))
                    throw std::runtime_error("tp2_make_slice_fn: unsupported MoE weight type for " + t.name);
                const nffsp::StridedSliceSpec sp = nffsp::slice_moe_nff_bounds(
                    t.name, fmt, t.n_dims, t.ne[0], t.ne[1], t.ne[2], t.ne[3],
                    t.bytes, E, ne, plan, rank);
                if (sp.kind == nffsp::MoETensorKind::NONE) return false;
                sl.strided = true;
                sl.byte_off = 0;
                sl.byte_len = sp.out_bytes;
                sl.nrows = sp.nrows;
                sl.src_row_bytes = sp.src_row_bytes;
                sl.col_byte_off = sp.col_byte_off;
                sl.dst_row_bytes = sp.dst_row_bytes;
                sl.desc = t;
                sl.desc.bytes = sp.out_bytes;
                sl.desc.ne[0] = sp.out_ne0;
                sl.desc.ne[1] = sp.out_ne1;
                sl.desc.ne[2] = sp.out_ne2;
                sl.desc.ne[3] = sp.out_ne3;
                return true;
            }
            return base_fn(t, sl);
        };
    }

    // Exact per-rank live VRAM admission budget matching Win #46-#48 TP=2 / TP=4 (1/tp_world MoE experts,
    // full-app attention weights & KV caches, 1/tp_world output.weight on peer ranks, 1/tp_world NVSP RAW8 sidecar),
    // Engine's SWA ring (next_pow2(n_swa + ub + PVB)), 49 layer buffers, exact P (max of score/win_tile/XMX/xdense),
    // and ub-scaled activation/Xd/mix-table/drafter workspaces (checked 64-bit math).
    static size_t tp2_estimate_vram_bytes(const HParams &h, int cap, int ub, bool with_drafter, size_t &out_reserve_b,
                                          bool is_peer = false, int tp_world = 2, size_t dev_limit_b = 0,
                                          bool drafter_is_dspark = true) {
        (void)tp2_full_attn_cfg(h, tp_world); // validates full-attn TP divisibility & disjoint physical layers upfront
        if (cap <= 0 || cap > (1 << 22)) throw std::runtime_error("INK_TP: context cap out of admitted range");
        if (ub <= 0 || ub > 65536) throw std::runtime_error("INK_TP: INK_UBATCH out of admitted range (1..65536)");
        if (h.n_embd < tp2m::E_MIN || h.n_embd > tp2m::E_MAX || h.n_head <= 0 || h.n_head > 128 ||
            h.n_head_kv <= 0 || h.n_head_kv > 64 || h.head_dim < 16 || h.head_dim > 512 ||
            h.n_app <= 0 || h.n_app > 128 || h.n_swa <= 0 || h.n_swa > 65536 || (int)h.swa.size() < h.n_app ||
            h.n_expert <= 0 || h.n_expert > 1024 || h.n_used <= 0 || h.n_used > h.n_expert ||
            h.n_ff <= 0 || h.n_ff > 65536 || h.gate_rank < 0 || h.gate_rank > 4096)
            throw std::runtime_error("INK_TP: model hyperparameters out of admitted range");
        auto chk_mul = [](uint64_t a, uint64_t b) -> uint64_t {
            if (b != 0 && a > std::numeric_limits<uint64_t>::max() / b)
                throw std::runtime_error("INK_TP: VRAM budget multiplication overflow");
            return a * b;
        };
        auto chk_add = [](uint64_t a, uint64_t b) -> uint64_t {
            if (a > std::numeric_limits<uint64_t>::max() - b)
                throw std::runtime_error("INK_TP: VRAM budget addition overflow");
            return a + b;
        };
        const uint64_t cap_u = (uint64_t)cap;
        const uint64_t ub_u = (uint64_t)ub;
        const bool vt_on = !std::getenv("INK_VT") || std::atoi(std::getenv("INK_VT"));
        const uint64_t vld_u = vt_on ? ((cap_u + 15u) / 16u * 16u) : cap_u;
        const uint64_t rw_need = chk_add(chk_add((uint64_t)h.n_swa, ub_u), (uint64_t)fz::PVB);
        uint64_t rw = (uint64_t)PVB_RING_MIN;
        while (rw < rw_need) {
            if (rw > (1ull << 29)) throw std::runtime_error("INK_TP: SWA ring size overflow");
            rw <<= 1;
        }
        const bool ring_on = vt_on && !(std::getenv("INK_RING") && !std::atoi(std::getenv("INK_RING"))) && rw < cap_u;
        uint64_t n_full = 0, n_swa = 0;
        for (int a = 0; a < h.n_app; ++a) (h.swa[a] ? ++n_swa : ++n_full);
        const uint64_t qd = chk_mul((uint64_t)h.n_head, (uint64_t)h.head_dim);
        const uint64_t kd = chk_mul((uint64_t)h.n_head_kv, (uint64_t)h.head_dim);
        const uint64_t kd_full_tp = kd / (uint64_t)tp_world; // Win #47/#48: 8 full-app KV caches store nkvh/tp_world heads/card
        const uint64_t half_b = sizeof(sycl::half);
        const uint64_t kv_pos_full = chk_add(cap_u, vld_u);
        const uint64_t kv_pos_swa = ring_on ? chk_mul(2u, rw) : kv_pos_full;
        const uint64_t full_kv_b = chk_mul(chk_mul(n_full, kv_pos_full), chk_mul(kd_full_tp, half_b));
        const uint64_t swa_kv_b = chk_mul(chk_mul(n_swa, kv_pos_swa), chk_mul(kd, half_b));
        const uint64_t E_u = (uint64_t)h.n_embd;
        const uint64_t lbuf_b = chk_mul(chk_mul((uint64_t)(h.n_app + 1), ub_u), chk_mul(E_u, sizeof(float)));
        // Exact relative-bias table allocation (Engine ctor: tab_tok = min(ub, max(att_tile - 1, SB_MAX)) when tiled, else ub).
        int att_tile_est = 16;
        if (const char *e = std::getenv("INK_ATT_TILE")) att_tile_est = std::atoi(e);
        const bool tile_shape_est = att_tile_est > 0 && vt_on && (int64_t)h.n_head == 3 * (int64_t)h.n_head_kv && h.n_rel == 16;
        const uint64_t tab_tok_est = tile_shape_est ? (uint64_t)std::min(ub, std::max(att_tile_est - 1, SB_MAX)) : ub_u;
        const uint64_t rel_tab_b = chk_mul(chk_mul((uint64_t)h.rel_extent, (uint64_t)h.n_head), chk_mul(tab_tok_est, sizeof(float)));
        // Exact pre-P activation buffers matching Engine ctor lines 1254-1271 (ids, mixb, inp[3], msg[4], mm2[2], Q/att/gate, K/V, dyn, R/Rc, sinks).
        const uint64_t pre_p_tok_floats = chk_add(
            chk_add(chk_add(chk_mul(14u, E_u), chk_mul(3u, qd)), chk_add(chk_mul(4u, kd), chk_mul(2u, chk_mul((uint64_t)h.n_head_kv, (uint64_t)h.n_conv)))),
            chk_add(chk_mul(2u, chk_mul((uint64_t)h.n_rel, (uint64_t)h.n_head)), (uint64_t)h.n_head + 1u));
        const uint64_t pre_p_act_b = chk_mul(ub_u, chk_mul(pre_p_tok_floats, sizeof(float)));
        // Exact non-weight pre-P device allocations (all resident before Engine ctor computes prow; NVSP is allocated much later).
        uint64_t pre_p_exact_b = full_kv_b;
        for (uint64_t term : {swa_kv_b, lbuf_b, rel_tab_b, pre_p_act_b})
            pre_p_exact_b = chk_add(pre_p_exact_b, term);
        // Per-rank sliced weight + NVSP RAW8 budget (TP=2: 8.45/8.25 + 0.62 GiB; TP=4: 5.65/5.35 + 0.31 GiB;
        // TP=4 n_ff-split ranks 0/1 own 320/1152 vs 288/1152 mean -> +0.40 GiB weights, +0.05 GiB NVSP sidecar).
        const bool nvsp_on = !std::getenv("INK_NVSP") || std::strcmp(std::getenv("INK_NVSP"), "0") != 0;
        const bool nff_tp4_extra = (tp_world == 4) && tp2_nff_split_active(h, tp_world);
        const double wt_gib = ((tp_world == 4) ? (is_peer ? 5.35 : 5.65) : (is_peer ? 8.25 : 8.45)) +
                              (nff_tp4_extra ? 0.40 : 0.0);
        const double nvsp_gib = ((tp_world == 4) ? 0.31 : 0.62) + (nff_tp4_extra ? 0.05 : 0.0);
        const uint64_t weights_b = (uint64_t)(wt_gib * 1073741824.0);
        const uint64_t nvsp_b = nvsp_on ? (uint64_t)(nvsp_gib * 1073741824.0) : 0u;
        // Exact prow / pv_rows / P / pvpart / pml / fst allocations matching Engine ctor (lines 1390-1470).
        int dec_rows_e = cap <= 131072 ? 16 : cap <= 491520 ? 8 : 4;
        if (const char *e = std::getenv("INK_DEC_ROWS")) dec_rows_e = std::max(1, std::min(16, std::atoi(e)));
        int dec_mem_e = dec_rows_e;
        if (dec_rows_e < 8 && (!std::getenv("INK_DEC_CHUNK") || std::atoi(std::getenv("INK_DEC_CHUNK")))) {
            dec_rows_e = 8;
            if (!std::getenv("INK_DEC_ROWS")) dec_mem_e = 1;
            if (const char *e = std::getenv("INK_DEC_MEM")) dec_mem_e = std::max(1, std::min(8, std::atoi(e)));
        }
        const uint64_t ldp_e = (uint64_t)(((h.n_swa + 15) / 16) * 16);
        const double row_b_e = (double)ldp_e * (double)h.n_head * 4.0;
        const long want_p_e = parse_env_clamped_long("INK_P_ROWS", 256L, 0L, (long)ub);
        long rows_p_e = std::max((long)(512.0 * 1048576.0 / row_b_e), want_p_e);
        if (dev_limit_b > 0) {
            const double keep_gb = std::getenv("INK_P_FREE_GB") ? std::atof(std::getenv("INK_P_FREE_GB")) : 6.0;
            const double keep_e = std::isfinite(keep_gb) ? keep_gb * 1073741824.0 : 6.0 * 1073741824.0;
            // pre_p_exact_b <= actual d.allocated at Engine ctor prow clamp (weights >= 0, NVSP allocated after P),
            // so room_e >= actual room and prow_e >= actual prow (never underestimates P or pvpart), while large
            // INK_P_FREE_GB still clamps room_rows_e identically to Engine ctor.
            const double room_e = (double)dev_limit_b - (double)pre_p_exact_b - keep_e;
            const long room_rows_e = room_e > 0.0 ? (long)std::min<double>(room_e / row_b_e, (double)ub) : 0L;
            rows_p_e = std::max((long)(512.0 * 1048576.0 / row_b_e), std::min(want_p_e, room_rows_e));
        }
        const int prow_e = (int)std::min<long>((long)ub, std::max<long>(16L, rows_p_e / 16L * 16L));
        // Exact P buffer size: max(p_floats [score rows or win_tile], XMX (xnp+xnh)/2 + xqx + xqg, xdense).
        uint64_t p_floats_e = chk_mul(chk_mul(ldp_e, (uint64_t)h.n_head), (uint64_t)prow_e);
        if (h.n_swa > 0 && ub >= 16 && fz::win_tile_mt() > 0) {
            const uint64_t mt_e = (uint64_t)fz::win_tile_mt();
            const uint64_t span_e = (((uint64_t)h.n_swa + mt_e + 14u + 15u) / 16u) * 16u;
            const uint64_t wt_rows_e = chk_mul((ub_u + mt_e - 1u) / mt_e, mt_e);
            p_floats_e = std::max(p_floats_e, chk_mul(chk_mul(wt_rows_e, (uint64_t)h.n_head), span_e));
        }
        const int xch_e = (int)parse_env_clamped_long("INK_XMX_CHUNK", (long)ub, (long)(SB_MAX + 1), (long)ub);
        const int tile_min_e = (int)parse_env_clamped_long("INK_TILE_MIN", 128L, 0L, (long)ub + 1L);
        const int tx_e = std::max(std::min(xch_e, ub), SB_MAX);
        const uint64_t tb_e = (uint64_t)MoeGroups::max_tiles(h.n_expert, tx_e * h.n_used);
        const uint64_t tbo_e = ub >= tile_min_e ? (uint64_t)MoeGroups::max_tiles(h.n_expert, ub * h.n_used) : 0u;
        const uint64_t xnp_raw = std::max(chk_mul(chk_mul(tb_e, (uint64_t)(3 * MOE_TS)), E_u),
                                          chk_mul(chk_mul(tbo_e, (uint64_t)(2 * MOE_TS)), E_u));
        const uint64_t xnh_raw = std::max(chk_mul(chk_mul(tb_e, (uint64_t)(3 * MOE_TS)), (uint64_t)h.n_ff),
                                          chk_mul(chk_mul(tbo_e, (uint64_t)(2 * MOE_TS)), (uint64_t)h.n_ff));
        const uint64_t xnp_e = (chk_add(xnp_raw, 127u) / 128u) * 128u;
        const uint64_t xnh_e = (chk_add(xnh_raw, 127u) / 128u) * 128u;
        const uint64_t xqx_e = (chk_add(chk_mul(ub_u, E_u / 32u), 63u) / 64u) * 64u;
        const uint64_t xqg_e = (chk_add(chk_mul(tb_e, chk_mul(E_u / 32u, 16u)), 63u) / 64u) * 64u;
        const uint64_t xmx_p_floats_e = chk_add(chk_add(xnp_e, xnh_e) / 2u, chk_add(xqx_e, xqg_e));
        const uint64_t xdense_floats_e = chk_mul(((ub_u + 63u) / 64u) * 64u, (uint64_t)(3 * XE_COLS / 2));
        const uint64_t p_alloc_b = chk_mul(std::max({p_floats_e, xmx_p_floats_e, xdense_floats_e}), sizeof(float));
        // wmax + pinv + pmaxb
        const uint64_t prow16_e = (uint64_t)std::max(16, prow_e);
        const uint64_t nsgmax_e = ldp_e / 16u + 2u;
        const uint64_t wmax_b = chk_mul(chk_mul(prow16_e, (uint64_t)h.n_head), chk_mul(chk_add(nsgmax_e, 2u), sizeof(float)));
        int pv_rows_e = cap > 32768 ? std::max(16, std::min(prow_e, 64)) : 16;
        if (std::getenv("INK_PV_ROWS"))
            pv_rows_e = (int)(parse_env_clamped_long("INK_PV_ROWS", (long)pv_rows_e, 16L, (long)prow_e) / 16L * 16L);
        const uint64_t r16_e = (uint64_t)std::max(16, pv_rows_e);
        const uint64_t ctx_b = (uint64_t)(cap / fz::PVB + 2);
        uint64_t dm_b = chk_mul((uint64_t)dec_mem_e, ctx_b);
        if (dec_rows_e > dec_mem_e) {
            const uint64_t grp = chk_mul((uint64_t)dec_rows_e, 128u);
            dm_b = chk_mul(chk_add(dm_b, grp - 1u) / grp, grp);
        }
        const uint64_t win_b = chk_mul(r16_e, chk_add(chk_add(ldp_e, r16_e) / (uint64_t)fz::PVB, 3u));
        const uint64_t pr_n = std::max(dm_b, win_b);
        const uint64_t ml_n = dm_b;
        const uint64_t pvpart_b = chk_mul(chk_mul(pr_n, qd), sizeof(float));
        const uint64_t pml_b = chk_mul(chk_mul(ml_n, chk_mul((uint64_t)h.n_head, 2u)), sizeof(float));
        const uint64_t fst_b = (dec_rows_e > dec_mem_e)
            ? chk_mul(chk_mul((uint64_t)dec_rows_e, (uint64_t)h.n_head), chk_mul((uint64_t)(h.head_dim + 2), sizeof(float)))
            : 0u;
        const uint64_t pv_b = chk_add(chk_add(pvpart_b, pml_b), fst_b);
        // Exact post-P ub-scaled buffers (ob..fin, ctl_z, rlog, eids/wts, hb, yk, Xd, mix_inv/mix_sc, tab_inv/tab_sc, tau_all)
        // plus 256 MiB fixed misc (grp, xst, lg, xdPe, tp2 small scratch).
        const uint64_t hb_tok_e = ub >= tile_min_e ? (uint64_t)std::min(ub, std::max(tile_min_e - 1, SB_MAX)) : ub_u;
        const uint64_t hb_b = chk_mul(chk_mul((uint64_t)h.n_used, hb_tok_e),
                                      chk_mul((uint64_t)std::max((size_t)h.n_ff, xlane_floats(h.n_ff)), sizeof(float)));
        const uint64_t post_p_tok_floats = chk_add(
            chk_add(chk_mul(12u + (uint64_t)h.n_used, E_u), chk_add((uint64_t)h.gate_rank, (uint64_t)h.n_expert)),
            chk_add(chk_mul(2u, (uint64_t)h.n_used), chk_mul(4u, (uint64_t)ops::MIX_MAX)));
        const uint64_t xd_b = chk_mul(
            chk_mul(((ub_u + (uint64_t)MOE_TS - 1u) / (uint64_t)MOE_TS) * (uint64_t)MOE_TS, (uint64_t)XD_COLS),
            sizeof(float));
        const uint64_t max_nqa_e = chk_add(chk_mul(4u, (uint64_t)h.n_phys), 2u); // covers tab_inv + tab_sc (<= 4*n_phys+1 queries)
        const uint64_t mix_tab_b = chk_mul(chk_mul((uint64_t)(h.n_app + 1), ub_u), chk_mul(max_nqa_e, sizeof(float)));
        const uint64_t post_p_act_b = chk_add(
            chk_add(chk_add(chk_mul(ub_u, chk_mul(post_p_tok_floats, sizeof(float))), hb_b), chk_add(xd_b, mix_tab_b)),
            chk_add(chk_mul(cap_u, sizeof(float)), 256ull * 1024ull * 1024ull));
        // Loop pre-mix workspace (lmix_inv + lmix_sc + lmix_out) matching Engine ctor's exact INK_LOOP_PRE_TOK clamping.
        uint64_t lmix_b = 0;
        const bool loop_pre_on = !std::getenv("INK_LOOP_PRE") || std::atoi(std::getenv("INK_LOOP_PRE")) != 0;
        if (loop_pre_on && h.passes > 1 && h.loop_len() > 0) {
            const uint64_t loop_nq = chk_mul(4u, (uint64_t)h.loop_len());
            int lp_tok_est = 16;
            if (const char *e = std::getenv("INK_LOOP_PRE_TOK")) lp_tok_est = std::atoi(e);
            lp_tok_est = std::max(1, std::min(ub, lp_tok_est));
            const bool loop_sc_on = !std::getenv("INK_LOOP_SC") || std::atoi(std::getenv("INK_LOOP_SC")) != 0;
            const uint64_t sct = loop_sc_on ? ub_u : (uint64_t)lp_tok_est;
            const uint64_t lmix_inv_b = chk_mul(chk_mul(sct, (uint64_t)ops::MIX_MAX), sizeof(float));
            const uint64_t lmix_sc_b = chk_mul(chk_mul(sct, chk_mul(loop_nq, (uint64_t)ops::MIX_MAX)), sizeof(float));
            const uint64_t lmix_out_b = chk_mul(chk_mul(loop_nq, (uint64_t)lp_tok_est), chk_mul(E_u, sizeof(float)));
            lmix_b = chk_add(chk_add(lmix_inv_b, lmix_sc_b), lmix_out_b);
        }
        uint64_t draft_b = 0;
        if (with_drafter) {
            const uint64_t feat_b = chk_mul(chk_mul(4u, ub_u), chk_mul(E_u, sizeof(float)));
            uint64_t dsp_kv_b = 0;
            if (drafter_is_dspark) {
                const int wf_e = dspark_resolve_win_full(cap, ub);
                const uint64_t slots_e = dspark_full_kv_slots(cap, ub, wf_e);
                dsp_kv_b = chk_mul(chk_mul(2u, slots_e), chk_mul(kd, half_b));
            }
            draft_b = chk_add(chk_add((uint64_t)(0.8 * 1073741824.0), feat_b), dsp_kv_b);
        }
        out_reserve_b = (size_t)512ull * 1024ull * 1024ull;
        uint64_t tot = weights_b;
        for (uint64_t term : {nvsp_b, pre_p_exact_b, p_alloc_b, wmax_b, pv_b, post_p_act_b, lmix_b, draft_b, (uint64_t)out_reserve_b})
            tot = chk_add(tot, term);
        return (size_t)tot;
    }

    void tp2_attach(int rank, tp2m::Bridge *br, Engine *const *peers, int n_peers, std::shared_ptr<tp2m::AsyncErrState> async_st) {
        if (!br) throw std::invalid_argument("tp2_attach: null bridge");
        const int tw = br->tp_world;
        if (tw != 2 && tw != 4) throw std::invalid_argument("tp2_attach: bridge tp_world must be 2 or 4");
        if (rank < 0 || rank >= tw) throw std::invalid_argument("tp2_attach: rank out of range");
        if (!async_st) throw std::invalid_argument("tp2_attach: null async_st (attach latching queue before Engine setup)");
        if (rank == 0) {
            if (!peers || n_peers != tw - 1)
                throw std::invalid_argument("tp2_attach: rank 0 requires exactly tp_world - 1 peers");
            for (int i = 0; i < n_peers; ++i)
                if (!peers[i]) throw std::invalid_argument("tp2_attach: null peer pointer");
        } else {
            if (peers != nullptr || n_peers != 0)
                throw std::invalid_argument("tp2_attach: peer ranks require null peers and n_peers == 0");
        }
        if (tp2_rank >= 0) throw std::runtime_error("tp2_attach: already attached");
        if (tp2_slice_rank != rank || tp2_slice_world != tw || tp2_slice_cut != br->cut)
            throw std::runtime_error("tp2_attach: engine must be constructed with matching tp2_slice_rank, tp_world, and cut");
        if (!xmx || !xq || !xdense || !xq6 || !flash || !flash_dec || vld <= 0)
            throw std::runtime_error("tp2_attach: requires INK_XMX=1, INK_XMX_Q=1, INK_XMX_DENSE=1, INK_XMX_Q6=1, INK_FLASH=1, INK_FLASH_DEC=1, INK_VT=1");
        if (!tp2_full_attn_on || tp2_attn_cfg.tp_world != tw)
            throw std::runtime_error("tp2_attach: engine missing full-attn TP configuration");
        if (dump.on()) throw std::runtime_error("tp2_attach: INK_DUMP is not supported with INK_TP2/INK_TP4");
        if (split() || prev || next) throw std::runtime_error("tp2_attach: incompatible with INK_SPLIT");
        if (seqs.size() > 1) throw std::runtime_error("tp2_attach: incompatible with INK_SEQS > 1");
        const HParams &h = m.hp;
        if (h.n_expert != tp2m::NE_EXPERTS || h.n_used != tp2m::NU_SLOTS || h.n_conv != tp2m::CONV_W)
            throw std::runtime_error("tp2_attach: model shape unsupported (requires 128 experts, 8 used, conv_w=4)");
        if (h.n_embd < tp2m::E_MIN || h.n_embd > tp2m::E_MAX || (h.n_embd % 16) != 0)
            throw std::runtime_error("tp2_attach: unsupported n_embd");
        if (h.vocab_padded <= 0 || (h.vocab_padded % tw) != 0)
            throw std::runtime_error("tp2_attach: vocab_padded must be divisible by tp_world");
        const int chunk_v = h.vocab_padded / tw;
        const int64_t exp_out_rows = (rank > 0) ? (int64_t)chunk_v : (int64_t)h.vocab_padded;
        if (!m.output || !m.output.t || !m.output.p || m.output.rb == 0 ||
            m.output.t->n_dims != 2 || m.output.t->ne.size() != 4 ||
            m.output.t->ne[0] != (int64_t)h.n_embd || m.output.t->ne[2] != 1 || m.output.t->ne[3] != 1 ||
            m.output.t->rows() != exp_out_rows)
            throw std::runtime_error("tp2_attach: unexpected output.weight layout");
        if (br->chunk_vocab != chunk_v || (int64_t)(tw - 1) * (int64_t)chunk_v >= (int64_t)h.vocab || h.vocab > h.vocab_padded)
            throw std::runtime_error("tp2_attach: bridge chunk_vocab mismatch");
        const size_t y_elems = (size_t)SB_MAX * (size_t)h.n_embd;
        const size_t pf_elems = (size_t)tp2m::PF_CHUNK * (size_t)h.n_embd;
        for (int r = 0; r < tw; ++r) {
            for (int b = 0; b < 2; ++b) {
                if (br->h_y[r][b].size() < y_elems)
                    throw std::runtime_error("tp2_attach: bridge h_y staging buffer too small");
                if (br->h_y_pf[r][b].size() < pf_elems)
                    throw std::runtime_error("tp2_attach: bridge h_y_pf staging buffer too small");
                if (tw == 4) {
                    if (br->h_sum[r][b].size() < y_elems)
                        throw std::runtime_error("tp2_attach: bridge h_sum staging buffer too small");
                    if (br->h_sum_shared[b].size() < y_elems)
                        throw std::runtime_error("tp2_attach: bridge h_sum_shared staging buffer too small");
                    if (br->h_sum_pf[b].size() < pf_elems)
                        throw std::runtime_error("tp2_attach: bridge h_sum_pf staging buffer too small");
                }
            }
            if (r >= 1 && br->h_lg_peer[r].size() < (size_t)SB_MAX * (size_t)chunk_v)
                throw std::runtime_error("tp2_attach: bridge h_lg_peer staging buffer too small");
        }
        if (tp2_lg_rows < SB_MAX)
            throw std::runtime_error("tp2_attach: engine lg_rows smaller than SB_MAX");
        if (tp2_moe_floats < (size_t)T * (size_t)h.n_embd || tp2_rlog_floats < (size_t)T * (size_t)h.n_expert ||
            ob_bytes < (size_t)T * (size_t)h.n_embd * sizeof(float) || act_e_bytes < (size_t)T * (size_t)h.n_embd * sizeof(float))
            throw std::runtime_error("tp2_attach: engine moe/rlog/ob/act buffer extent too small");
        for (size_t ip = 0; ip < m.L.size(); ++ip) {
            if (m.L[ip].gate_up_s &&
                (!m.L[ip].gate_up_s.t || m.L[ip].gate_up_s.t->type != G_F32 || m.L[ip].gate_up_s.t->n_dims != 1 ||
                 m.L[ip].gate_up_s.t->ne.empty() || m.L[ip].gate_up_s.t->ne[0] != (int64_t)h.n_expert ||
                 ip >= mfo_escale_floats.size() || mfo_escale_floats[ip] < (size_t)tp2_e_lo + (size_t)tp2_ne_local))
                throw std::runtime_error("tp2_attach: gate_up_s scale shape/buffer invalid");
            if (m.L[ip].down_s &&
                (!m.L[ip].down_s.t || m.L[ip].down_s.t->type != G_F32 || m.L[ip].down_s.t->n_dims != 1 ||
                 m.L[ip].down_s.t->ne.empty() || m.L[ip].down_s.t->ne[0] != (int64_t)h.n_expert ||
                 ip >= xq_down_s_floats.size() || xq_down_s_floats[ip] < (size_t)h.n_expert))
                throw std::runtime_error("tp2_attach: down_s scale shape/buffer invalid");
            if (m.L[ip].exp_probs_b &&
                (!m.L[ip].exp_probs_b.t || m.L[ip].exp_probs_b.t->type != G_F32 || m.L[ip].exp_probs_b.t->n_dims != 1 ||
                 m.L[ip].exp_probs_b.t->ne.empty() || m.L[ip].exp_probs_b.t->ne[0] != (int64_t)h.n_expert ||
                 ip >= tp2_bias_floats.size() || tp2_bias_floats[ip] < (size_t)h.n_expert))
                throw std::runtime_error("tp2_attach: exp_probs_b bias shape/buffer invalid");
            if (tp2_is_full_phys((int)ip)) {
                const Layer &l = m.L[ip];
                if (!l.wo || l.wo.kind != K_Q8_0E || l.wo.w_bytes == 0 ||
                    !is_xe(l.wq.kind) || !is_xe(l.wk.kind) || !is_xe(l.wv.kind) || !is_xe(l.wgate.kind) ||
                    !is_xe(l.rel.kind) || l.sink.kind != K_BF16E ||
                    l.k_conv_proj.kind != K_BF16E || l.v_conv_proj.kind != K_BF16E ||
                    ip >= wo_conv_w_floats.size() || wo_conv_w_floats[ip] < (size_t)h.n_embd * (size_t)h.n_conv ||
                    !l.rel_bias || !l.rel_bias.t || l.rel_bias.t->type != G_F32 ||
                    l.rel_bias.t->n_dims != 2 || l.rel_bias.t->ne.size() != 4 ||
                    l.rel_bias.t->ne[0] != (int64_t)h.n_rel || l.rel_bias.t->ne[1] != (int64_t)h.rel_extent ||
                    l.rel_bias.t->ne[2] != 1 || l.rel_bias.t->ne[3] != 1 ||
                    d.owned_rem(l.rel_bias.p) < (size_t)h.n_rel * (size_t)h.rel_extent * sizeof(float) ||
                    d.owned_rem(l.q_clip.p) < (size_t)h.n_head * (size_t)h.head_dim * sizeof(float) ||
                    d.owned_rem(l.rel_clip.p) < (size_t)h.n_head * (size_t)h.n_rel * sizeof(float) ||
                    d.owned_rem(l.k_conv.p) < (size_t)h.n_head_kv * (size_t)h.head_dim * (size_t)h.n_conv * sizeof(float) ||
                    d.owned_rem(l.v_conv.p) < (size_t)h.n_head_kv * (size_t)h.head_dim * (size_t)h.n_conv * sizeof(float))
                    throw std::runtime_error("tp2_attach: full-attn physical layer weight layout/extent invalid");
            }
        }
        if (rank == 0) {
            int seen_cards[tp2m::TP_MAX] = {d.index, -1, -1, -1};
            for (int p = 0; p < n_peers; ++p) {
                Engine *peer = peers[p];
                const int pr = p + 1;
                for (int prev_i = 0; prev_i < pr; ++prev_i)
                    if (peer->d.index == seen_cards[prev_i])
                        throw std::runtime_error("tp2_attach: all TP ranks must be on distinct GPUs");
                seen_cards[pr] = peer->d.index;
                if (peer->tp2_rank != pr || peer->tp2_world != tw || peer->tp2 != br)
                    throw std::runtime_error("tp2_attach: attach all peer ranks 1..tp_world-1 before rank 0");
                if (peer->tp2_slice_rank != pr || peer->tp2_slice_world != tw || peer->tp2_slice_cut != tp2_slice_cut ||
                    peer->tp2_full_attn_on != tp2_full_attn_on ||
                    peer->tp2_attn_cfg.full_phys_mask != tp2_attn_cfg.full_phys_mask)
                    throw std::runtime_error("tp2_attach: peer slice configuration mismatch");
                if (peer->tp_shared_sum_on != tp_shared_sum_on)
                    throw std::invalid_argument("tp2_attach: peer tp_shared_sum_on mismatch (would desync barrier count)");
                if (peer->tp_nff_split_on != tp_nff_split_on || peer->tp2_nff_split != tp2_nff_split)
                    throw std::invalid_argument("tp2_attach: peer tp_nff_split mismatch");
                if (peer->tp_down_combine_on != tp_down_combine_on)
                    throw std::invalid_argument("tp2_attach: peer tp_down_combine_on mismatch");
                if (peer->df2_inj_gemv_on != df2_inj_gemv_on || peer->slm_gu_1bar_on != slm_gu_1bar_on ||
                    peer->mix_nopriv_on != mix_nopriv_on)
                    throw std::invalid_argument("tp2_attach: peer Win #56 flag mismatch");
                if (peer->tp_combine_all8_on != tp_combine_all8_on || peer->rms3_nopriv_on != rms3_nopriv_on)
                    throw std::invalid_argument("tp2_attach: peer Win #57 flag mismatch");
                if (peer->nvsp_partial_on != nvsp_partial_on || peer->mix_save_nopriv_on != mix_save_nopriv_on ||
                    peer->mix_dup_save_skip_on != mix_dup_save_skip_on || peer->apo_nopriv_on != apo_nopriv_on)
                    throw std::invalid_argument("tp2_attach: peer Win #58 flag mismatch");
                if (peer->wide_softcap_argmax_on != wide_softcap_argmax_on ||
                    peer->nvsp_scratch_on != nvsp_scratch_on)
                    throw std::invalid_argument("tp2_attach: peer Win #59 flag mismatch");
                if (peer->loop_mix_nopriv_on != loop_mix_nopriv_on)
                    throw std::invalid_argument("tp2_attach: peer loop_mix_nopriv_on mismatch");
                if (peer->tp2_down_comb_m23_on != tp2_down_comb_m23_on ||
                    peer->router_prob_fuse_on != router_prob_fuse_on ||
                    peer->ctl_down_direct_on != ctl_down_direct_on ||
                    peer->ffn_tail_fast_on != ffn_tail_fast_on ||
                    peer->ctl_out_norm_on != ctl_out_norm_on)
                    throw std::invalid_argument("tp2_attach: peer Win #60 flag mismatch");
                if (peer->nvgu_m1_k9_on != nvgu_m1_k9_on ||
                    peer->nvgu_m24_small_on != nvgu_m24_small_on ||
                    peer->mix_ctl_down_on != mix_ctl_down_on)
                    throw std::invalid_argument("tp2_attach: peer Win #61 flag mismatch");
                if (peer->nvdn_strip_tail_on != nvdn_strip_tail_on ||
                    peer->attn_prep_win_m18_on != attn_prep_win_m18_on ||
                    peer->router_m1_prob_fuse_on != router_m1_prob_fuse_on)
                    throw std::invalid_argument("tp2_attach: peer Win #62 flag mismatch");
                if (peer->T != T || peer->cap != cap || peer->tp2_lg_rows != tp2_lg_rows ||
                    peer->xmx != xmx || peer->xq != xq || peer->xdense != xdense || peer->xq6 != xq6 || peer->out_lane != out_lane ||
                    peer->xsmall3_slm_on != xsmall3_slm_on || peer->xsmall_q_slm_on != xsmall_q_slm_on ||
                    peer->xwo_g2_on != xwo_g2_on || peer->xdense_pipe_on != xdense_pipe_on ||
                    peer->prep_rt_long_on != prep_rt_long_on || peer->out_q6_on != out_q6_on ||
                    peer->router_ks5_on != router_ks5_on || peer->fxls_skip_xmx != fxls_skip_xmx ||
                    peer->m.hp.n_embd != h.n_embd || peer->m.hp.n_ff != h.n_ff ||
                    peer->m.hp.n_expert != h.n_expert || peer->m.hp.n_used != h.n_used ||
                    peer->m.hp.n_app != h.n_app || peer->m.hp.swa.size() != h.swa.size() ||
                    peer->m.hp.n_head != h.n_head || peer->m.hp.n_head_kv != h.n_head_kv || peer->m.hp.head_dim != h.head_dim ||
                    peer->m.hp.n_rel != h.n_rel || peer->m.hp.rel_extent != h.rel_extent ||
                    peer->m.hp.vocab != h.vocab || peer->m.hp.vocab_padded != h.vocab_padded ||
                    peer->m.output.view().kind != m.output.view().kind ||
                    peer->m.L.size() != m.L.size() || peer->gu_dec.size() != gu_dec.size() || peer->dn_dec.size() != dn_dec.size())
                    throw std::runtime_error("tp2_attach: rank 0 and peer engines differ in configuration");
                for (int il = 0; il < h.n_app; ++il)
                    if (peer->m.hp.phys(il) != h.phys(il) || peer->m.hp.swa[il] != h.swa[il])
                        throw std::runtime_error("tp2_attach: rank 0 and peer application schedules differ");
                for (size_t i = 0; i < gu_dec.size(); ++i)
                    if (gu_dec[i].kind != peer->gu_dec[i].kind || dn_dec[i].kind != peer->dn_dec[i].kind)
                        throw std::runtime_error("tp2_attach: rank 0 and peer expert layouts differ");
            }
            if (tp2_nff_split) {
                const nffsp::NffSplitPlan npl = nffsp::NffSplitPlan::make(nffsp::NffSplitCfg{h.n_ff, tw, 64});
                for (int r = 0; r < tw; ++r) {
                    const Engine *eng = (r == 0) ? this : peers[r - 1];
                    const nffsp::RankRange rr = npl.rank(r);
                    if (eng->tp2_nff_f0 != rr.f0 || eng->tp2_nff_local != rr.nff_loc ||
                        eng->tp2_e_lo != 0 || eng->tp2_e_hi != h.n_expert || eng->tp2_ne_local != h.n_expert)
                        throw std::invalid_argument("tp2_attach: rank n_ff-split partition mismatch");
                }
            }
        }
        tp2_async = std::move(async_st);
        tp2_sync();
        if (rank > 0) {
            prof.on = false;
            prof.clear();
        }
        tp2_y_local = d.alloc<float>(y_elems);
        tp2_y_peer = d.alloc<float>(y_elems);
        tp2_amx_val = d.alloc<float>((size_t)SB_MAX);
        if (!grp.sloc) grp.sloc = d.alloc<int32_t>(grp_slots_cap);
        tp2_out_sliced = (rank > 0);
        tp2_out_t = *m.output.t;
        tp2_out_t.ne[1] = chunk_v;
        tp2_out_t.bytes = (uint64_t)chunk_v * tp2_out_t.row_bytes();
        tp2_out_v = m.output.view();
        tp2_out_v.t = &tp2_out_t;
        tp2_out_v.p = m.output.p; // rank 0 owns [0, chunk_v); peers uploaded their own [rank*chunk_v, (rank+1)*chunk_v)
        tp2_out_valid = (rank < tw - 1) ? chunk_v : (h.vocab - rank * chunk_v);
        if (tp2_out_valid <= 0 || tp2_out_valid > chunk_v)
            throw std::runtime_error("tp2_attach: invalid tp2_out_valid");
        tp2_greedy_ready = false;
        tp2_rank = rank;
        tp2_world = tw;
        tp2 = br;
        for (int i = 0; i < tp2m::TP_MAX; ++i) tp2_peers[i] = nullptr;
        if (rank == 0) {
            tp2_peers[0] = this;
            for (int p = 0; p < n_peers; ++p) tp2_peers[p + 1] = peers[p];
        }
    }

    // Backwards-compatible 2-rank overload
    void tp2_attach(int rank, tp2m::Bridge *br, Engine *peer, std::shared_ptr<tp2m::AsyncErrState> async_st) {
        if (rank > 0 && peer != nullptr)
            throw std::invalid_argument("tp2_attach: peer rank must pass null peer");
        Engine *arr[1] = {peer};
        tp2_attach(rank, br, (rank == 0) ? arr : nullptr, (rank == 0) ? 1 : 0, std::move(async_st));
    }
#endif
    // INK_XL=0: matrix inputs in the plain layout only (else lane order where the producer writes it, gemv2.hpp)
    bool xl_on = !std::getenv("INK_XL") || std::atoi(std::getenv("INK_XL"));
    int dn_sgw = std::getenv("INK_DN_SGW") ? std::atoi(std::getenv("INK_DN_SGW")) : 1; // lane-order down: sub-groups per group
    bool split_on = !std::getenv("INK_SPLIT") || std::atoi(std::getenv("INK_SPLIT")); // gemv_split for few F32 rows
    int warm_wg = 12;
    int gu_sgw = std::getenv("INK_GU_SGW") ? std::atoi(std::getenv("INK_GU_SGW")) : 1; // gate|up pair kernel, one token (1 < 2 by ~0.5 us)
    uint32_t *warm_sink = nullptr;
    void warm_add(fz::WarmSet &s, const W &w) {
        if (!w || !w.p || !w.t) return;
        size_t nb = w.rb * (size_t)w.t->rows();
        if (is_xe(w.kind)) nb = std::min(nb, w.w_bytes);
        if (!nb) return;
        s.add(w.p, nb);
    }
    fz::WarmSet attn_in_set(int il) {
        const HParams &h = m.hp;
        fz::WarmSet s;
        if (il >= h.n_app) return s;
        const Layer &l = m.L[h.phys(il)];
        warm_add(s, l.wq); warm_add(s, l.wk); warm_add(s, l.wv);
        if (!h.swa[il]) { warm_add(s, l.k_conv_proj); warm_add(s, l.v_conv_proj); }
        warm_add(s, l.rel); warm_add(s, l.sink); warm_add(s, l.wgate);
        return s;
    }
    fz::Warm pend; // carried by the next mix_fused launch
    size_t warm_bytes = (size_t)3 << 20;
    // the attention input weights of the current application, warmed in turn by kernels before their product (now
    // the mix only: warm work-groups in the norms after it cost more than they saved, 2026-11-23)
    fz::WarmSet wsrc;
    size_t wcur = 0;
    fz::Warm take_warm(size_t bytes) {
        if (!warm_on || n_tok != 1 || wcur >= (size_t)64 << 20) return {};
        fz::Warm w{fz::warm_range(wsrc, wcur, bytes), warm_wg, warm_sink};
        wcur += bytes;
        if (!w.s.k) w.nwg = 0;
        return w;
    }
    int mix_nqa = 0, qi_out = -1;
    std::vector<int> qi_attn, qi_ffn;
    uint64_t *mix_qall = nullptr;
    float *tab_inv = nullptr, *tab_sc = nullptr;
    int slot_of(const float *p) const {
        for (size_t k = 0; k < lbuf.size(); ++k) if (lbuf[k] == p) return (int)k;
        return -1;
    }

#ifndef INK_WIDE_MULTI
    Engine(Device &dev, const GGUF &gg, const Weights &wt, int capacity, int ubatch = 512, bool every_logit = false,
           const std::map<std::string, WView> *views = nullptr, int app_lo = 0, int app_hi = -1,
           int tp2_slice_rank_ = -1, int tp2_slice_cut_ = tp2m::CUT_DEFAULT, int tp2_slice_world_ = 2)
#else
    Engine(Device &dev, const GGUF &gg, const Weights &wt, int capacity, int ubatch = 512, bool every_logit = false,
           const std::map<std::string, WView> *views = nullptr, int app_lo = 0, int app_hi = -1)
#endif
        : d(dev), g(gg), T(ubatch), cap(capacity), all_logits(every_logit) {
#ifdef INK_WIDE_MULTI
        wide_cfg = multi::wide_config_from_env(); // also validated by ink_run_multi before Device construction
#endif
        m.bind(g, wt, views);
        const HParams &h = m.hp;
#ifndef INK_WIDE_MULTI
        if (tp2_slice_rank_ >= 0) {
            if (tp2_slice_world_ != 2 && tp2_slice_world_ != 4)
                throw std::invalid_argument("engine: invalid tp2_slice_world");
            if (tp2_slice_rank_ >= tp2_slice_world_)
                throw std::invalid_argument("engine: invalid tp2_slice_rank");
            if (tp2_slice_world_ == 2) {
                if (tp2_slice_cut_ < 1 || tp2_slice_cut_ >= tp2m::NE_EXPERTS)
                    throw std::invalid_argument("engine: invalid tp2_slice_cut");
            } else {
                if (tp2_slice_cut_ != tp2m::NE_EXPERTS / 4)
                    throw std::invalid_argument("engine: TP=4 requires tp2_slice_cut=32");
            }
            if (h.n_expert != tp2m::NE_EXPERTS || h.n_used != tp2m::NU_SLOTS || h.n_conv != tp2m::CONV_W)
                throw std::runtime_error("engine: TP sliced weights require 128 experts, 8 used, conv_w=4");
            tp2_slice_rank = tp2_slice_rank_;
            tp2_slice_world = tp2_slice_world_;
            tp2_slice_cut = tp2_slice_cut_;
            if (tp_nff_split_on && tp2_nff_split_eligible(h, tp2_slice_world)) {
                const nffsp::NffSplitPlan npl = nffsp::NffSplitPlan::make(nffsp::NffSplitCfg{h.n_ff, tp2_slice_world, 64});
                const nffsp::RankRange rr = npl.rank(tp2_slice_rank);
                tp2_nff_split = true;
                tp2_nff_f0 = rr.f0;
                tp2_nff_local = rr.nff_loc;
                tp2_e_lo = 0;
                tp2_e_hi = h.n_expert;
                tp2_ne_local = h.n_expert;
            } else {
                tp2_nff_split = false;
                tp2_nff_f0 = 0;
                tp2_nff_local = 0;
                if (tp2_slice_world == 2) {
                    tp2_e_lo = (tp2_slice_rank == 0) ? 0 : tp2_slice_cut;
                    tp2_e_hi = (tp2_slice_rank == 0) ? tp2_slice_cut : tp2m::NE_EXPERTS;
                } else {
                    tp2_e_lo = tp2_slice_rank * tp2_slice_cut;
                    tp2_e_hi = (tp2_slice_rank + 1) * tp2_slice_cut;
                }
                tp2_ne_local = tp2_e_hi - tp2_e_lo;
            }
            tp2_attn_cfg = tp2_full_attn_cfg(h, tp2_slice_world);
            tp2_full_attn_on = true;
        }
        const int nff_wt_init = (tp2_slice_rank >= 0 && tp2_nff_split) ? tp2_nff_local : h.n_ff;
#else
        const int nff_wt_init = h.n_ff;
#endif
        a0 = app_lo;
        a1 = app_hi < 0 ? h.n_app : app_hi;
        if (a0 < 0 || a1 > h.n_app || a0 >= a1) throw std::runtime_error("engine: applications " + std::to_string(a0) + " to " + std::to_string(a1));
#ifdef INK_WIDE_MULTI
        const int ns_topology = multi::parse_seq_count(std::getenv("INK_SEQS"));
        multi::validate_admission(ns_topology, T);
        if (ns_topology > 1 && split()) {
            multi::validate_split_wide_admission(ns_topology, T);
            multi::validate_split_wide_stage(a0, a1, h.n_app, ns_topology, d.index);
            multi::validate_split_wide_switches(multi::split_wide_switches_from_env());
        }
#endif
        if (split()) { // the layers it does not run lose their weights (the upload left them off: unused_tensor)
            if (!views) throw std::runtime_error("engine: a split needs the planar layout");
            const auto need = layers_of(h, a0, a1);
            for (int ip = 0; ip < h.n_phys; ++ip) {
                if (need[ip]) continue;
                const W aq = m.L[ip].attn_res_query, fq = m.L[ip].ffn_res_query;
                m.L[ip] = Layer{};
                m.L[ip].attn_res_query = aq;
                m.L[ip].ffn_res_query = fq;
            }
            if (a1 < h.n_app) m.output = W{};
        }
        if (a0 == 0 && !m.tok_embd.p) { // the embedding table stays in host memory (embed())
            const Tensor &t = *m.tok_embd.t;
            if (t.ne[0] % 32) throw std::runtime_error("engine: embedding rows must hold whole blocks of 32");
            embd_tab.resize(t.bytes);
            g.read_at(embd_tab.data(), t.bytes, g.data_off + t.off);
        }
        const size_t E = (size_t)h.n_embd * T, QD = (size_t)h.n_head * h.head_dim * T;
        const int kd = h.n_head_kv * h.head_dim;
        const size_t KD = (size_t)kd * T;
        Kc.resize(h.n_app); Vc.resize(h.n_app);
        if (!std::getenv("INK_VT") || std::atoi(std::getenv("INK_VT"))) vld = (cap + 15) / 16 * 16;
        // windowed applications keep a ring of ring_w positions (slot = position & (ring_w - 1)): a step reads at most
        // window + T - 1 keys plus the rounding down to a block of PVB, so ring_w >= window + T + PVB holds them all
        // (INK_RING=0: every cache holds the whole context)
        ring_w = PVB_RING_MIN;
        while (ring_w < h.n_swa + T + fz::PVB) ring_w <<= 1;
        const bool ring = vld && !(std::getenv("INK_RING") && !std::atoi(std::getenv("INK_RING"))) && ring_w < cap;
        kvl.assign(h.n_app, vld); kmask.assign(h.n_app, 0x7fffffff);
#ifdef INK_WIDE_MULTI
        const int ns_for_ring = multi::parse_seq_count(std::getenv("INK_SEQS"));
        multi::validate_admission(ns_for_ring, T); // policy input is validated before the first K/V allocation
        int local_swa = 0;
        for (int a = a0; a < a1; ++a) local_swa += h.swa[a] != 0;
        const int local_full = (a1 - a0) - local_swa;
        const uint64_t aligned_cap = (uint64_t)(vld ? vld : cap);
        multi::Ring9Memory ring9_mem;
        // The live-free query has already paid for d.allocated; add those resident bytes back before pricing their
        // calibrated final layout. External consumption stays deducted. At pre-upload admission d.allocated is zero.
        ring9_mem.available_bytes = multi::checked_add((uint64_t)d.free_mem(), (uint64_t)d.allocated);
        ring9_mem.resident_bytes = d.allocated;
        if (h.n_app == 48) // calibrated resident weights + repacks/padded arenas; split uses the limiting tail on both stages
            ring9_mem.resident_bytes = std::max<uint64_t>(ring9_mem.resident_bytes, split() ? 11706444800ull : 15329512448ull);
        ring9_mem.fixed_bytes = multi::phase1a_fixed_bytes(ns_for_ring, cap, T);
        ring9_mem.repack_peak_bytes = multi::RING9_REPACK_PEAK_BYTES;
        ring9_mem.full_kv_per_slot = multi::checked_mul((uint64_t)local_full,
            multi::checked_mul((uint64_t)kd * sizeof(sycl::half), multi::checked_add((uint64_t)cap, aligned_cap)));
        const uint64_t full_swa_k = multi::align_up_u64(
            multi::checked_mul((uint64_t)cap, (uint64_t)kd * sizeof(sycl::half)), 4096ull);
        const uint64_t full_swa_v = multi::align_up_u64(
            multi::checked_mul(aligned_cap, (uint64_t)kd * sizeof(sycl::half)), 4096ull);
        ring9_mem.full_swa_kv_per_slot = multi::checked_mul((uint64_t)local_swa,
            multi::checked_add(full_swa_k, full_swa_v));
        ring9_mem.convolution_per_slot = multi::checked_mul((uint64_t)2 * h.n_app * sizeof(float),
            multi::checked_mul((uint64_t)(2 * kd + 2 * h.n_embd), (uint64_t)(h.n_conv - 1)));
        ring9_mem.swa_bytes_per_position = multi::checked_mul((uint64_t)local_swa, (uint64_t)2 * kd * sizeof(sycl::half));
        const bool tight_valid = multi::ring9_geometry_valid(ring, T, ring_w, h.n_swa);
        const multi::Ring9Estimate ring9_estimate = multi::estimate_ring9(ns_for_ring, ring9_mem, ring ? ring_w : 0, tight_valid);
        const std::string standard_headroom = multi::ring9_headroom(ring9_estimate, false);
        const std::string tight_headroom = multi::ring9_headroom(ring9_estimate, true);
        std::fprintf(stderr, "[ring9] card %d seqs=%d ctx=%d T=%d fit=%s standard R=%d headroom=%s B (%.3Lf GiB), "
                             "tight R=1152 headroom=%s B (%.3Lf GiB), reserve=%.3f GiB, repack peak=%.3f GiB\n",
                     d.index, ns_for_ring, cap, T, ring9_estimate.fit == multi::Ring9Fit::Fits ? "fits" : "no_fit",
                     ring_w, standard_headroom.c_str(),
                     ((long double)ring9_estimate.available_bytes - (long double)ring9_estimate.standard_total) / (long double)multi::GIB,
                     tight_headroom.c_str(),
                     ((long double)ring9_estimate.available_bytes - (long double)ring9_estimate.ring9_total) / (long double)multi::GIB,
                     ring9_mem.required_free_bytes / (double)multi::GIB, ring9_mem.repack_peak_bytes / (double)multi::GIB);
        ring9_active = wide_cfg.ring9 == multi::Ring9Mode::On ||
                       (ns_for_ring > 1 && multi::plan_ring9(wide_cfg.ring9, ring9_estimate));
        ring9.assign(h.n_app, 0);
        if (ring9_active) {
            multi::validate_effective_ring9(true, ring, T, ring_w, h.n_swa);
            stK = d.alloc_aligned<sycl::half>(32, (size_t)swa9::STAGE * kd);
            stV = d.alloc_aligned<sycl::half>(32, (size_t)swa9::STAGE * kd);
        }
        multi::SwaSlabPlan swa_slab;
        if (ns_for_ring > 1) {
            std::vector<uint64_t> kb(h.n_app, 0), vb(h.n_app, 0);
            std::vector<char> local(h.n_app, 0);
            for (int a = a0; a < a1; ++a) if (h.swa[a]) {
                const bool r9 = ring9_active && ring;
                const bool r = ring;
                local[a] = 1;
                kb[a] = multi::checked_mul((uint64_t)(r9 ? swa9::RING : (r ? ring_w : cap)), (uint64_t)kd * sizeof(sycl::half));
                vb[a] = multi::checked_mul((uint64_t)(r9 ? swa9::RING : (r ? ring_w : (vld ? vld : cap))),
                                           (uint64_t)kd * sizeof(sycl::half));
            }
            swa_slab = multi::plan_swa_slab(kb, vb, local);
        }
        auto carve_swa = [&](std::vector<sycl::half *> &kk, std::vector<sycl::half *> &vv) {
            if (!swa_slab.bytes) return;
            sycl::half *base = d.alloc_aligned<sycl::half>(4096, swa_slab.bytes / sizeof(sycl::half));
            for (int a = a0; a < a1; ++a) if (swa_slab.slices[a].present) {
                kk[a] = base + swa_slab.slices[a].k_offset / sizeof(sycl::half);
                vv[a] = base + swa_slab.slices[a].v_offset / sizeof(sycl::half);
            }
        };
        if (ns_for_ring > 1) carve_swa(Kc, Vc);
#endif
        for (int a = 0; a < h.n_app; ++a) {
            const bool r = ring && h.swa[a];
#ifdef INK_WIDE_MULTI
            const bool r9 = ring9_active && r;
            ring9[a] = r9;
            if (r9) { kvl[a] = swa9::RING; kmask[a] = swa9::RING - 1; }
            else if (r) { kvl[a] = ring_w; kmask[a] = ring_w - 1; }
            if (a < a0 || a >= a1) { Kc[a] = Vc[a] = nullptr; continue; } // (the other engine's application)
            if (ns_for_ring > 1 && h.swa[a]) continue; // already carved from this slot's one contiguous SWA slab
            Kc[a] = r9 ? d.alloc_aligned<sycl::half>(32, (size_t)swa9::RING * kd)
                       : d.alloc<sycl::half>((size_t)(r ? ring_w : cap) * kd);
            Vc[a] = r9 ? d.alloc_aligned<sycl::half>(32, (size_t)swa9::RING * kd)
                       : d.alloc<sycl::half>((size_t)(r ? ring_w : (vld ? vld : cap)) * kd);
#else
            if (r) { kvl[a] = ring_w; kmask[a] = ring_w - 1; }
            if (a < a0 || a >= a1) { Kc[a] = Vc[a] = nullptr; continue; } // (the other engine's application)
            const int kd_a = (tp2_full_attn_on && !h.swa[a]) ? (kd / tp2_slice_world) : kd;
            Kc[a] = d.alloc<sycl::half>((size_t)(r ? ring_w : cap) * kd_a);
            Vc[a] = d.alloc<sycl::half>((size_t)(r ? ring_w : (vld ? vld : cap)) * kd_a);
#endif
        }
        conv_n = (2 * kd + 2 * h.n_embd) * (h.n_conv - 1);
        conv = d.alloc_zero<float>((size_t)2 * conv_n * h.n_app);
        {   // the other sequences' state (INK_SEQS), sized as the engine's own, before the buffers that take what is left
            const int ns = std::getenv("INK_SEQS") ? std::max(1, std::atoi(std::getenv("INK_SEQS"))) : 1;
#ifdef INK_WIDE_MULTI
            multi::validate_admission(ns, T);
            (void)multi::checked_routed_slots(T, h.n_used);
            if (!multi::phase1a_ring_supported(ring_w)) throw std::runtime_error("engine: wide multi needs a power-of-two ring");
#else
            if (ns > SB_MAX) throw std::runtime_error("engine: INK_SEQS is at most " + std::to_string(SB_MAX));
#endif
#ifndef INK_WIDE_MULTI
            if (ns > 1 && split()) throw std::runtime_error("engine: INK_SEQS with a split");
#endif
            seqs.resize(ns);
            for (int s = 1; s < ns; ++s) {
                SeqState &q = seqs[s];
                q.Kc.resize(h.n_app); q.Vc.resize(h.n_app);
#ifdef INK_WIDE_MULTI
                carve_swa(q.Kc, q.Vc);
#endif
                for (int a = 0; a < h.n_app; ++a) {
#ifdef INK_WIDE_MULTI
                    if (a < a0 || a >= a1) { q.Kc[a] = q.Vc[a] = nullptr; continue; } // no remote K/V on this stage
                    if (h.swa[a]) continue; // local SWA K/V are slices of q's one Device-owned slab
                    q.Kc[a] = d.alloc<sycl::half>((size_t)cap * kd);
                    q.Vc[a] = d.alloc<sycl::half>((size_t)(vld ? vld : cap) * kd);
#else
                    const bool r = kmask[a] != 0x7fffffff;
                    q.Kc[a] = d.alloc<sycl::half>((size_t)(r ? ring_w : cap) * kd);
                    q.Vc[a] = d.alloc<sycl::half>((size_t)(r ? ring_w : (vld ? vld : cap)) * kd);
#endif
                }
                q.conv = d.alloc_zero<float>((size_t)2 * conv_n * h.n_app);
            }
#ifdef INK_WIDE_MULTI
            // Live rows plus the ring9 slot table. MAX_SEQS, not Engine::SB_MAX (8): step_rows accepts 32 rows.
            mrow_dev = d.alloc<fz::SeqRow>((size_t)2 * h.n_app * multi::MAX_SEQS);
            mrow_host.resize((size_t)2 * h.n_app * multi::MAX_SEQS);
#else
            if (ns > 1) {
                mrow_dev = d.alloc<fz::SeqRow>((size_t)h.n_app * SB_MAX);
                mrow_host.resize((size_t)h.n_app * SB_MAX);
            }
#endif
        }
        ids = d.alloc<int32_t>(T);
        lbuf.assign(h.n_app + 1, nullptr);
        {   // a split's engine: only the rows it writes and the ones it reads from the other engine's applications
            std::vector<bool> use(h.n_app + 1, !split());
            if (split()) {
                for (int k = a0; k <= a1; ++k) use[k] = true;
                for (int k : carry_slots(h, a0)) use[k] = true;
                if (a0 == 0) use[0] = true;
            }
            for (size_t k = 0; k < lbuf.size(); ++k) if (use[k]) lbuf[k] = d.alloc<float>(E);
        }
        mixb = d.alloc<float>(3 * E);
        for (auto &p : inp) p = d.alloc<float>(E);
        for (auto &p : msg) p = d.alloc<float>(E);
        for (auto &p : mm2) p = d.alloc<float>(2 * E);
        Q = d.alloc<float>(QD); att = d.alloc<float>(QD); gate = d.alloc<float>(QD);
        Kr = d.alloc<float>(KD); Vr = d.alloc<float>(KD); Kx = d.alloc<float>(KD); Vx = d.alloc<float>(KD);
        dynK = d.alloc<float>((size_t)T * h.n_head_kv * h.n_conv); dynV = d.alloc<float>((size_t)T * h.n_head_kv * h.n_conv);
        R = d.alloc<float>((size_t)h.n_rel * h.n_head * T); Rc = d.alloc<float>((size_t)h.n_rel * h.n_head * T);
        sinks = d.alloc<float>((size_t)h.n_head * T);
        // the relative-bias table: only steps below the attention tiles (att_tile) write and read it (the tiles compute
        // the bias in place), so it holds att_tile - 1 tokens (at least SB_MAX) when the tiles can run (48 MiB less at
        // 512-token steps)
        if (const char *e = std::getenv("INK_ATT_TILE")) att_tile = std::atoi(e);
        const bool tile_shape = att_tile > 0 && vld > 0 && h.n_head == 3 * h.n_head_kv && h.n_rel == 16;
        const size_t tab_tok = tile_shape ? (size_t)std::min(T, std::max(att_tile - 1, SB_MAX)) : (size_t)T;
#ifdef INK_WIDE_MULTI
        tab = d.alloc<float>((size_t)h.rel_extent * h.n_head * std::max(tab_tok, seqs.size()));
#else
        tab = d.alloc<float>((size_t)h.rel_extent * h.n_head * tab_tok);
#endif
        if (const char *e = std::getenv("INK_FLASH")) flash = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_FLASH_MIN")) flash_min = std::atoi(e);
        if (const char *e = std::getenv("INK_FLASH_DEC")) flash_dec = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_FLASH_LEAN")) flash_lean = std::atoi(e) != 0;
        // long contexts: 8 rows (a check of 5-8 tokens reads the keys and values once; 0.75 KB per position), past 480K
        // positions 4 (0.4 KB; a 5-8 token check takes two launches)
        dec_rows = cap <= 131072 ? 16 : cap <= 491520 ? 8 : 4;
        if (const char *e = std::getenv("INK_DEC_ROWS")) dec_rows = std::max(1, std::min(16, std::atoi(e)));
#ifdef INK_WIDE_MULTI
        // Default wide allocations cover every configured slot. An explicit INK_DEC_ROWS is a memory budget;
        // the full-attention row-group fallback then keeps decode batched up to that bound.
        if (!std::getenv("INK_DEC_ROWS") && seqs.size() > SB_MAX) dec_rows = std::max(dec_rows, (int)seqs.size());
#endif
        // past 491,520 positions the buffer holds one row of the context (INK_DEC_MEM rows; 0.1 KB per position), but a
        // check of 2-8 tokens still reads the keys and values once: it goes through the buffer in chunks of whole
        // 128-block groups, the fold's state carried between them (attn_flash_sum b0 / st), the same values
        // (INK_DEC_CHUNK=0: 4 rows of the context, a 5-8 token check in two launches of 4 rows, as before)
        dec_mem = dec_rows;
        if (dec_rows < 8 && (!std::getenv("INK_DEC_CHUNK") || std::atoi(std::getenv("INK_DEC_CHUNK")))) {
            dec_rows = 8;
            if (!std::getenv("INK_DEC_ROWS")) dec_mem = 1;
            if (const char *e = std::getenv("INK_DEC_MEM")) dec_mem = std::max(1, std::min(8, std::atoi(e)));
        }
        // P's row stride: the window (the windowed kernels store column j - lo of each row) when the layers without a
        // window keep their scores in local memory, else the context (their rows store column j)
        const bool p_win = flash && flash_dec && h.n_swa > 0;
        ldp = p_win ? (h.n_swa + 15) / 16 * 16 : cap;
        xmx = true; // default since 2026-11-25 (baseline v5); INK_XMX=0: the FP32 expert kernels (baseline v4)
        if (const char *e = std::getenv("INK_XMX")) xmx = std::atoi(e) != 0;
        xdense = true; // default since 2026-11-26 (baseline v6); INK_XMX_DENSE=0: the FP32 dense kernels (baseline v5)
        if (const char *e = std::getenv("INK_XMX_DENSE")) xdense = std::atoi(e) != 0;
        xq6 = xdense;
        if (const char *e = std::getenv("INK_XMX_Q6")) xq6 = xdense && std::atoi(e) != 0;
        xq = xmx; // default since 2026-11-26 (baseline v8); INK_XMX_Q=0: the FP32 kernels for layers 20-23's experts (baseline v7)
        if (const char *e = std::getenv("INK_XMX_Q")) xq = xmx && std::atoi(e) != 0;
        tile_min = (int)parse_env_clamped_long("INK_TILE_MIN", 128L, 0L, (long)T + 1L);
        if (xmx) { // the matrix-engine experts' input and activation parts; Xt / Ht (the other experts' tiles, floats) share them
            xch = (int)parse_env_clamped_long("INK_XMX_CHUNK", (long)T, (long)(SB_MAX + 1), (long)T);
            const int tx = std::max(std::min(xch, T), SB_MAX), tb = MoeGroups::max_tiles(h.n_expert, tx * h.n_used);
            const size_t tbo = T >= tile_min ? (size_t)MoeGroups::max_tiles(h.n_expert, T * h.n_used) : 0;
            xnp = (std::max((size_t)tb * 3 * MOE_TS * h.n_embd, tbo * MOE_TS * h.n_embd * 2) + 127) / 128 * 128;
            xnh = (std::max((size_t)tb * 3 * MOE_TS * nff_wt_init, tbo * MOE_TS * nff_wt_init * 2) + 127) / 128 * 128;
        }
        { // score rows (a multiple of 16, at least 16, at most T): as many as fit INK_P_MB MiB if set; else as many as fit
            // 512 MiB, or more, up to INK_P_ROWS (default 256), while the card keeps INK_P_FREE_GB (default 6) GiB for the
            // allocations after this one and the drafter. Long prompts then run their attention in fewer, larger chunks
            // (the keys and values read fewer times; from 128 rows P.V needs no block parts), the same values
            const double row_b = (double)ldp * h.n_head * 4.0;
            long rows;
            if (const char *e = std::getenv("INK_P_MB")) rows = (long)(std::atof(e) * 1048576.0 / row_b);
            else {
                const long want = parse_env_clamped_long("INK_P_ROWS", 256L, 0L, (long)T);
                const double keep_gb = std::getenv("INK_P_FREE_GB") ? std::atof(std::getenv("INK_P_FREE_GB")) : 6.0;
                const double keep = (std::isfinite(keep_gb) ? keep_gb : 6.0) * 1073741824.0;
                const double room = (double)d.limit() - (double)d.allocated - keep;
                const long room_rows = room > 0.0 ? (long)std::min<double>(room / row_b, (double)T) : 0L;
                rows = std::max((long)(512.0 * 1048576.0 / row_b), std::min(want, room_rows));
            }
            prow = (int)std::min<long>(T, std::max<long>(16, rows / 16 * 16));
        }
        p_floats = (size_t)ldp * h.n_head * prow;
        if (h.n_swa > 0 && T >= 16 && fz::win_tile_mt() > 0) { // attn_win_tile's slices: one launch per step
            const int mt = fz::win_tile_mt(), span = (h.n_swa + mt + 14 + 15) / 16 * 16;
            p_floats = std::max(p_floats, (size_t)((T + mt - 1) / mt) * mt * h.n_head * span);
        }
        // P holds the attention scores; the expert part of a layer (after the attention, in the same queue) uses the same
        // memory for xP / xHp when INK_XMX is on (no kernel of one part runs during the other): its size is the larger
        // and so do the dense matrices' input parts (INK_XMX_DENSE; before the scores and after them in each layer)
        // (and INK_XMX_Q's block sums past xP / xHp: no memory of their own when the scores are larger, as at long context)
        size_t xqx = 0, xqg = 0;
        if (xq) {
            const int tx = std::max(std::min(xch, T), SB_MAX);
            xqx = ((size_t)std::max(T, 1) * (h.n_embd / 32) + 63) / 64 * 64;
            xqg = ((size_t)MoeGroups::max_tiles(h.n_expert, tx * h.n_used) * (h.n_embd / 32) * 16 + 63) / 64 * 64;
        }
#ifdef INK_WIDE_MULTI
        const int wide_kmax = T >= 9 ? multi::checked_routed_slots(std::min(T, xw::TOK_MAX), h.n_used) : 0;
        const size_t wide_moe_bytes = (xmx && wide_cfg.wide_moe && T >= 9)
            ? xw::wide_scratch_layout(h.n_expert, wide_kmax, h.n_embd, h.n_ff).total : 0;
        const size_t wide_q_bytes = (xq && wide_cfg.wide_xq && T >= 9)
            ? xqw::scratch_layout(h.n_expert, wide_kmax, h.n_embd, h.n_ff).total : 0;
        const size_t xdense_floats = xdense ? (size_t)((T + 63) / 64 * 64) * 3 * XE_COLS / 2 : (size_t)0;
        const multi::WidePScratch p_plan = multi::plan_wide_p_scratch(
            xq, p_floats, xdense_floats, xnp, xnh, xqx, xqg, wide_moe_bytes, wide_q_bytes);
        p_alloc_floats = p_plan.p_alloc_floats;
        P = d.alloc_aligned<float>(256, p_alloc_floats);
#else
        P = d.alloc_aligned<float>(256, std::max({p_floats, (xnp + xnh) / 2 + xqx + xqg, xdense ? (size_t)((T + 63) / 64 * 64) * 3 * XE_COLS / 2 : (size_t)0}));
        if (xq) { xqX = P + (xnp + xnh) / 2; xqXG = xqX + xqx; xqX_floats = xqx; }
#endif
        if (xdense) xdP = reinterpret_cast<uint16_t *>(P); // (xdPe and the Q8E / BFE work: last, see the end of the constructor)
        nsgmax = ldp / 16 + 2;
        // rows: 16 (writing steps) or the score rows (prompt tiles of layers without a window, INK_TILE_SM)
        wmax = d.alloc<float>((size_t)std::max(16, prow) * h.n_head * nsgmax);
        pinv = d.alloc<float>((size_t)std::max(16, prow) * h.n_head);
        pmaxb = d.alloc<float>((size_t)std::max(16, prow) * h.n_head);
        pv_rows = cap > 32768 ? std::max(16, std::min(prow, 64)) : 16;
        if (std::getenv("INK_PV_ROWS"))
            pv_rows = (int)(parse_env_clamped_long("INK_PV_ROWS", (long)pv_rows, 16L, (long)prow) / 16L * 16L);
        { // block parts: rows x heads x blocks (attn_flash_dec: dec_rows rows of the whole context; the windowed layers'
            // P.V: pv_rows or 16 rows of a window's blocks); without p_win every path may take pv_rows of the context
            const size_t r16 = (size_t)std::max(16, pv_rows), ctx_b = (size_t)(cap / fz::PVB + 2);
            // chunked checks: the buffer rounded up to whole pieces of dec_rows rows x 128 blocks, so a check of
            // dec_rows tokens takes ceil(context / piece) pieces (515K, 8 tokens: 8 pieces of 512 blocks, not 11 of 384)
            size_t dm_b = (size_t)dec_mem * ctx_b;
            if (dec_rows > dec_mem) dm_b = (dm_b + (size_t)dec_rows * 128 - 1) / ((size_t)dec_rows * 128) * ((size_t)dec_rows * 128);
            const size_t pr_n = p_win ? std::max(dm_b, r16 * ((ldp + r16) / fz::PVB + 3)) : r16 * ctx_b;
            const size_t ml_n = p_win ? dm_b : r16 * ctx_b;
            pvpart = d.alloc<float>(pr_n * h.n_head * h.head_dim);
            pml = d.alloc<float>(ml_n * h.n_head * 2);
            dec_cap = std::min(pr_n, ml_n);
            if (dec_rows > dec_mem) fst = d.alloc<float>((size_t)dec_rows * h.n_head * (h.head_dim + 2));
        }
        if (vld == 0 || h.n_head != 3 * h.n_head_kv) // the block-order P.V reads the transposed cache, 3 heads per KV head
            throw std::runtime_error("engine: INK_VT=0 and head groups other than 3 are not supported");
        ob = d.alloc<float>(E); attn_out = d.alloc<float>(E); ffn_inp = d.alloc<float>(E); fx = d.alloc<float>(E);
        ctl_h = d.alloc<float>(2 * E); ctl_z = d.alloc<float>((size_t)h.gate_rank * T);
        ctl_g = d.alloc<float>(E); ctl_f = d.alloc<float>(E); ctl_y = d.alloc<float>(E);
        rlog = d.alloc<float>((size_t)h.n_expert * T);
#ifndef INK_WIDE_MULTI
        rprob = d.alloc<float>((size_t)SB_MAX * (size_t)rgo::NE);
        rscore = d.alloc<float>((size_t)SB_MAX * (size_t)rgo::NE);
#endif
        eids = d.alloc<int32_t>((size_t)h.n_used * T); wts = d.alloc<float>((size_t)h.n_used * T);
        // the SITU outputs of steps below the expert tiles (the tiles keep theirs in Ht): tile_min - 1 tokens (at least
        // SB_MAX) when the tiles can run (18 MiB less at 512-token steps)
        const size_t hb_tok = T >= tile_min ? (size_t)std::min(T, std::max(tile_min - 1, SB_MAX)) : (size_t)T;
        hb = d.alloc<float>((size_t)h.n_used * hb_tok * std::max((size_t)nff_wt_init, xlane_floats(nff_wt_init)));
        yk = d.alloc<float>((size_t)h.n_used * T * h.n_embd);
        moe = d.alloc<float>(E); ffn_out = d.alloc<float>(E);
        fin = d.alloc<float>(E);
        {   // log-scaled positions (inkling2.cpp:339-345) for every position, as the reference computes them in F32
            std::vector<float> tv(cap);
            for (int p = 0; p < cap; ++p) {
                float x = (float)p * 1.0f + 1.0f;
                x = x * (1.0f / (float)h.log_floor);
                x = std::log(std::max(x, 1.0f));
                tv[p] = x * h.log_alpha + 1.0f;
            }
            tau_all = d.alloc<float>(cap);
            d.put(tau_all, tv.data(), cap);
        }
        next_id = d.alloc<int32_t>(1);
        grp.alloc(d, h.n_expert, T * h.n_used);
        grp_tiles_cap = (size_t)MoeGroups::max_tiles(h.n_expert, T * h.n_used);
        grp_slots_cap = (size_t)T * (size_t)h.n_used;
        if (xmx) {
            const int tx = std::max(std::min(xch, T), SB_MAX);
            const size_t np = xnp;
            xP = reinterpret_cast<uint16_t *>(P);
            xHp = xP + xnp;
            const int km = SB_MAX * h.n_used, ngu = (h.n_embd / 16 + xm::SEG - 1) / xm::SEG, ndn = (nff_wt_init / 16 + xm::SEG - 1) / xm::SEG;
            xpp = (size_t)(km + 8) * h.n_embd; xhpp = (size_t)(km + 8) * nff_wt_init;
            // the segment sums (steps of 2-8 tokens) in xP past those steps' input parts, which leave the rest unused
            const size_t nsf = std::max((size_t)km * ngu * SB_MAX * 2 * nff_wt_init, (size_t)km * ndn * SB_MAX * h.n_embd);
            const size_t soff = (3 * xpp + 127) / 128 * 128;
            xS = np > soff && (np - soff) * 2 >= nsf * 4 ? reinterpret_cast<float *>(xP + soff) : d.alloc<float>(nsf);
            xS_floats = nsf;
            xP_u16 = (size_t)3 * xpp;
            xHp_u16 = (size_t)3 * xhpp;
            grp.sloc = d.alloc<int32_t>((size_t)T * h.n_used);
            xst.alloc(d, h.n_expert, tx * h.n_used, 4);
            xst_cap = (size_t)xm::Super::bound(h.n_expert, tx * h.n_used, 4);
            std::vector<int32_t> iota(h.n_used), ones(h.n_used, 1), loc(h.n_used);
            for (int i = 0; i < h.n_used; ++i) { iota[i] = i; loc[i] = i << 4; }
            x1.slots = d.alloc<int32_t>(h.n_used); x1.tile_s0 = d.alloc<int32_t>(h.n_used); x1.tile_n = d.alloc<int32_t>(h.n_used);
            x1.ntiles = d.alloc<int32_t>(1); x1.sloc = d.alloc<int32_t>(h.n_used);
            d.put(x1.slots, iota.data(), h.n_used); d.put(x1.tile_s0, iota.data(), h.n_used); d.put(x1.tile_n, ones.data(), h.n_used);
            d.put(x1.sloc, loc.data(), h.n_used);
            d.put(x1.ntiles, &h.n_used, 1);
        }
#ifdef INK_WIDE_MULTI
        const size_t p_alloc_bytes = xw::wide_bytes(p_alloc_floats, sizeof(float));
        if (wide_moe_bytes > 0)
            wide_moe.carve_all(h.n_expert, wide_kmax, h.n_embd, h.n_ff, P, p_alloc_bytes);
        if (wide_q_bytes > 0) {
            const size_t bytes = xqw::WideQ::ledger(h.n_expert, wide_kmax, h.n_embd, h.n_ff).total;
            const size_t xq_x_byte = xw::wide_bytes(p_plan.xq_x_off, sizeof(float));
            if (bytes != p_plan.wide_q_bytes || p_alloc_bytes < bytes || xq_x_byte < bytes ||
                p_plan.xq_end_floats > p_alloc_floats)
                throw std::runtime_error("engine: INK_WIDE_XQ scratch exceeds P or overlaps xqX");
            wide_xq.carve_all(h.n_expert, wide_kmax, h.n_embd, h.n_ff, P, p_alloc_bytes);
        }
        if (xq) {
            if (p_plan.xq_end_floats > p_alloc_floats || p_plan.xq_g_off < p_plan.xq_x_off ||
                p_plan.xq_end_floats < p_plan.xq_g_off)
                throw std::runtime_error("engine: XQ sum scratch exceeds P");
            xqX = P + p_plan.xq_x_off;
            xqXG = P + p_plan.xq_g_off;
        }
#endif
        if (T >= tile_min) {
            tile_bound = MoeGroups::max_tiles(h.n_expert, T * h.n_used);
            if (xmx) { Xt = reinterpret_cast<float *>(xP); Ht = reinterpret_cast<float *>(xHp); } // 6 bytes per value there
            else {
                Xt = d.alloc<float>((size_t)tile_bound * h.n_embd * MOE_TS);
                Ht = d.alloc<float>((size_t)tile_bound * nff_wt_init * MOE_TS);
            }
        }
        if (const char *e = std::getenv("INK_DENSE_MIN")) dense_min = std::atoi(e);
        if (const char *e = std::getenv("INK_MULTI")) multi_proj = std::atoi(e) != 0;
#ifdef INK_WIDE_MULTI
        if (T >= dense_min || (wide_cfg.wide_out && T >= 9)) {
            xd_alloc_floats = (size_t)((T + MOE_TS - 1) / MOE_TS) * XD_COLS * MOE_TS;
            Xd = d.alloc<float>(xd_alloc_floats);
        }
#else
        if (T >= dense_min) Xd = d.alloc<float>((size_t)((T + MOE_TS - 1) / MOE_TS) * XD_COLS * MOE_TS);
#endif
        mix_inv = d.alloc<float>((size_t)T * ops::MIX_MAX); mix_sc = d.alloc<float>((size_t)T * 3 * ops::MIX_MAX);
        if (const char *e = std::getenv("INK_LOOP_PRE")) loop_pre = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_CTL_BATCH")) ctl_batch = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_ROUTE_SG")) route_sg = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_PV_U")) pv_u = std::atoi(e);
        if (const char *e = std::getenv("INK_DEC_ATTN")) dec_attn = std::atoi(e) != 0;
#ifndef INK_WIDE_MULTI
        const int ne_wt_init = (tp2_slice_rank >= 0) ? tp2_ne_local : h.n_expert;
        if (tp2_slice_rank >= 0) {
            if (!xmx || !xq || !xdense || !xq6)
                throw std::runtime_error("engine: TP=2 sliced weights require INK_XMX=1, INK_XMX_Q=1, INK_XMX_DENSE=1, INK_XMX_Q6=1");
            for (size_t i = 0; i < m.L.size(); ++i) {
                const W &gw = m.L[i].gate_up, &dw = m.L[i].down;
                if (!gw.t || !dw.t || gw.t->n_dims != 3 || dw.t->n_dims != 3 || gw.t->ne.size() < 3 || dw.t->ne.size() < 3 ||
                    gw.t->ne[0] != (int64_t)h.n_embd || gw.t->ne[1] != (int64_t)(2 * nff_wt_init) || gw.t->ne[2] != (int64_t)ne_wt_init ||
                    dw.t->ne[0] != (int64_t)nff_wt_init || dw.t->ne[1] != (int64_t)h.n_embd || dw.t->ne[2] != (int64_t)ne_wt_init)
                    throw std::runtime_error("engine: TP=2 sliced expert tensor dimension mismatch");
                auto check_1d_expert = [&](const W &w, const char *label) {
                    if (!w) return;
                    if (!w.t || w.t->type != G_F32 || w.t->n_dims != 1 || w.t->ne.empty() || w.t->ne[0] != (int64_t)h.n_expert ||
                        (int64_t)tp2_e_lo + (int64_t)ne_wt_init > w.t->ne[0])
                        throw std::runtime_error(std::string("engine: TP=2 ") + label + " shape mismatch");
                };
                check_1d_expert(m.L[i].gate_up_s, "gate_up_s");
                check_1d_expert(m.L[i].down_s, "down_s");
                check_1d_expert(m.L[i].exp_probs_b, "exp_probs_b");
                if (tp2_is_full_phys((int)i)) {
                    const Layer &l = m.L[i];
                    const int64_t nh_loc = (int64_t)(h.n_head / tp2_slice_world);
                    const int64_t nkvh_loc = (int64_t)(h.n_head_kv / tp2_slice_world);
                    const int64_t qd_loc = nh_loc * (int64_t)h.head_dim;
                    const int64_t kd_loc = nkvh_loc * (int64_t)h.head_dim;
                    auto check_2d = [&](const W &w, int64_t e0, int64_t e1, int req_type, const char *label) {
                        const bool type_ok = (!w || !w.t) ? false
                            : ((req_type >= 0) ? ((int)w.t->type == req_type) : (w.t->type == G_Q8_0 || w.t->type == G_Q6_K));
                        if (!w || !w.t || !w.p || w.t->n_dims != 2 || w.t->ne.size() != 4 ||
                            w.t->ne[0] != e0 || w.t->ne[1] != e1 || w.t->ne[2] != 1 || w.t->ne[3] != 1 ||
                            !type_ok)
                            throw std::runtime_error(std::string("engine: TP full-attn ") + label + " shape/type mismatch");
                    };
                    check_2d(l.wq, (int64_t)h.n_embd, qd_loc, -1, "attn_q");
                    check_2d(l.wgate, (int64_t)h.n_embd, qd_loc, -1, "attn_gate");
                    check_2d(l.wk, (int64_t)h.n_embd, kd_loc, -1, "attn_k");
                    check_2d(l.wv, (int64_t)h.n_embd, kd_loc, -1, "attn_v");
                    check_2d(l.k_conv_proj, (int64_t)h.n_embd, nkvh_loc * (int64_t)h.n_conv, (int)G_BF16, "attn_k_conv_proj");
                    check_2d(l.v_conv_proj, (int64_t)h.n_embd, nkvh_loc * (int64_t)h.n_conv, (int)G_BF16, "attn_v_conv_proj");
                    check_2d(l.wo, qd_loc, (int64_t)h.n_embd, (int)G_Q8_0, "attn_output");
                    check_2d(l.sink, (int64_t)h.n_embd, (int64_t)h.n_head, (int)G_BF16, "attn_sink_proj");
                    check_2d(l.rel, (int64_t)h.n_embd, (int64_t)h.n_head * (int64_t)h.n_rel, -1, "attn_rel");
                    check_2d(l.rel_bias, (int64_t)h.n_rel, (int64_t)h.rel_extent, (int)G_F32, "attn_rel_bias");
                    if (d.owned_rem(l.rel_bias.p) < (size_t)h.n_rel * (size_t)h.rel_extent * sizeof(float))
                        throw std::runtime_error("engine: TP full-attn attn_rel_bias device extent too small");
                    check_2d(l.q_clip, (int64_t)h.head_dim, (int64_t)h.n_head, (int)G_F32, "attn_q_clip");
                    check_2d(l.rel_clip, (int64_t)h.n_rel, (int64_t)h.n_head, (int)G_F32, "attn_rel_clip");
                    check_2d(l.k_conv, (int64_t)h.n_conv, (int64_t)kd, (int)G_F32, "attn_k_conv");
                    check_2d(l.v_conv, (int64_t)h.n_conv, (int64_t)kd, (int)G_F32, "attn_v_conv");
                    check_2d(l.attn_post_conv, (int64_t)h.n_conv, (int64_t)h.n_embd, (int)G_F32, "attn_post_conv");
                }
            }
        }
#else
        const int ne_wt_init = h.n_expert;
#endif
        {
            const bool dec = dec_on();
            auto mk = [&](const W &w) {
                WView v = w.view();
                if (!dec || !w || v.kind != K_RAW || dec_kind(*w.t) == K_RAW) return v;
                v.kind = dec_kind(*w.t);
                v.rb = dec_stride(*w.t);
                uint8_t *b = d.alloc<uint8_t>(v.rb * (size_t)w.t->rows());
                dec_repack(d.q, *w.t, w.p, b).wait();
                v.p = b;
                return v;
            };
            for (const Layer &l : m.L) { gu_dec.push_back(mk(l.gate_up)); dn_dec.push_back(mk(l.down)); }
        }
        if (xmx) { // the NVFP4 expert tensors in the tile layout (xmx_moe.hpp), once each
            std::set<const uint8_t *> done;
            uint8_t *tmp = nullptr;
            int nrep = 0;
            for (size_t i = 0; i < gu_dec.size(); ++i) {
                const WView &g = gu_dec[i], &dn = dn_dec[i];
                if (g.kind != K_NVFP4P || dn.kind != K_NVFP4P) continue;
                if (!tmp) tmp = d.alloc<uint8_t>(std::max(g.rb * (size_t)g.t->ne[1], dn.rb * (size_t)dn.t->ne[1]));
                if (done.insert(g.p).second) { xm::repack_tiles(d.q, const_cast<uint8_t *>(g.p), g.rb, 2 * nff_wt_init, h.n_embd, ne_wt_init, tmp); ++nrep; }
                if (done.insert(dn.p).second) { xm::repack_tiles(d.q, const_cast<uint8_t *>(dn.p), dn.rb, h.n_embd, nff_wt_init, ne_wt_init, tmp); ++nrep; }
            }
            if (tmp) d.release(tmp); // (not sycl::free: the device frees what it owns again at exit)
            std::fprintf(stderr, "[xmx] %d NVFP4 expert tensors in the tile layout\n", nrep);
        }
        if (xq) { // the decode copies of layers 20-23's experts in the XQ layout (xmx_q.hpp), in place, once each
            std::set<const uint8_t *> done;
            uint8_t *tmp = nullptr;
            size_t tmpb = 0;
            // (the kernels: gate|up Q5_K / Q4_K / IQ4_XS on whole 256-input groups, down Q5_0 / IQ4_NL)
            auto ok = [](const WView &v, bool down) {
                const int f = v.kind >= K_Q5_0P && v.kind <= K_Q5_KP ? xq::fmt_of(v.t->type) : -1;
                return down ? f == xq::F_Q5_0 || f == xq::F_IQ4_NL : (f == xq::F_Q5_K || f == xq::F_Q4_K || f == xq::F_IQ4_XS) && v.t->ne[0] % 256 == 0;
            };
            for (size_t i = 0; i < gu_dec.size(); ++i) {
                const WView &g = gu_dec[i], &dn = dn_dec[i];
                if (!ok(g, false) || !ok(dn, true)) continue;
                const size_t need = std::max(g.rb * (size_t)g.t->ne[1], dn.rb * (size_t)dn.t->ne[1]);
                if (need > tmpb) { if (tmp) d.release(tmp); tmp = d.alloc<uint8_t>(need); tmpb = need; }
                if (done.insert(g.p).second) xq::repack(d.q, xq::fmt_of(g.t->type), const_cast<uint8_t *>(g.p), g.rb, 2 * nff_wt_init, h.n_embd, ne_wt_init, tmp);
                if (done.insert(dn.p).second) xq::repack(d.q, xq::fmt_of(dn.t->type), const_cast<uint8_t *>(dn.p), dn.rb, h.n_embd, nff_wt_init, ne_wt_init, tmp);
            }
            for (auto *v : {&gu_dec, &dn_dec})
                for (WView &w : *v) if (done.count(w.p)) w.kind = K_XQ;
            if (tmp) d.release(tmp);
            std::fprintf(stderr, "[xmx] %zu expert tensors of layers 20-23 in the XQ layout\n", done.size());
        }
#ifndef INK_WIDE_MULTI
        if (tp2_slice_rank >= 0) {
            for (size_t i = 0; i < gu_dec.size(); ++i) {
                const bool fmt_ok = (gu_dec[i].kind == K_NVFP4P && dn_dec[i].kind == K_NVFP4P) ||
                                    (gu_dec[i].kind == K_XQ && dn_dec[i].kind == K_XQ);
                if (!fmt_ok) throw std::runtime_error("engine: TP=2 sliced weights require every layer to be NVFP4P or XQ");
            }
        }
#endif
        {
            const bool on = !std::getenv("INK_Q6KU") || std::atoi(std::getenv("INK_Q6KU"));
            const long ucap = std::getenv("INK_Q6KU_CAP") ? std::atol(std::getenv("INK_Q6KU_CAP")) : 500000L;
            if (on && T >= dense_min && cap <= ucap) {
                size_t bytes = 0;
                for (const Layer &l : m.L)
                    for (const W *w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wgate, &l.rel}) {
                        if (!*w || w->kind != K_Q6_KP || q6u.count(w->t) || w->t->ne[0] > XD_COLS || w->t->rows() < 64) continue;
                        if (xq6 && q6e_fits(*w)) continue; // becomes Q6E below
                        const int cols = (int)w->t->ne[0];
                        const size_t rb = pl::Q6_KU::stride(cols), nr = (size_t)w->t->rows();
                        uint8_t *b = d.alloc<uint8_t>(rb * nr);
                        pl::q6ku_from_p(d.q, w->p, w->rb, b, rb, cols, nr).wait();
                        q6u[w->t] = WView{w->t, b, rb, K_Q6_KU};
                        bytes += rb * nr;
                    }
                if (!q6u.empty()) std::fprintf(stderr, "[ink] Q6_K prompt copies: %zu matrices, %.1f MB\n", q6u.size(), bytes / 1e6);
            }
        }
        if (h.passes > 1 && m.loop_res_query && m.loop_kv_res_query) {
            const int nr = (int)m.loop_res_query.t->rows();
            if (nr != 2 * h.loop_len() || (int)m.loop_kv_res_query.t->rows() != nr) loop_pre = false;
            if (loop_pre) {
                loop_nq = 2 * nr;
                if (const char *e = std::getenv("INK_LOOP_PRE_TOK")) lp_tok = std::atoi(e);
                lp_tok = std::max(1, std::min(T, lp_tok));
                if (const char *e = std::getenv("INK_LOOP_SC")) loop_sc = std::atoi(e) != 0;
                const size_t sct = loop_sc ? (size_t)T : (size_t)lp_tok;
                lmix_inv_floats = sct * ops::MIX_MAX;
                lmix_sc_floats = sct * loop_nq * ops::MIX_MAX;
                lmix_out_floats = (size_t)loop_nq * lp_tok * h.n_embd;
                lmix_inv = d.alloc<float>(lmix_inv_floats);
                lmix_sc = d.alloc<float>(lmix_sc_floats);
                lmix_out = d.alloc<float>(lmix_out_floats);
            }
        } else loop_pre = false;
        ctl_h3 = d.alloc<float>((size_t)3 * SB_MAX * 2 * h.n_embd); ctl_z3 = d.alloc<float>((size_t)3 * SB_MAX * h.gate_rank);
        if (const char *e = std::getenv("INK_MIX_TAB")) mix_tab = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_WARM")) warm_on = std::atoi(e);
        if (const char *e = std::getenv("INK_WARM_WG")) warm_wg = std::max(1, std::atoi(e));
        if (const char *e = std::getenv("INK_WARM_MB")) warm_bytes = (size_t)(std::atof(e) * 1048576.0);
        warm_sink = d.alloc<uint32_t>(16);
        fxl = d.alloc<float>(xlane_floats(h.n_embd));
        if (const char *e = std::getenv("INK_SB")) sb_on = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_SB_R")) sb_r = std::atoi(e);
        if (const char *e = std::getenv("INK_SB_SGW")) sb_sgw = std::atoi(e);
        if (const char *e = std::getenv("INK_MM_BIG")) mm_big = std::atoi(e);
        if (const char *e = std::getenv("INK_MM_R")) mm_r = std::atoi(e);
        if (const char *e = std::getenv("INK_MM_R4")) mm_r4 = std::atoi(e);
        if (const char *e = std::getenv("INK_MM_OUT_R")) mm_out_r = std::atoi(e);
        if (const char *e = std::getenv("INK_MM_MULTI")) mm_multi = std::atoi(e);
        if (const char *e = std::getenv("INK_MM_MULTI_MINROWS")) mm_multi_minrows = std::atoi(e);
        if (const char *e = std::getenv("INK_MM_WO")) mm_wo = std::atoi(e);
        attl = d.alloc<float>(SB_MAX * xlane_floats(h.n_head * h.head_dim));
        ainl = d.alloc<float>(3 * SB_MAX * xlane_floats(h.n_embd));
        fxls = d.alloc<float>(SB_MAX * xlane_floats(h.n_embd));
        cst = d.alloc<float>((size_t)(SB_MAX - 1) * h.n_app * conv_n);
        cids = d.alloc<int32_t>(SB_MAX);
        finl = d.alloc<float>(SB_MAX * xlane_floats(h.n_embd));
#ifdef INK_WIDE_MULTI
        const size_t amx_rows = std::max((size_t)SB_MAX, seqs.size());
        amx_v = d.alloc<float>(amx_rows * ops::ARGMAX_G); amx_i = d.alloc<int32_t>(amx_rows * ops::ARGMAX_G);
#else
        amx_v = d.alloc<float>((size_t)SB_MAX * ops::ARGMAX_G); amx_i = d.alloc<int32_t>((size_t)SB_MAX * ops::ARGMAX_G);
#endif
        if (const char *e = std::getenv("INK_OUT_LANE")) out_lane = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_ATT_SHARE")) att_share = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_TILE_SM")) tile_sm = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_XD_KEEP")) xd_keep_on = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_PV_EXP")) pv_exp = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_ATT_SHARE_MIN")) att_share_min = std::atoi(e);
        if (const char *e = std::getenv("INK_SB_MOE")) sb_moe = std::atoi(e) != 0;
        if (const char *e = std::getenv("INK_SB_NP")) sb_np = std::atoi(e);
        if (const char *e = std::getenv("INK_SB_DR")) sb_dr = std::atoi(e);
        if (mix_v1) mix_tab = false;
        if (mix_tab) { // every mix query row of the model (attention, MoE, output), in one index
            auto q_owned_rem = [&](const void *p) -> size_t {
                if (!p) return 0;
                const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
                for (size_t i = 0; i < d.owned.size(); ++i) {
                    const uintptr_t lo = reinterpret_cast<uintptr_t>(d.owned[i]);
                    const size_t nb = d.owned_bytes[i];
                    if (addr >= lo && addr - lo < nb) return nb - (addr - lo);
                }
                return 0;
            };
            std::vector<uint64_t> qa;
            std::vector<size_t> qext;
            auto add = [&](const W &w) {
                if (!w) return -1;
                const int i0 = (int)qa.size();
                const float *base = f32(w);
                const size_t row_bytes = h.n_embd > 0 ? (size_t)h.n_embd * sizeof(float) : 0;
                const size_t base_rem_bytes = q_owned_rem(base);
                if (h.n_embd <= 0 || !base || !w.t || w.t->rows() < 0 || w.t->ne[0] != (int64_t)h.n_embd || w.rb != row_bytes ||
                    (reinterpret_cast<uintptr_t>(base) % alignof(float)) != 0 ||
                    (uint64_t)w.t->rows() > w.t->bytes / row_bytes ||
                    (uint64_t)w.t->rows() > base_rem_bytes / row_bytes)
                    throw std::runtime_error("engine: malformed mix query tensor " + (w.t ? w.t->name : std::string("<null>")));
                const size_t cap_floats = std::min<size_t>((size_t)(w.t->bytes / sizeof(float)), base_rem_bytes / sizeof(float));
                for (int64_t r = 0; r < w.t->rows(); ++r) {
                    const size_t off_f = (size_t)r * (size_t)h.n_embd;
                    const size_t ext = cap_floats - off_f;
                    qa.push_back((uint64_t)(uintptr_t)(base + off_f));
                    qext.push_back(ext);
                }
                return i0;
            };
            qi_attn.resize(m.L.size()); qi_ffn.resize(m.L.size());
            for (size_t ip = 0; ip < m.L.size(); ++ip) { qi_attn[ip] = add(m.L[ip].attn_res_query); qi_ffn[ip] = add(m.L[ip].ffn_res_query); }
            qi_out = add(m.output_res_query);
            mix_nqa = (int)qa.size();
            mix_qall = d.alloc<uint64_t>(qa.size());
            d.put(mix_qall, qa.data(), qa.size());
            mix_qall_host = std::move(qa);
            mix_qall_ext = std::move(qext);
            tab_inv = d.alloc<float>(lbuf.size() * T);
            tab_sc = d.alloc<float>(lbuf.size() * T * (size_t)mix_nqa);
        }
#ifdef INK_WIDE_MULTI
        if (a1 == h.n_app) {
            lg_alloc_floats = (size_t)h.vocab_padded * std::max({(size_t)(all_logits ? T : 1), (size_t)SB_MAX, seqs.size()});
            lg = d.alloc<float>(lg_alloc_floats);
        }
#else
        tp2_lg_rows = std::max(all_logits ? T : 1, SB_MAX);
        lg = d.alloc<float>((size_t)h.vocab_padded * (size_t)tp2_lg_rows);
#endif
        // INK_XMX_DENSE's buffers and copies come last: made earlier they moved the buffers after them, and the expert
        // kernels ran ~2 % slower there (2026-11-26)
        if (xdense) { // the Q8_0 attention matrices in the Q8E layout (xmx_esimd.hpp), in place, once each
            xdPe = d.alloc<uint16_t>(4 * xe_slot());
            std::set<const uint8_t *> done;
            size_t mx = 0;
            auto fits = [](const W &w) {
                return w && w.kind == K_Q8_0P && w.t->ne[0] % 256 == 0 && w.t->ne[0] <= XE_COLS && w.t->rows() % 128 == 0;
            };
            for (Layer &l : m.L)
                for (W *w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wgate, &l.rel}) if (fits(*w)) mx = std::max(mx, w->rb * (size_t)w->t->rows());
            uint8_t *tmp = mx ? d.alloc<uint8_t>(mx) : nullptr;
            int nrep = 0;
            for (Layer &l : m.L)
                for (W *w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wgate, &l.rel}) {
                    if (!fits(*w)) continue;
                    if (done.insert(w->p).second) {
                        d.q.memcpy(tmp, w->p, w->rb * (size_t)w->t->rows()).wait();
                        xd::repack_q8e(d.q, tmp, w->rb, (int)w->t->rows(), (int)w->t->ne[0], const_cast<uint8_t *>(w->p));
                        ++nrep;
                    }
                    w->kind = K_Q8_0E;
                }
            if (tmp) d.release(tmp); // (not sycl::free: the device frees what it owns again at exit)
            // the bf16 attention-input matrices (sink, k / v conv projections): BFE copies, rows padded to 32
            std::map<const uint8_t *, const uint8_t *> cp;
            int nbf = 0;
            for (Layer &l : m.L)
                for (W *w : {&l.sink, &l.k_conv_proj, &l.v_conv_proj}) {
                    if (!*w || w->kind != K_RAW || w->t->type != G_BF16 || w->t->ne[0] % 256 || w->t->ne[0] > XE_COLS || w->t->rows() % 8) continue;
                    auto it = cp.find(w->p);
                    if (it == cp.end()) {
                        const int rows = (int)w->t->rows(), cols = (int)w->t->ne[0], rp = (rows + 31) / 32 * 32;
                        uint16_t *c = d.alloc<uint16_t>((size_t)rp * cols);
                        xd::repack_bfe(d.q, reinterpret_cast<const uint16_t *>(w->p), rows, cols, rp, c);
                        it = cp.emplace(w->p, reinterpret_cast<const uint8_t *>(c)).first;
                        ++nbf;
                    }
                    w->p = it->second;
                    w->kind = K_BF16E;
                }
            // the Q6_K ones (xq6): Q6C compact copies (3,360 B/tile, -33.33 MB VRAM) when INK_Q6C=1 on single-card,
            // else incumbent Q6E copies (5,120 B/tile) from their Q6_KU rows; the planar copies are freed
            int nq6 = 0;
            bool q6_compact_used = false;
            if (xq6) {
                struct Q6Rep { const uint8_t *p; int kind; size_t rb; };
                std::map<const uint8_t *, Q6Rep> c6;
                for (size_t ip = 0; ip < m.L.size(); ++ip) {
                    Layer &l = m.L[ip];
#ifndef INK_WIDE_MULTI
                    const int64_t nh_ip = tp2_is_full_phys((int)ip) ? (int64_t)(h.n_head / tp2_slice_world) : (int64_t)h.n_head;
                    const int64_t nkvh_ip = tp2_is_full_phys((int)ip) ? (int64_t)(h.n_head_kv / tp2_slice_world) : (int64_t)h.n_head_kv;
#else
                    const int64_t nh_ip = (int64_t)h.n_head;
                    const int64_t nkvh_ip = (int64_t)h.n_head_kv;
#endif
                    struct Q6Slot { W *w; int64_t exp_cols; int64_t exp_rows; };
                    const Q6Slot slots[6] = {
                        {&l.wq, (int64_t)h.n_embd, nh_ip * (int64_t)h.head_dim},
                        {&l.wk, (int64_t)h.n_embd, nkvh_ip * (int64_t)h.head_dim},
                        {&l.wv, (int64_t)h.n_embd, nkvh_ip * (int64_t)h.head_dim},
                        {&l.wo, nh_ip * (int64_t)h.head_dim, (int64_t)h.n_embd},
                        {&l.wgate, (int64_t)h.n_embd, nh_ip * (int64_t)h.head_dim},
                        {&l.rel, (int64_t)h.n_embd, (int64_t)h.n_head * (int64_t)h.n_rel},
                    };
                    for (const Q6Slot &sl : slots) {
                        W *w = sl.w;
                        if (!q6e_fits(*w)) continue;
                        const int64_t tcols = w->t->ne[0], trows = w->t->rows();
                        if (sl.exp_cols <= 0 || sl.exp_cols > INT_MAX || sl.exp_rows <= 0 || sl.exp_rows > INT_MAX ||
                            tcols != sl.exp_cols || trows != sl.exp_rows)
                            throw std::runtime_error("engine: Q6_K projection dimensions mismatch model hparams: " + w->t->name);
                        auto it = c6.find(w->p);
                        if (it == c6.end()) {
                            const int rows = (int)w->t->rows(), cols = (int)w->t->ne[0];
#ifndef INK_WIDE_MULTI
                            if (q6c_on && rows < q6c::LIM14) {
                                const q6c::Geo g6 = q6c::Geo::make(rows, cols);
                                const size_t nb = g6.bytes(q6c::V_Q6C);
                                static_assert(q6c::TILE % q6c::ROWS == 0, "q6c: exact bytes per row");
                                const size_t crb = (size_t)(cols / q6c::COLS) * (size_t)(q6c::TILE / q6c::ROWS);
                                uint8_t *e6 = d.alloc_aligned<uint8_t>(64, nb);
                                q6c::repack_dev(d.q, w->p, w->rb, q6c::SRC_PLANAR, rows, cols, e6, nb).wait();
                                d.release(const_cast<uint8_t *>(w->p));
                                it = c6.emplace(w->p, Q6Rep{e6, (int)K_Q6_KC, crb}).first;
                                q6_compact_used = true;
                                ++nq6;
                            } else
#endif
                            {
                                const size_t urb = pl::Q6_KU::stride(cols);
                                uint8_t *u = d.alloc<uint8_t>(urb * rows);
                                pl::q6ku_from_p(d.q, w->p, w->rb, u, urb, cols, rows).wait();
                                // the planar copy (planarize's own buffer) freed before the Q6E one is made: a lower peak
                                // (530K positions failed here by 8 MiB)
                                d.release(const_cast<uint8_t *>(w->p));
                                uint8_t *e6 = d.alloc<uint8_t>((size_t)(rows / 16) * (cols / 256) * xd::TG6);
                                xd::repack_q6e(d.q, u, urb, rows, cols, e6); // (waits)
                                d.release(u);
                                it = c6.emplace(w->p, Q6Rep{e6, (int)K_Q6_KE, w->rb}).first;
                                ++nq6;
                            }
                        }
                        w->p = it->second.p;
                        w->kind = it->second.kind;
                        w->rb = it->second.rb;
                    }
                }
            }
            std::fprintf(stderr, "[xmx] %d Q8_0 attention matrices in the Q8E layout, %d bf16 ones in BFE copies, %d Q6_K ones in %s\n",
                         nrep, nbf, nq6, q6_compact_used ? "Q6C" : "Q6E");
#ifdef INK_WIDE_MULTI
            // INK_WIDE_DENSE's parts last of all (after every layout copy: no earlier buffer moves; 0: not made)
            if (wide_cfg.wide_dense && T >= xdw::TOK_MIN) {
                xdPw = d.alloc_aligned<uint16_t>(256, multi::wide_pe_elems(XE_COLS));
                std::fprintf(stderr, "[xdw] INK_WIDE_DENSE=%d: steps of 9-16 tokens wide16<2,1>, 17-32 wide32<2,2>%s; parts %.2f MiB\n",
                             wide_cfg.wide_dense, wide_cfg.wide_dense == 2 ? ", attention inputs in one launch" : ", one job per matrix",
                             multi::wide_pe_bytes(XE_COLS) / 1048576.0);
            } else
                std::fprintf(stderr, "[xdw] INK_WIDE_DENSE=%d: no wide parts (steps of 9-32 tokens on xd::dense, Mpad 64)\n", wide_cfg.wide_dense);
#endif
        }
        // Win #31 zero-extra-VRAM startup prep:
        auto owned_rem = [&](const uint8_t *p) -> size_t {
            if (!p) return 0;
            const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
            for (size_t i = 0; i < d.owned.size(); ++i) {
                const uintptr_t lo = reinterpret_cast<uintptr_t>(d.owned[i]);
                const size_t nb = d.owned_bytes[i];
                if (addr >= lo && addr - lo < nb) return nb - (addr - lo);
            }
            return 0;
        };
        // 1. In-place PACK16 copy in the unused 2nd half [294912, 589824) of each certified K_F32H loop_gain/loop_forget slot,
        // proving exclusive tensor-home ownership via wt[name] == w.p (as certify_half does) and recording accepted pairs.
#ifdef INK_WIDE_MULTI
        if ((ctl64_pack_on || wide_cfg.ctl_wide_pack16 || ctl_out_norm_on) && h.n_embd == ctl64::ROWS && h.gate_rank == ctl64::COLS) {
#else
        if ((ctl64_pack_on || ctl_out_norm_on) && h.n_embd == ctl64::ROWS && h.gate_rank == ctl64::COLS) {
#endif
            auto slot_ok = [&](const W &w) -> bool {
                return w && w.p && w.t && w.kind == K_F32H && w.t->type == G_F32 && w.rb == (size_t)2 * ctl64::COLS &&
                       w.t->n_dims == 2 && w.t->ne.size() == 4 && w.t->ne[0] == (int64_t)ctl64::COLS &&
                       w.t->ne[1] == (int64_t)ctl64::ROWS && w.t->ne[2] == 1 && w.t->ne[3] == 1 &&
                       w.t->rows() == (int64_t)ctl64::ROWS && w.t->bytes == ctl64::F32_BYTES &&
                       (reinterpret_cast<uintptr_t>(w.p) % 4) == 0 &&
                       wt.has(w.t->name) && wt[w.t->name] == w.p && owned_rem(w.p) >= ctl64::F32_BYTES;
            };
            int nctl64 = 0;
            for (const Layer &l : m.L) {
                for (int k = 0; k < 4; ++k) {
                    const W &ga = l.loop_gain[k], &fo = l.loop_forget[k];
                    if (!slot_ok(ga) || !slot_ok(fo) || ga.t->name == fo.t->name) continue;
                    const uintptr_t ga_lo = reinterpret_cast<uintptr_t>(ga.p), fo_lo = reinterpret_cast<uintptr_t>(fo.p);
                    if (ga_lo < fo_lo + ctl64::F32_BYTES && fo_lo < ga_lo + ctl64::F32_BYTES) continue;
                    for (const uint8_t *p : {ga.p, fo.p}) {
                        if (ctl64_packed.insert(p).second) {
                            ctl64::repack_ctl64_home(d.q, const_cast<uint8_t *>(p), ctl64::F32_BYTES).wait_and_throw();
                            ++nctl64;
                        }
                    }
                    ctl64_pairs.insert({ga.p, fo.p});
                }
            }
            if (nctl64 > 0) std::fprintf(stderr, "[ctl64] packed %d certified K_F32H loop gain/forget slots in-place (0 extra VRAM)\n", nctl64);
        }
        // 2. Verify device-owned readable extent once per certified K_F32H loop_down weight for ctl_down_fused / ctl_down_fused_m.
#ifdef INK_WIDE_MULTI
        if ((ctl_down_fused_on || ctl_down_m_on || mix_ctl_down_on || wide_cfg.ctl_wide_fused || ctl_down_wide_tok4_on) &&
            h.n_embd == cdf::E && h.gate_rank == cdf::ROWS) {
#else
        if ((ctl_down_fused_on || ctl_down_m_on || mix_ctl_down_on) && h.n_embd == cdf::E && h.gate_rank == cdf::ROWS) {
#endif
            constexpr size_t NEED_DOWN_BYTES = (size_t)cdf::ROWS * cdf::ROW_BYTES_F32H;
            for (Layer &l : m.L) {
                for (int k = 0; k < 4; ++k) {
                    W &ld = l.loop_down[k];
                    if (!ld || !ld.p || !ld.t || ld.kind != K_F32H || ld.t->type != G_F32 ||
                        ld.rb != cdf::ROW_BYTES_F32H || (reinterpret_cast<uintptr_t>(ld.p) % 16) != 0)
                        continue;
                    if (!wt.has(ld.t->name) || wt[ld.t->name] != ld.p) continue;
                    const size_t rem = owned_rem(ld.p);
                    const size_t cap_bytes = std::min<size_t>(rem, (size_t)ld.t->bytes);
                    if (cap_bytes >= NEED_DOWN_BYTES) ld.w_bytes = cap_bytes;
                }
            }
        }
#ifdef INK_WIDE_MULTI
        // 2b. Win #40: verify device-owned readable extent once for K_Q6_KP m.output (0 hot-loop scans, 0 extra VRAM).
        if (m.output && m.output.p && m.output.t && m.output.kind == K_Q6_KP && m.output.t->type == G_Q6_K &&
            m.output.t->n_dims == 2 && m.output.t->ne.size() == 4 && m.output.t->ne[2] == 1 && m.output.t->ne[3] == 1 &&
            m.output.t->ne[1] >= 1 && m.output.t->ne[1] <= wq6o::ROWS_MAX && m.output.t->rows() == m.output.t->ne[1]) {
            const size_t need = (size_t)m.output.t->ne[1] * m.output.rb;
            m.output.w_bytes = std::min<size_t>(owned_rem(m.output.p), need);
        }
        // 2c. Win #42: verify device-owned readable extents once for wide_router_f32h (K_F32H l.gate_inp) and
        //     wide_ej_tail (K_Q8_0E l.wo + F32 l.attn_post_conv), plus scratch extents (0 hot-loop scans, 0 extra VRAM).
        if (wide_cfg.wide_router && h.n_embd == wrf::COLS && h.n_expert == wrf::ROWS) {
            for (Layer &l : m.L) {
                W &gi = l.gate_inp;
                if (!gi || !gi.p || !gi.t || gi.kind != K_F32H || gi.t->type != G_F32 ||
                    gi.t->ne.size() != 4 ||
                    !wrf::tensor_2d_ok(gi.t->n_dims, gi.t->ne[0], gi.t->ne[1], gi.t->ne[2], gi.t->ne[3]) ||
                    gi.t->rows() != (int64_t)wrf::ROWS ||
                    gi.rb != wrf::ROW_BYTES_F32H || (reinterpret_cast<uintptr_t>(gi.p) % wrf::ALIGN_W) != 0)
                    continue;
                if (!wt.has(gi.t->name) || wt[gi.t->name] != gi.p) continue;
                const size_t cap_bytes = std::min<size_t>(owned_rem(gi.p), (size_t)gi.t->bytes);
                if (cap_bytes >= wrf::W_BYTES_F32H) gi.w_bytes = cap_bytes;
            }
        }
        fx_floats = fx ? std::min<size_t>((size_t)T * (size_t)h.n_embd,
                                          owned_rem(reinterpret_cast<const uint8_t *>(fx)) / sizeof(float))
                       : 0;
        rlog_floats = rlog ? std::min<size_t>((size_t)T * (size_t)h.n_expert,
                                              owned_rem(reinterpret_cast<const uint8_t *>(rlog)) / sizeof(float))
                           : 0;
        xdPw_u16 = xdPw ? std::min<size_t>(multi::wide_pe_elems(XE_COLS),
                                           owned_rem(reinterpret_cast<const uint8_t *>(xdPw)) / sizeof(uint16_t))
                        : 0;
        mrow_dev_count = mrow_dev ? std::min<size_t>((size_t)2 * (size_t)h.n_app * (size_t)multi::MAX_SEQS,
                                                     owned_rem(reinterpret_cast<const uint8_t *>(mrow_dev)) / sizeof(fz::SeqRow))
                                  : 0;
#ifndef INK_NO_FMA
        xwt_wo_bytes.assign(m.L.size(), 0);
        xwt_conv_w_floats.assign(m.L.size(), 0);
        if (wide_cfg.wide_ej_tail && h.n_embd == xwt::ROWS && h.n_head * h.head_dim == xwt::COLS && h.n_conv == xwt::CONV_W) {
            for (size_t ip = 0; ip < m.L.size(); ++ip) {
                const Layer &l = m.L[ip];
                if (l.wo && l.wo.p && l.wo.t && l.wo.kind == K_Q8_0E && l.wo.t->type == G_Q8_0 &&
                    l.wo.t->n_dims == 2 && l.wo.t->ne.size() == 4 &&
                    l.wo.t->ne[0] == (int64_t)xwt::COLS && l.wo.t->ne[1] == (int64_t)xwt::ROWS &&
                    l.wo.t->ne[2] == 1 && l.wo.t->ne[3] == 1 && l.wo.t->rows() == (int64_t)xwt::ROWS) {
                    const size_t rem = owned_rem(l.wo.p);
                    if (rem >= xwt::W_BYTES_Q8) xwt_wo_bytes[ip] = rem;
                }
                if (l.attn_post_conv && l.attn_post_conv.p && l.attn_post_conv.t &&
                    l.attn_post_conv.kind == K_RAW && l.attn_post_conv.t->type == G_F32) {
                    const size_t rem = owned_rem(l.attn_post_conv.p);
                    xwt_conv_w_floats[ip] = std::min<size_t>(rem, (size_t)l.attn_post_conv.t->bytes) / sizeof(float);
                }
            }
        }
#endif
#endif
        // 3. Precompute Device allocation capacities once per physical layer for moe_route_group_opt (0 per-step overhead).
        if (route_grp_opt_on && rgo::arm_shape(h.n_expert, h.n_used)) {
            rgo_caps.resize(m.L.size());
            for (size_t ip = 0; ip < m.L.size(); ++ip) {
                if (m.L[ip].exp_probs_b)
                    rgo_caps[ip] = rgo::device_caps(d, rlog, f32(m.L[ip].exp_probs_b), eids, wts, grp);
            }
        }
        // 4. Win #32 verified device-owned extents (0 per-step scan overhead, 0 extra VRAM).
        auto owned_f32 = [&](const W &w) -> size_t {
            if (!w || !w.p || !w.t || w.kind != K_RAW || w.t->type != G_F32) return 0;
            const size_t rem = owned_rem(w.p);
            return std::min<size_t>(rem, (size_t)w.t->bytes) / sizeof(float);
        };
        if (xS) xS_floats = std::min<size_t>(xS_floats, owned_rem(reinterpret_cast<const uint8_t *>(xS)) / sizeof(float));
        if (xHp) xHp_u16 = std::min<size_t>(xHp_u16, owned_rem(reinterpret_cast<const uint8_t *>(xHp)) / sizeof(uint16_t));
        if (xdPe) xdPe_u16 = std::min<size_t>((size_t)4 * xe_slot(), owned_rem(reinterpret_cast<const uint8_t *>(xdPe)) / sizeof(uint16_t));
        for (size_t i = 0; i < mix_qall_host.size(); ++i) {
            const size_t rem_f = owned_rem(reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(mix_qall_host[i]))) / sizeof(float);
            mix_qall_ext[i] = std::min<size_t>(mix_qall_ext[i], rem_f);
        }
        mfo_escale_floats.assign(m.L.size(), 0);
        xq_down_s_floats.assign(m.L.size(), 0);
        xq_conv_w_floats.assign(m.L.size(), 0);
#ifndef INK_WIDE_MULTI
        wo_conv_w_floats.assign(m.L.size(), 0);
#endif
        aip_attn_q_floats.assign(m.L.size(), 0);
        aip_attn_norm_floats.assign(m.L.size(), 0);
        aip_q_norm_floats.assign(m.L.size(), 0);
        aip_k_norm_floats.assign(m.L.size(), 0);
        aip_v_norm_floats.assign(m.L.size(), 0);
        ffn_norm_floats.assign(m.L.size(), 0);
        ffn_q_floats.assign(m.L.size(), 0);
        mixb_floats = mixb ? std::min<size_t>((size_t)3 * (size_t)T * (size_t)h.n_embd,
                                              owned_rem(reinterpret_cast<const uint8_t *>(mixb)) / sizeof(float))
                           : 0u;
        gu_w_bytes.assign(m.L.size(), 0);
        dn_w_bytes.assign(m.L.size(), 0);
        for (size_t ip = 0; ip < m.L.size(); ++ip) {
            const Layer &l = m.L[ip];
            mfo_escale_floats[ip] = owned_f32(l.gate_up_s);
            xq_down_s_floats[ip] = owned_f32(l.down_s);
            xq_conv_w_floats[ip] = owned_f32(l.ffn_post_conv);
#ifndef INK_WIDE_MULTI
            wo_conv_w_floats[ip] = owned_f32(l.attn_post_conv);
#endif
            aip_attn_q_floats[ip] = owned_f32(l.attn_res_query);
            aip_attn_norm_floats[ip] = owned_f32(l.attn_norm);
            aip_q_norm_floats[ip] = owned_f32(l.q_inp_norm);
            aip_k_norm_floats[ip] = owned_f32(l.k_inp_norm);
            aip_v_norm_floats[ip] = owned_f32(l.v_inp_norm);
            ffn_norm_floats[ip] = owned_f32(l.ffn_norm);
            ffn_q_floats[ip] = owned_f32(l.ffn_res_query);
            if (ip < gu_dec.size() && gu_dec[ip].kind == K_XQ && gu_dec[ip].p) {
                const size_t rem = owned_rem(gu_dec[ip].p);
                const size_t exact = gu_dec[ip].t ? gu_dec[ip].rb * (size_t)gu_dec[ip].t->rows() : rem;
                gu_w_bytes[ip] = std::min<size_t>(exact, rem);
            }
            if (ip < dn_dec.size() && dn_dec[ip].kind == K_XQ && dn_dec[ip].p) {
                const size_t rem = owned_rem(dn_dec[ip].p);
                const size_t exact = dn_dec[ip].t ? dn_dec[ip].rb * (size_t)dn_dec[ip].t->rows() : rem;
                dn_w_bytes[ip] = std::min<size_t>(exact, rem);
            }
        }
        // 5. Win #34/#35 verified device-owned extents (flat per-layer / W::w_bytes / sorted fixed buffer spans; 0 per-step hash/linear scan).
        if (xP) {
            const size_t rem_u16 = owned_rem(reinterpret_cast<const uint8_t *>(xP)) / sizeof(uint16_t);
            xP_u16 = std::min<size_t>({xP_u16, xnp, rem_u16});
            xnp_u16 = std::min<size_t>(xnp, rem_u16);
        }
        if (xHp) xnh_u16 = std::min<size_t>(xnh, owned_rem(reinterpret_cast<const uint8_t *>(xHp)) / sizeof(uint16_t));
        if (xst.t0 && xst.n) {
            xst_cap = std::min<size_t>({xst_cap,
                                        owned_rem(reinterpret_cast<const uint8_t *>(xst.t0)) / sizeof(int32_t),
                                        owned_rem(reinterpret_cast<const uint8_t *>(xst.n)) / sizeof(int32_t)});
        } else {
            xst_cap = 0;
        }
        if (yk) yk_floats = std::min<size_t>((size_t)h.n_used * (size_t)T * (size_t)h.n_embd,
                                             owned_rem(reinterpret_cast<const uint8_t *>(yk)) / sizeof(float));
#ifndef INK_WIDE_MULTI
        if (xdP) xdP_bytes = owned_rem(reinterpret_cast<const uint8_t *>(xdP));
        if (xqX) xqX_floats = std::min<size_t>(xqX_floats, owned_rem(reinterpret_cast<const uint8_t *>(xqX)) / sizeof(float));
        if (grp.ecount) grp_ecount_cap = std::min<size_t>((size_t)h.n_expert, owned_rem(reinterpret_cast<const uint8_t *>(grp.ecount)) / sizeof(int32_t));
#endif
        if (eids) eids_cap = std::min<size_t>((size_t)h.n_used * T, owned_rem(reinterpret_cast<const uint8_t *>(eids)) / sizeof(int32_t));
        if (wts) wts_cap = std::min<size_t>((size_t)h.n_used * T, owned_rem(reinterpret_cast<const uint8_t *>(wts)) / sizeof(float));
#ifdef INK_WIDE_MULTI
        mrpw_bias_bytes.assign(m.L.size(), 0);
        for (size_t ip = 0; ip < m.L.size(); ++ip)
            mrpw_bias_bytes[ip] = owned_f32(m.L[ip].exp_probs_b) * sizeof(float);
        mrpw_base_caps = mrpw::BufBytes{};
        if (rlog) mrpw_base_caps.logits = std::min<size_t>((size_t)h.n_expert * (size_t)T * sizeof(float),
                                                           owned_rem(reinterpret_cast<const uint8_t *>(rlog)));
        mrpw_base_caps.ids = eids_cap * sizeof(int32_t);
        mrpw_base_caps.wts = wts_cap * sizeof(float);
        if (grp.slots) mrpw_base_caps.slots = std::min<size_t>(grp_slots_cap * sizeof(int32_t),
                                                               owned_rem(reinterpret_cast<const uint8_t *>(grp.slots)));
        if (wide_kmax > 0) {
            const size_t wide_cb = (size_t)xw::chunk_bound(wide_kmax, h.n_expert);
            mrpw_base_caps.count = (size_t)xw::C_N * sizeof(int32_t);
            mrpw_base_caps.cexp = wide_cb * sizeof(int32_t);
            mrpw_base_caps.cs0 = wide_cb * sizeof(int32_t);
            mrpw_base_caps.cn = wide_cb * sizeof(int32_t);
            mrpw_base_caps.cp0 = wide_cb * sizeof(int32_t);
            mrpw_base_caps.spad = (size_t)wide_kmax * sizeof(int32_t);
            mrpw_base_caps.spos = (size_t)wide_kmax * sizeof(int32_t);
        }
#endif
        if (cst) cst_floats = std::min<size_t>((size_t)(SB_MAX - 1) * h.n_app * conv_n, owned_rem(reinterpret_cast<const uint8_t *>(cst)) / sizeof(float));
        {
            const size_t conv_tot = (size_t)2 * conv_n * h.n_app;
            bool conv_ok = conv != nullptr && owned_rem(reinterpret_cast<const uint8_t *>(conv)) / sizeof(float) >= conv_tot;
            for (size_t s = 1; s < seqs.size() && conv_ok; ++s)
                conv_ok = seqs[s].conv != nullptr && owned_rem(reinterpret_cast<const uint8_t *>(seqs[s].conv)) / sizeof(float) >= conv_tot;
            conv_slot_floats = conv_ok ? (size_t)conv_n : 0;
        }
        act_e_bytes = (size_t)T * (size_t)h.n_embd * sizeof(float);
        for (const float *p : {inp[0], inp[1], inp[2], attn_out, ffn_inp, ffn_out})
            act_e_bytes = std::min<size_t>(act_e_bytes, owned_rem(reinterpret_cast<const uint8_t *>(p)));
        for (const float *p : lbuf)
            if (p) act_e_bytes = std::min<size_t>(act_e_bytes, owned_rem(reinterpret_cast<const uint8_t *>(p)));
#ifndef INK_WIDE_MULTI
        // Win #51B/51D verified device-owned extents (computed once at load, 0 hot-loop scans, 0 extra VRAM)
        if (m.output && m.output.p && m.output.t && m.output.kind == K_Q6_KP && m.output.t->type == G_Q6_K &&
            m.output.t->n_dims == 2 && m.output.t->ne.size() == 4 && m.output.t->ne[2] == 1 && m.output.t->ne[3] == 1 &&
            m.output.t->ne[1] >= 1 && m.output.t->ne[1] <= oq6::ROWS_MAX && m.output.t->rows() == m.output.t->ne[1]) {
            const size_t need = (size_t)m.output.t->ne[1] * m.output.rb;
            m.output.w_bytes = std::min<size_t>(owned_rem(m.output.p), need);
        }
        for (Layer &l : m.L) {
            W &gi = l.gate_inp;
            if (!gi || !gi.p || !gi.t || gi.kind != K_F32H || gi.t->type != G_F32 ||
                gi.t->n_dims != 2 || gi.t->ne.size() != 4 || gi.t->ne[2] != 1 || gi.t->ne[3] != 1 ||
                gi.t->ne[0] != (int64_t)h.n_embd || gi.t->ne[1] <= 0 || gi.t->rows() != gi.t->ne[1])
                continue;
            if (!wt.has(gi.t->name) || wt[gi.t->name] != gi.p) continue;
            const size_t need = (size_t)gi.t->rows() * (size_t)gi.t->ne[0] * 2u;
            if (gi.rb == (size_t)gi.t->ne[0] * 2u && gi.t->bytes >= (uint64_t)gi.t->rows() * (uint64_t)gi.t->ne[0] * 4u) {
                const size_t rem = owned_rem(gi.p);
                if (rem >= need) gi.w_bytes = std::min<size_t>(rem, need);
            }
        }
        nonwide_fx_floats = fx ? std::min<size_t>((size_t)T * (size_t)h.n_embd,
                                                  owned_rem(reinterpret_cast<const uint8_t *>(fx)) / sizeof(float))
                               : 0;
        nonwide_fxl_floats = fxl ? std::min<size_t>(xlane_floats(h.n_embd),
                                                    owned_rem(reinterpret_cast<const uint8_t *>(fxl)) / sizeof(float))
                                 : 0;
        nonwide_finl_floats = finl ? std::min<size_t>((size_t)SB_MAX * xlane_floats(h.n_embd),
                                                      owned_rem(reinterpret_cast<const uint8_t *>(finl)) / sizeof(float))
                                   : 0;
        nonwide_lg_floats = lg ? std::min<size_t>((size_t)h.vocab_padded * (size_t)tp2_lg_rows,
                                                  owned_rem(reinterpret_cast<const uint8_t *>(lg)) / sizeof(float))
                               : 0;
        ob_bytes = ob ? std::min<size_t>((size_t)T * (size_t)h.n_embd * sizeof(float),
                                         owned_rem(reinterpret_cast<const uint8_t *>(ob)))
                      : 0;
        tp2_moe_floats = moe ? std::min<size_t>((size_t)T * (size_t)h.n_embd,
                                                owned_rem(reinterpret_cast<const uint8_t *>(moe)) / sizeof(float))
                             : 0;
        tp2_rlog_floats = rlog ? std::min<size_t>((size_t)T * (size_t)h.n_expert,
                                                  owned_rem(reinterpret_cast<const uint8_t *>(rlog)) / sizeof(float))
                               : 0;
        rprob_floats = rprob ? std::min<size_t>((size_t)SB_MAX * (size_t)rgo::NE,
                                                owned_rem(reinterpret_cast<const uint8_t *>(rprob)) / sizeof(float))
                             : 0;
        rscore_floats = rscore ? std::min<size_t>((size_t)SB_MAX * (size_t)rgo::NE,
                                                  owned_rem(reinterpret_cast<const uint8_t *>(rscore)) / sizeof(float))
                               : 0;
        tp2_bias_floats.assign(m.L.size(), 0);
        for (size_t ip = 0; ip < m.L.size(); ++ip) tp2_bias_floats[ip] = owned_f32(m.L[ip].exp_probs_b);
#endif
        {
            const size_t qd_f = (size_t)T * (size_t)h.n_head * (size_t)h.head_dim;
            const size_t kd_f = (size_t)T * (size_t)h.n_head_kv * (size_t)h.head_dim;
            const size_t dyn_f = (size_t)T * (size_t)h.n_head_kv * (size_t)h.n_conv;
            const size_t r_f = (size_t)T * (size_t)h.n_head * (size_t)h.n_rel;
            const size_t sk_f = (size_t)T * (size_t)h.n_head;
            auto cap_b = [&](const float *p, size_t n_f) {
                return std::min<size_t>(n_f * sizeof(float), owned_rem(reinterpret_cast<const uint8_t *>(p)));
            };
            xe_y_bytes[0] = cap_b(Q, qd_f);
            xe_y_bytes[1] = cap_b(Kr, kd_f);
            xe_y_bytes[2] = cap_b(Vr, kd_f);
            xe_y_bytes[3] = cap_b(dynK, dyn_f);
            xe_y_bytes[4] = cap_b(dynV, dyn_f);
            xe_y_bytes[5] = cap_b(R, r_f);
            xe_y_bytes[6] = cap_b(sinks, sk_f);
            xe_y_bytes[7] = cap_b(gate, qd_f);
            q_floats = xe_y_bytes[0] / sizeof(float);
            sinks_floats = xe_y_bytes[6] / sizeof(float);
            gate_floats = xe_y_bytes[7] / sizeof(float);
            att_floats = cap_b(att, qd_f) / sizeof(float);
            tab_floats = owned_rem(reinterpret_cast<const uint8_t *>(tab)) / sizeof(float);
        }
        swa_k_halves.assign(h.n_app, 0);
        swa_v_halves.assign(h.n_app, 0);
        for (int a = a0; a < a1; ++a) {
            if (!h.swa[a]) continue;
            const bool r = kmask[a] != 0x7fffffff;
            const size_t k_exp = (size_t)(r ? kvl[a] : cap) * (size_t)kd;
            const size_t v_exp = (size_t)(r ? kvl[a] : (vld ? vld : cap)) * (size_t)kd;
            size_t kc = Kc[a] ? std::min<size_t>(k_exp, owned_rem(reinterpret_cast<const uint8_t *>(Kc[a])) / sizeof(sycl::half)) : 0;
            size_t vc = Vc[a] ? std::min<size_t>(v_exp, owned_rem(reinterpret_cast<const uint8_t *>(Vc[a])) / sizeof(sycl::half)) : 0;
            for (size_t s = 1; s < seqs.size(); ++s) {
                kc = seqs[s].Kc[a] ? std::min<size_t>(kc, owned_rem(reinterpret_cast<const uint8_t *>(seqs[s].Kc[a])) / sizeof(sycl::half)) : 0;
                vc = seqs[s].Vc[a] ? std::min<size_t>(vc, owned_rem(reinterpret_cast<const uint8_t *>(seqs[s].Vc[a])) / sizeof(sycl::half)) : 0;
            }
            swa_k_halves[a] = kc;
            swa_v_halves[a] = vc;
        }
#ifdef INK_WIDE_MULTI
        rc_floats = Rc ? std::min<size_t>((size_t)T * (size_t)h.n_head * (size_t)h.n_rel,
                                          owned_rem(reinterpret_cast<const uint8_t *>(Rc)) / sizeof(float))
                       : 0;
        tau_all_floats = tau_all ? std::min<size_t>((size_t)cap,
                                                    owned_rem(reinterpret_cast<const uint8_t *>(tau_all)) / sizeof(float))
                                 : 0;
        awp_k_halves.assign(h.n_app, 0);
        awp_v_halves.assign(h.n_app, 0);
        for (int a = a0; a < a1; ++a) {
            if (h.swa[a]) {
                awp_k_halves[a] = swa_k_halves[a];
                awp_v_halves[a] = swa_v_halves[a];
            } else {
                const size_t k_exp = (size_t)cap * (size_t)kd;
                const size_t v_exp = (size_t)(vld ? vld : cap) * (size_t)kd;
                size_t kc = Kc[a] ? std::min<size_t>(k_exp, owned_rem(reinterpret_cast<const uint8_t *>(Kc[a])) / sizeof(sycl::half)) : 0;
                size_t vc = Vc[a] ? std::min<size_t>(v_exp, owned_rem(reinterpret_cast<const uint8_t *>(Vc[a])) / sizeof(sycl::half)) : 0;
                for (size_t s = 1; s < seqs.size(); ++s) {
                    kc = seqs[s].Kc[a] ? std::min<size_t>(kc, owned_rem(reinterpret_cast<const uint8_t *>(seqs[s].Kc[a])) / sizeof(sycl::half)) : 0;
                    vc = seqs[s].Vc[a] ? std::min<size_t>(vc, owned_rem(reinterpret_cast<const uint8_t *>(seqs[s].Vc[a])) / sizeof(sycl::half)) : 0;
                }
                awp_k_halves[a] = kc;
                awp_v_halves[a] = vc;
            }
        }
#endif
        awp_q_clip_f.assign(m.L.size(), 0);
        awp_k_conv_f.assign(m.L.size(), 0);
        awp_v_conv_f.assign(m.L.size(), 0);
        awp_rel_clip_f.assign(m.L.size(), 0);
        awp_rel_bias_f.assign(m.L.size(), 0);
        for (size_t ip = 0; ip < m.L.size(); ++ip) {
            const Layer &l = m.L[ip];
            awp_q_clip_f[ip] = owned_f32(l.q_clip);
            awp_k_conv_f[ip] = owned_f32(l.k_conv);
            awp_v_conv_f[ip] = owned_f32(l.v_conv);
            awp_rel_clip_f[ip] = owned_f32(l.rel_clip);
            awp_rel_bias_f[ip] = owned_f32(l.rel_bias);
        }
        for (size_t ip = 0; ip < gu_dec.size(); ++ip) {
            if (gu_dec[ip].kind == K_NVFP4P && gu_dec[ip].p && gu_dec[ip].t) {
                const size_t exact = gu_dec[ip].rb * (size_t)gu_dec[ip].t->rows();
                gu_w_bytes[ip] = std::min<size_t>(exact, owned_rem(gu_dec[ip].p));
            }
            if (ip < dn_dec.size() && dn_dec[ip].kind == K_NVFP4P && dn_dec[ip].p && dn_dec[ip].t) {
                const size_t exact = dn_dec[ip].rb * (size_t)dn_dec[ip].t->rows();
                dn_w_bytes[ip] = std::min<size_t>(exact, owned_rem(dn_dec[ip].p));
            }
        }
        for (Layer &l : m.L)
            for (W *w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wgate, &l.rel, &l.sink, &l.k_conv_proj, &l.v_conv_proj})
                if (*w && w->p && w->t && is_xe(w->kind)) {
                    const size_t rows = (size_t)w->t->rows(), cols = (size_t)w->t->ne[0];
                    size_t exact = 0;
                    if (w->kind == K_Q8_0E) exact = (rows / 16) * (cols / 256) * (size_t)xd::TG;
                    else if (w->kind == K_BF16E) exact = ((rows + 31) / 32 * 32) * cols * sizeof(uint16_t);
                    else if (w->kind == K_Q6_KE) exact = (rows / 16) * (cols / 256) * (size_t)xd::TG6;
#ifndef INK_WIDE_MULTI
                    else if (w->kind == K_Q6_KC) exact = q6c::Geo::make((int)rows, (int)cols).bytes(q6c::V_Q6C);
#endif
                    w->w_bytes = std::min<size_t>(exact, owned_rem(w->p));
                }
#ifndef INK_WIDE_MULTI
        // 6. Win #35 INK_NVSP=1: certified in-place SEP_PACK NVFP4 residual scale packing + load-time pre-unpacked RAW8
        // prompt sidecar (auto-skips with 0 B extra VRAM when headroom < 2.5 GiB or INK_NVSP=0).
        nvsp_view_gu.assign(m.L.size(), nvsp::CertView{});
        nvsp_view_dn.assign(m.L.size(), nvsp::CertView{});
        nvsp_raw8_gu.assign(m.L.size(), nullptr);
        nvsp_raw8_dn.assign(m.L.size(), nullptr);
        nvsp_raw8_gu_u32.assign(m.L.size(), 0);
        nvsp_raw8_dn_u32.assign(m.L.size(), 0);
        if (xmx && !split() && nvsp_on) {
            const int nvsp_nff = nff_wt_init;
            const bool nvsp_shape_ok =
                h.n_embd > 0 && h.n_embd % 128 == 0 && h.n_embd <= 4096 &&
                nvsp_nff > 0 && nvsp_nff % 64 == 0 && nvsp_nff <= 4096 &&
                h.n_expert > 0 && h.n_used > 0 &&
                xP && xHp && xS && yk && xst.t0 && xst.n && xst.count && xst.sm == 4 &&
                (reinterpret_cast<uintptr_t>(xP) % 64) == 0 && (reinterpret_cast<uintptr_t>(xHp) % 64) == 0 &&
                nvsp::gate_up_shape_ok(h.n_embd, nvsp_nff, xP, (size_t)h.n_embd) &&
                nvsp::a_ok(xP, xpp, h.n_embd) && nvsp::a_ok(xHp, xhpp, nvsp_nff) &&
                s3p::shape_ok(h.n_embd, nvsp_nff / 16, nvsp::S3_SR, nvsp::S3_PF) &&
                s3p::shape_ok(nvsp_nff, h.n_embd / 32, nvsp::S3_SR, nvsp::S3_PF) &&
                ((nvsp_nff / 16) % 4) == 0 && ((h.n_embd / 32) % 4) == 0;
            // Exclude any weight pointer shared with any non-eligible / mixed-format layer or non-MoE weight slot.
            std::set<const uint8_t *> forbidden_ptrs;
            auto forbid_ptr = [&](const uint8_t *p) { if (p) forbidden_ptrs.insert(p); };
            for (const W *mw : {&m.tok_embd, &m.tok_norm, &m.output, &m.output_norm,
                                &m.output_res_query, &m.loop_res_query, &m.loop_kv_res_query})
                forbid_ptr(mw->p);
            auto layer_eligible = [&](size_t ip) {
                return ip < gu_dec.size() && ip < dn_dec.size() &&
                       gu_dec[ip].kind == K_NVFP4P && dn_dec[ip].kind == K_NVFP4P;
            };
            for (size_t ip = 0; ip < m.L.size(); ++ip) {
                const Layer &l = m.L[ip];
                for (const W *w : {&l.wq, &l.wk, &l.wv, &l.wo, &l.wgate, &l.q_clip, &l.sink,
                                   &l.rel, &l.rel_bias, &l.rel_clip, &l.k_conv, &l.v_conv,
                                   &l.attn_post_conv, &l.ffn_post_conv, &l.attn_norm,
                                   &l.q_inp_norm, &l.k_inp_norm, &l.v_inp_norm,
                                   &l.k_conv_proj, &l.v_conv_proj, &l.attn_res_query, &l.ffn_res_query,
                                   &l.ffn_norm, &l.gate_inp, &l.exp_probs_b, &l.gate_up_s, &l.down_s})
                    forbid_ptr(w->p);
                for (int k = 0; k < 4; ++k) {
                    forbid_ptr(l.loop_down[k].p);
                    forbid_ptr(l.loop_gain[k].p);
                    forbid_ptr(l.loop_forget[k].p);
                }
                if (!layer_eligible(ip)) {
                    forbid_ptr(l.gate_up.p);
                    forbid_ptr(l.down.p);
                    if (ip < gu_dec.size()) forbid_ptr(gu_dec[ip].p);
                    if (ip < dn_dec.size()) forbid_ptr(dn_dec[ip].p);
                }
            }
            struct NvspItem {
                const uint8_t *ptr = nullptr;
                nvsp::Geo geo;
                size_t raw8_u32 = 0;
                uint32_t *raw8 = nullptr;
                nvsp::CertView view;
                bool want_raw8 = true;
            };
            std::vector<NvspItem> raw_items;
            std::map<const uint8_t *, size_t> raw_ptr_to_item;
            const int nvsp_ne = (tp2_slice_rank >= 0) ? tp2_ne_local : h.n_expert;
            auto consider = [&](const WView &v, size_t cap_b, int rows, int cols) {
                if (!v.p || !v.t || v.kind != K_NVFP4P) return;
                if (forbidden_ptrs.count(v.p)) return;
                if ((reinterpret_cast<uintptr_t>(v.p) % 64) != 0) { forbid_ptr(v.p); return; }
                if (v.t->ne[0] != (int64_t)cols || v.t->ne[1] != (int64_t)rows ||
                    v.t->rows() != (int64_t)nvsp_ne * (int64_t)rows) {
                    forbid_ptr(v.p);
                    return;
                }
                const size_t estride = v.rb * (size_t)v.t->ne[1];
                nvsp::Geo geo;
                if (nvsp::Geo::make(rows, cols, nvsp_ne, estride, geo) != nullptr ||
                    geo.steps % nvsp::TP != 0 || cap_b < geo.tensor_bytes) {
                    forbid_ptr(v.p);
                    return;
                }
                const int nwg_blk = (geo.nblk + nvsp::UNPACK_SG_PER_WG - 1) / nvsp::UNPACK_SG_PER_WG;
                if ((size_t)nwg_blk * (size_t)(nvsp::UNPACK_SG_PER_WG * 16) > (size_t)INT_MAX ||
                    (size_t)geo.ne > (size_t)INT_MAX) {
                    forbid_ptr(v.p);
                    return;
                }
                auto pit = raw_ptr_to_item.find(v.p);
                if (pit != raw_ptr_to_item.end()) {
                    if (!raw_items[pit->second].geo.same(geo)) forbid_ptr(v.p);
                    return;
                }
                const size_t need_u32 = nvsp::sc_scratch_need_u32(geo);
                if (need_u32 == 0) { forbid_ptr(v.p); return; }
                raw_ptr_to_item[v.p] = raw_items.size();
                raw_items.push_back(NvspItem{v.p, geo, need_u32, nullptr, {}});
            };
            if (nvsp_shape_ok) {
                for (size_t ip = 0; ip < m.L.size(); ++ip) {
                    if (!layer_eligible(ip)) continue;
                    consider(gu_dec[ip], gu_w_bytes[ip], 2 * nvsp_nff, h.n_embd);
                    consider(dn_dec[ip], dn_w_bytes[ip], h.n_embd, nvsp_nff);
                }
            }
            // Finalize non-forbidden items and compute exact sidecar/temp budgets.
            std::vector<NvspItem> items;
            std::map<const uint8_t *, size_t> ptr_to_item;
            bool overflow = false;
            size_t sidecar_bytes = 0, max_estride = 0, max_scr_words = 0;
            for (const auto &it : raw_items) {
                if (forbidden_ptrs.count(it.ptr)) continue;
                size_t need_b = 0, nd = 0, n_desc = 0;
                if (!dt::mul_ok(it.raw8_u32, sizeof(uint32_t), need_b) ||
                    !dt::mul_ok((size_t)it.geo.nblk, (size_t)it.geo.ngroups, nd) ||
                    !dt::mul_ok((size_t)it.geo.ne, nd, n_desc) || n_desc > SIZE_MAX - 2u ||
                    sidecar_bytes > SIZE_MAX - need_b) {
                    overflow = true;
                    break;
                }
                sidecar_bytes += need_b;
                max_estride = std::max(max_estride, it.geo.estride);
                max_scr_words = std::max(max_scr_words, n_desc + 2u);
                ptr_to_item[it.ptr] = items.size();
                items.push_back(it);
            }
            if (!raw_items.empty()) {
                constexpr size_t NVSP_MIN_HEADROOM = (size_t)5 << 29; // 2.5 GiB post-sidecar headroom
                size_t scr_bytes = 0, tmp_need = 0;
                const bool tmp_ok = !overflow && dt::mul_ok(max_scr_words, sizeof(uint32_t), scr_bytes) &&
                                    max_estride <= SIZE_MAX - scr_bytes;
                if (tmp_ok) tmp_need = max_estride + scr_bytes;
                const size_t reserve_need = std::max(NVSP_MIN_HEADROOM, tmp_need);
                const size_t budget_rem = d.limit() > d.allocated + d.hold ? d.limit() - d.allocated - d.hold : 0;
                size_t live_free = 0;
                const bool has_live_free = d.free_mem_opt(live_free);
                const size_t avail = has_live_free ? std::min(budget_rem, live_free) : budget_rem;

                const size_t full_tensor_count = items.size();
                bool full_fits = !items.empty() && !overflow && tmp_ok &&
                                 sidecar_bytes <= SIZE_MAX - reserve_need && avail >= sidecar_bytes + reserve_need;
                bool partial_used = false, hybrid_used = false;
                size_t alloc_scratch_u32 = 0;
                int admitted_layers = 0, tot_elig_layers = 0, admitted_visits = 0, tot_elig_visits = 0;
                std::vector<int> visits(m.L.size(), 0);
                for (int il = 0; il < h.n_app; ++il) {
                    const int ip = h.phys(il);
                    if (ip >= 0 && (size_t)ip < m.L.size()) ++visits[ip];
                }

                // 2-tier admission when full 40/40 persistent sidecars exceed headroom:
                //   Tier 1 (Win #58A, INK_NVFP4_PARTIAL_PACK=1): greedily admit persistent GU+DN layer pairs sorted by
                //           descending visit count (3x looped core -> 1x prelude -> 1x postlude), keeping >= 2.5 GiB headroom.
                //   Tier 2 (Win #59J, INK_NVFP4_SCRATCH_PACK=1): pack remaining non-sidecar layers in-place (0 B weight VRAM)
                //           backed by ONE shared 40.5 MiB RAW8 prompt scratch (nvsp::launch_prod2_via_scratch).
                if (!full_fits && (nvsp_partial_on || nvsp_scratch_on)) {
                    std::vector<size_t> order;
                    order.reserve(m.L.size());
                    for (size_t ip = 0; ip < m.L.size(); ++ip) {
                        if (!layer_eligible(ip)) continue;
                        if (!gu_dec[ip].p || !dn_dec[ip].p ||
                            forbidden_ptrs.count(gu_dec[ip].p) || forbidden_ptrs.count(dn_dec[ip].p) ||
                            !raw_ptr_to_item.count(gu_dec[ip].p) || !raw_ptr_to_item.count(dn_dec[ip].p))
                            continue;
                        order.push_back(ip);
                        ++tot_elig_layers;
                        tot_elig_visits += visits[ip];
                    }
                    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
                        return visits[a] > visits[b];
                    });
                    std::vector<NvspItem> partial_items;
                    std::map<const uint8_t *, size_t> partial_ptr_to_item;
                    size_t p_sidecar = 0, p_max_estride = 0, p_max_scr_words = 0;
                    if (nvsp_partial_on) {
                        for (size_t ip : order) {
                            std::vector<size_t> layer_new;
                            bool layer_ok = true;
                            for (const WView *wv : {&gu_dec[ip], &dn_dec[ip]}) {
                                if (!wv->p || forbidden_ptrs.count(wv->p)) { layer_ok = false; break; }
                                auto rit = raw_ptr_to_item.find(wv->p);
                                if (rit == raw_ptr_to_item.end()) { layer_ok = false; break; }
                                if (partial_ptr_to_item.count(wv->p)) continue; // already charged via alias
                                if (std::find(layer_new.begin(), layer_new.end(), rit->second) == layer_new.end()) {
                                    layer_new.push_back(rit->second);
                                }
                            }
                            if (!layer_ok) continue;
                            size_t next_sidecar = p_sidecar;
                            size_t next_max_estride = p_max_estride;
                            size_t next_max_scr_words = p_max_scr_words;
                            bool ovf = false;
                            for (size_t ri : layer_new) {
                                const auto &it = raw_items[ri];
                                size_t need_b = 0, nd = 0, n_desc = 0;
                                if (!dt::mul_ok(it.raw8_u32, sizeof(uint32_t), need_b) ||
                                    !dt::mul_ok((size_t)it.geo.nblk, (size_t)it.geo.ngroups, nd) ||
                                    !dt::mul_ok((size_t)it.geo.ne, nd, n_desc) || n_desc > SIZE_MAX - 2u ||
                                    next_sidecar > SIZE_MAX - need_b) {
                                    ovf = true;
                                    break;
                                }
                                next_sidecar += need_b;
                                next_max_estride = std::max(next_max_estride, it.geo.estride);
                                next_max_scr_words = std::max(next_max_scr_words, n_desc + 2u);
                            }
                            size_t next_scr_b = 0;
                            if (ovf || !dt::mul_ok(next_max_scr_words, sizeof(uint32_t), next_scr_b) ||
                                next_max_estride > SIZE_MAX - next_scr_b) {
                                continue;
                            }
                            const size_t next_tmp = next_max_estride + next_scr_b;
                            const size_t next_res = std::max(NVSP_MIN_HEADROOM, next_tmp);
                            if (next_sidecar > SIZE_MAX - next_res || avail < next_sidecar + next_res) continue;
                            for (size_t ri : layer_new) {
                                NvspItem add = raw_items[ri];
                                add.want_raw8 = true;
                                partial_ptr_to_item[add.ptr] = partial_items.size();
                                partial_items.push_back(add);
                            }
                            p_sidecar = next_sidecar;
                            p_max_estride = next_max_estride;
                            p_max_scr_words = next_max_scr_words;
                            ++admitted_layers;
                            admitted_visits += visits[ip];
                        }
                        if (!partial_items.empty()) partial_used = true;
                    }
                    if (nvsp_scratch_on) {
                        std::vector<size_t> rem_indices;
                        for (size_t ri = 0; ri < raw_items.size(); ++ri) {
                            const auto &it = raw_items[ri];
                            if (forbidden_ptrs.count(it.ptr) || partial_ptr_to_item.count(it.ptr)) continue;
                            if ((it.geo.steps % nvsp::TP) != 0 || it.raw8_u32 == 0) continue;
                            rem_indices.push_back(ri);
                        }
                        if (!rem_indices.empty()) {
                            size_t need_scr_u32 = 0, cand_max_estride = p_max_estride, cand_max_scr_words = p_max_scr_words;
                            bool ovf = false;
                            for (size_t ri : rem_indices) {
                                const auto &it = raw_items[ri];
                                size_t nd = 0, n_desc = 0;
                                if (!dt::mul_ok((size_t)it.geo.nblk, (size_t)it.geo.ngroups, nd) ||
                                    !dt::mul_ok((size_t)it.geo.ne, nd, n_desc) || n_desc > SIZE_MAX - 2u) {
                                    ovf = true;
                                    break;
                                }
                                need_scr_u32 = std::max(need_scr_u32, it.raw8_u32);
                                cand_max_estride = std::max(cand_max_estride, it.geo.estride);
                                cand_max_scr_words = std::max(cand_max_scr_words, n_desc + 2u);
                            }
                            size_t need_scr_b = 0, cand_scr_b = 0;
                            if (!ovf && need_scr_u32 > 0 &&
                                dt::mul_ok(need_scr_u32, sizeof(uint32_t), need_scr_b) &&
                                dt::mul_ok(cand_max_scr_words, sizeof(uint32_t), cand_scr_b) &&
                                cand_max_estride <= SIZE_MAX - cand_scr_b) {
                                const size_t cand_tmp = cand_max_estride + cand_scr_b;
                                // Reserve >= 1.0 GiB when d.hold==0 (covers ~0.84 GiB DFlash2 + margin), or >= 512 MiB
                                // when d.hold>0 (which already reserved 1.0 GiB for the drafter in budget_rem).
                                const size_t scratch_headroom = (d.hold > 0) ? ((size_t)512 << 20) : ((size_t)1024 << 20);
                                const size_t scratch_res = std::max(scratch_headroom, cand_tmp);
                                if (p_sidecar <= SIZE_MAX - need_scr_b &&
                                    (p_sidecar + need_scr_b) <= SIZE_MAX - scratch_res &&
                                    avail >= p_sidecar + need_scr_b + scratch_res) {
                                    for (size_t ri : rem_indices) {
                                        NvspItem add = raw_items[ri];
                                        add.want_raw8 = false;
                                        partial_ptr_to_item[add.ptr] = partial_items.size();
                                        partial_items.push_back(add);
                                    }
                                    p_max_estride = cand_max_estride;
                                    p_max_scr_words = cand_max_scr_words;
                                    alloc_scratch_u32 = need_scr_u32;
                                    hybrid_used = true;
                                }
                            }
                        }
                    }
                    if (!partial_items.empty()) {
                        items = std::move(partial_items);
                        ptr_to_item = std::move(partial_ptr_to_item);
                        sidecar_bytes = p_sidecar;
                        max_estride = p_max_estride;
                        max_scr_words = p_max_scr_words;
                        full_fits = true;
                    }
                }

                if (!full_fits) {
                    if (!items.empty() && !overflow) {
                        std::fprintf(stderr, "[nvsp] auto-skipped: need %.1f MiB sidecar + %.1f MiB headroom, %.1f MiB available (0 extra VRAM)\n",
                                     sidecar_bytes / 1048576.0, reserve_need / 1048576.0, avail / 1048576.0);
                    }
                } else {
                    const size_t nvsp_mark = d.mark();
                    uint8_t *tmp_p = nullptr;
                    uint32_t *scr_p = nullptr;
                    uint32_t *scr_shared = nullptr;
                    bool alloc_ok = true;
                    try {
                        for (auto &it : items) {
                            if (it.want_raw8) it.raw8 = d.alloc_aligned<uint32_t>(64, it.raw8_u32);
                        }
                        if (alloc_scratch_u32 > 0) scr_shared = d.alloc_aligned<uint32_t>(64, alloc_scratch_u32);
                        tmp_p = d.alloc_aligned<uint8_t>(64, max_estride);
                        scr_p = d.alloc_aligned<uint32_t>(64, max_scr_words);
                    } catch (const std::exception &e) {
                        d.release_to(nvsp_mark);
                        for (auto &it : items) it.raw8 = nullptr;
                        scr_shared = nullptr;
                        alloc_ok = false;
                        std::fprintf(stderr, "[nvsp] auto-skipped: allocation failed (%s) (0 extra VRAM)\n", e.what());
                    }
                    if (alloc_ok) {
                        struct TempGuard {
                            Device &dev; uint8_t *t; uint32_t *s;
                            ~TempGuard() {
                                try { dev.q.wait(); } catch (...) {}
                                if (s) try { dev.release(s); } catch (...) {}
                                if (t) try { dev.release(t); } catch (...) {}
                            }
                        } tmp_guard{d, tmp_p, scr_p};
                        int n_ok = 0, n_persist_ok = 0, n_scratch_ok = 0;
                        size_t kept_sidecar_bytes = 0;
                        uint64_t tot_pay = 0, tot_raw = 0;
                        for (auto &it : items) {
                            if (!it.want_raw8 &&
                                (!scr_shared || (reinterpret_cast<uintptr_t>(scr_shared) % 64) != 0 ||
                                 alloc_scratch_u32 < it.raw8_u32 || (it.geo.steps % nvsp::TP) != 0)) {
                                std::fprintf(stderr, "[nvsp] scratch-backed tensor fallback to incumbent: scratch precondition failed\n");
                                continue;
                            }
                            nvsp::Cert c = nvsp::pack_tensor(d.q, const_cast<uint8_t *>(it.ptr), it.geo,
                                                             nvsp::Arm::SEP_PACK, tmp_p, max_estride, scr_p, max_scr_words);
                            if (c.ok) {
                                const nvsp::CertView cv = nvsp::CertView::from(c);
                                if (it.want_raw8) {
                                    const nvsp::UnpackScalesPlan up = nvsp::UnpackScalesPlan::make(
                                        nvsp::UnpackScalesViewArgs{cv, it.raw8, it.raw8_u32});
                                    nvsp::launch_unpack_scales(d.q, up).wait_and_throw();
                                    kept_sidecar_bytes += it.raw8_u32 * sizeof(uint32_t);
                                    ++n_persist_ok;
                                } else {
                                    it.raw8 = nullptr;
                                    it.raw8_u32 = 0;
                                    ++n_scratch_ok;
                                }
                                tot_pay += c.payload_bytes + (uint64_t)c.geo.ne * (uint64_t)c.geo.desc_bytes;
                                tot_raw += (uint64_t)c.geo.ne * (uint64_t)c.geo.scale_bytes;
                                it.view = cv;
                                ++n_ok;
                            } else {
                                if (it.raw8) d.release(it.raw8);
                                it.raw8 = nullptr;
                                it.raw8_u32 = 0;
                                std::fprintf(stderr, "[nvsp] tensor fallback to incumbent: %s\n", c.why.c_str());
                            }
                        }
                        if (scr_shared) {
                            if (n_scratch_ok > 0) {
                                nvsp_scratch = scr_shared;
                                nvsp_scratch_u32 = alloc_scratch_u32;
                            } else {
                                d.release(scr_shared);
                                scr_shared = nullptr;
                                alloc_scratch_u32 = 0;
                            }
                        }
                        auto can_publish = [&](const NvspItem &it) -> bool {
                            if (!it.view.ok()) return false;
                            if (it.raw8 != nullptr) return it.raw8_u32 >= nvsp::sc_scratch_need_u32(it.geo);
                            return nvsp_scratch != nullptr && nvsp_scratch_u32 >= nvsp::sc_scratch_need_u32(it.geo);
                        };
                        int packed_layers = 0, packed_visits = 0;
                        for (size_t ip = 0; ip < m.L.size(); ++ip) {
                            if (!layer_eligible(ip)) continue;
                            auto git = ptr_to_item.find(gu_dec[ip].p);
                            if (git != ptr_to_item.end() && can_publish(items[git->second])) {
                                nvsp_view_gu[ip] = items[git->second].view;
                                nvsp_raw8_gu[ip] = items[git->second].raw8;
                                nvsp_raw8_gu_u32[ip] = items[git->second].raw8_u32;
                            }
                            auto dit = ptr_to_item.find(dn_dec[ip].p);
                            if (dit != ptr_to_item.end() && can_publish(items[dit->second])) {
                                nvsp_view_dn[ip] = items[dit->second].view;
                                nvsp_raw8_dn[ip] = items[dit->second].raw8;
                                nvsp_raw8_dn_u32[ip] = items[dit->second].raw8_u32;
                            }
                            if (nvsp_view_gu[ip].ok() && nvsp_view_dn[ip].ok()) {
                                ++packed_layers;
                                packed_visits += visits[ip];
                            }
                        }
                        const size_t kept_scratch_bytes = nvsp_scratch ? nvsp_scratch_u32 * sizeof(uint32_t) : 0u;
                        const size_t kept_total_bytes = kept_sidecar_bytes + kept_scratch_bytes;
                        if (hybrid_used) {
                            std::fprintf(stderr,
                                         "[nvsp] hybrid-pack: %d/%d layers (%d/%zu tensors: %d persistent %.1f MiB + %d scratch-backed %.1f MiB shared scratch, %d/%d visits, %.1f MiB headroom)\n",
                                         packed_layers, tot_elig_layers, n_ok, full_tensor_count,
                                         n_persist_ok, kept_sidecar_bytes / 1048576.0,
                                         n_scratch_ok, kept_scratch_bytes / 1048576.0,
                                         packed_visits, tot_elig_visits,
                                         (avail >= kept_total_bytes ? (avail - kept_total_bytes) : 0u) / 1048576.0);
                        } else if (partial_used) {
                            std::fprintf(stderr,
                                         "[nvsp] partial-pack: admitted %d/%d layers (%d/%zu tensors, %d/%d visits, %.1f MiB sidecar, %.1f MiB headroom)\n",
                                         admitted_layers, tot_elig_layers, n_ok, full_tensor_count, admitted_visits, tot_elig_visits,
                                         kept_sidecar_bytes / 1048576.0,
                                         (avail >= kept_sidecar_bytes ? (avail - kept_sidecar_bytes) : 0u) / 1048576.0);
                        } else {
                            std::fprintf(stderr, "[nvsp] packed %d/%zu NVFP4 tensors in-place (SEP_PACK, %.1f%% scale bytes) + pre-unpacked RAW8 sidecar %.1f MiB\n",
                                         n_ok, items.size(), tot_raw ? 100.0 * (double)tot_pay / (double)tot_raw : 0.0,
                                         kept_sidecar_bytes / 1048576.0);
                        }
                    }
                }
            }
        }
#endif
    }

#ifndef INK_WIDE_MULTI
    void reset_tp2_local() {
        n_past = 0;
        d.q.memset(conv, 0, sizeof(float) * (size_t)2 * conv_n * m.hp.n_app);
        tp2_sync();
        cpar = 0;
        tp2_greedy_ready = false;
        wsam_reset_ready();
    }
#endif

    void reset() {
        wsam_reset_ready();
        if (on_drafter_reset) on_drafter_reset();
#ifndef INK_WIDE_MULTI
        if (tp2_rank == 0 && tp2 && tp2_world >= 2) {
            tp2->worker.run_all(tp2_world, [&](int r) { tp2_peers[r]->reset_tp2_local(); });
            return;
        }
#endif
#ifdef INK_WIDE_MULTI
        if (prev && seqs.size() > 1) sync_seq();
#endif
        if (prev) shard_drop(); // (the views of both engines come back; the driver resets the last engine)
        if (prev) prev->reset();
        n_past = 0;
        d.q.memset(conv, 0, sizeof(float) * (size_t)2 * conv_n * m.hp.n_app).wait();
        cpar = 0;
    }

    // sequence s becomes the bound one (its state in the members; the one bound before goes to seqs[]): step(), feed(),
    // next_token() and reset() then work on it
    void swap_state(SeqState &s) {
        std::swap(Kc, s.Kc); std::swap(Vc, s.Vc); std::swap(conv, s.conv); std::swap(cpar, s.cpar);
        std::swap(n_past, s.n_past); std::swap(last_tok, s.last_tok); std::swap(samp, s.samp); std::swap(samp_seed, s.samp_seed);
    }
    void bind(int s) {
        wsam_reset_ready();
        if (s < 0 || s >= (int)seqs.size()) throw std::runtime_error("engine: no sequence " + std::to_string(s));
#ifdef INK_WIDE_MULTI
        if (prev && seqs.size() > 1) {
            if (prev->seqs.size() != seqs.size()) throw std::runtime_error("engine: split stages have different slot counts");
            sync_seq();
            prev->bind(s);
        }
#else
        if (tp2_rank == 0 && tp2 && tp2_world >= 2)
            for (int r = 1; r < tp2_world; ++r) tp2_peers[r]->bind(s);
#endif
        if (s == bound) return;
        swap_state(seqs[bound]); // the bound state goes home; the members hold seqs[bound]'s empty one
        swap_state(seqs[s]);
        bound = s;
    }
#ifdef INK_WIDE_MULTI
    int seq_cpar(int s) const { return s == bound ? cpar : seqs[s].cpar; }
    void sync_seq() const {
        if (!prev || seqs.size() <= 1) return;
        if (prev->seqs.size() != seqs.size() || prev->bound != bound)
            throw std::runtime_error("engine: split stages are bound to different slots");
        for (int s = 0; s < (int)seqs.size(); ++s)
            if (!multi::split_slot_state_equal(prev->seq_past(s), prev->seq_cpar(s), seq_past(s), seq_cpar(s)))
                throw std::runtime_error("engine: split stages disagree about slot position or convolution parity");
        prev->sync_seq();
    }
    void poison_rows(const int *seq, int n) noexcept {
        for (Engine *x = this; x; x = x->prev) {
            for (int t = 0; t < n; ++t) {
                const int s = seq[t];
                if (s >= 0 && s < (int)x->seqs.size()) {
                    int &position = s == x->bound ? x->n_past : x->seqs[s].n_past;
                    int &parity = s == x->bound ? x->cpar : x->seqs[s].cpar;
                    multi::invalidate_split_slot(position, parity);
                    (s == x->bound ? x->last_tok : x->seqs[s].last_tok) = -1;
                }
            }
            try { x->d.q.wait(); } catch (...) {}
        }
    }
    struct BoundRecovery {
        Engine &e;
        int entered;
        bool armed = false;
        explicit BoundRecovery(Engine &x) : e(x), entered(std::uncaught_exceptions()) {}
        ~BoundRecovery() {
            if (armed && std::uncaught_exceptions() > entered) {
                const int s = e.bound;
                e.poison_rows(&s, 1);
            }
        }
    };
#endif
    int seq_past(int s) const { return s == bound ? n_past : seqs[s].n_past; }
#ifdef INK_WIDE_MULTI
    bool split_pipe_requested() const { return multi::env_bool("INK_SPLIT_PIPE", false); }
    bool split_pipe_admitted() const {
        return split_pipe_requested() && prev && !prev->prev && prev->next == this && pull && seqs.size() > 1 &&
               prev->seqs.size() == seqs.size() && prev->T == T && prev->cap == cap && a0 == 24 && a1 == 48 &&
               prev->a0 == 0 && prev->a1 == 24 && prev->d.index == 0 && d.index == 1 && &prev->d != &d;
    }
    void split_step_rows(const int32_t *tok, const int *seq, int n) {
        if (!prev || !pull || seqs.size() <= 1) throw std::runtime_error("step_rows: invalid split-wide coordinator");
        sync_seq();
        multi::validate_rows(seq, n, (int)seqs.size(), T, cap, mrow_dev != nullptr, [&](int s) { return seq_past(s); });
        multi::validate_rows(seq, n, (int)prev->seqs.size(), prev->T, prev->cap, prev->mrow_dev != nullptr,
                             [&](int s) { return prev->seq_past(s); });
        if (!tok) throw std::runtime_error("step_rows: missing split-wide tokens");
        for (int t = 0; t < n; ++t) {
            if (tok[t] < 0 || tok[t] >= m.hp.vocab) throw std::runtime_error("step_rows: split-wide token outside the logical vocabulary");
            if (seq_past(seq[t]) != prev->seq_past(seq[t])) throw std::runtime_error("step_rows: split stages have different row positions");
        }
        if (!mix_tab) throw std::runtime_error("step_rows: split-wide requires the default mix tables");
        const std::vector<int> cs = carry_set(false);
        const uint64_t carry_bytes = multi::validate_cut24_carry(cs, m.hp.n_embd, mix_nqa, n);
        const size_t nf = carry_floats(n, cs.size());
        if (carry_bytes != nf * sizeof(float)) throw std::runtime_error("step_rows: split carry ledger mismatch");
        if (chost.size() < nf) chost.resize(nf); // allocate before either stage can commit its batch
        for (int s : cs) {
            if (!prev->lbuf[s] || !lbuf[s] || !prev->tab_inv || !tab_inv || !prev->tab_sc || !tab_sc)
                throw std::runtime_error("step_rows: split carry source or destination is missing");
        }
        const bool saved_pull = pull;
        bool started = false;
        try {
            started = true;
            prev->step_rows_local(tok, seq, n); // exact ordered (slot, token) rows; head advances each once
            prev->carry_copy(chost.data(), n, true, cs);
            carry_copy(chost.data(), n, false, cs);
            pull = false;
            step_rows_local(tok, seq, n); // tail local rows: no recursive scalar pull, tail advances each once
            pull = saved_pull;
        } catch (...) {
            pull = saved_pull;
            if (started) poison_rows(seq, n);
            throw;
        }
    }
#endif
    // one token of each of n distinct sequences in one step: row t = tok[t] at the next position of sequence seq[t]. The
    // row-wise parts run as for n tokens (steps of 2-8 tokens give every row its one-token values, as the checks); the
    // convolutions and cache stores take each row's own state (fz::SeqRow tables), and each row's attention runs the
    // one-token kernels against its own caches. So every row gets the values of a one-token step of its sequence.
    // Logits of all rows stay on the card (next_rows()).
    void step_rows(const int32_t *tok, const int *seq, int n) {
        wsam_reset_ready();
        const HParams &h = m.hp;
#ifdef INK_WIDE_MULTI
        if (prev && pull) { split_step_rows(tok, seq, n); return; }
        multi_attn_groups.clear();
        multi_attn_layer = -1;
        multi::validate_rows(seq, n, (int)seqs.size(), T, cap, mrow_dev != nullptr, [&](int s) { return seq_past(s); });
        if (!(flash && flash_dec && dec_attn && fz::att_win_fused_on()))
            throw std::runtime_error("step_rows: needs the default attention paths (INK_FLASH, INK_FLASH_DEC, INK_DEC_ATTN, INK_ATT_WINF)");
#else
        if (n < 1 || n > SB_MAX || n > T || !mrow_dev) throw std::runtime_error("step_rows: 1 to " + std::to_string(SB_MAX) + " rows with INK_SEQS > 1");
        if (!(flash && flash_dec && dec_attn && fz::att_win_fused_on()))
            throw std::runtime_error("step_rows: needs the default attention paths (INK_FLASH, INK_FLASH_DEC, INK_DEC_ATTN, INK_ATT_WINF)");
        for (int t = 0; t < n; ++t) {
            if (seq[t] < 0 || seq[t] >= (int)seqs.size()) throw std::runtime_error("step_rows: no sequence " + std::to_string(seq[t]));
            for (int u = 0; u < t; ++u) if (seq[u] == seq[t]) throw std::runtime_error("step_rows: a sequence twice");
            if (seq_past(seq[t]) + 1 > cap) throw std::runtime_error("engine: context full");
        }
#endif
        for (int il = 0; il < h.n_app; ++il)
            for (int t = 0; t < n; ++t) {
                const int s = seq[t];
                float *cv = s == bound ? conv : seqs[s].conv;
                const int cp = s == bound ? cpar : seqs[s].cpar, pos = seq_past(s);
                fz::SeqRow &r = mrow_host[(size_t)il * n + t];
                r.st_in = cv + ((size_t)cp * h.n_app + il) * conv_n;
                r.st_out = cv + ((size_t)(cp ^ 1) * h.n_app + il) * conv_n;
                r.Kc = (s == bound ? Kc : seqs[s].Kc)[il];
                r.Vc = (s == bound ? Vc : seqs[s].Vc)[il];
                r.tau = tau_all + pos;
                r.pos = pos;
                r.pad = 0;
            }
        // (no wait: the queue runs in order, and mrow_host is not written again before next_rows() has waited)
#ifdef INK_WIDE_MULTI
        if (ring9_active) {
            const size_t nr = (size_t)h.n_app * n;
            if (!swa9::ring9_prep_rows(mrow_host.data(), mrow_host.data() + nr, (int)nr))
                throw std::runtime_error("engine: a row position past MAX_ATTN_POS");
            d.q.memcpy(mrow_dev, mrow_host.data(), sizeof(fz::SeqRow) * 2 * nr); // live rows + packed slot table
        } else
#endif
        d.q.memcpy(mrow_dev, mrow_host.data(), sizeof(fz::SeqRow) * (size_t)h.n_app * n);
        float *ft = feat;
        auto os = std::exchange(on_step, nullptr);
        auto ds = std::exchange(on_drafter_step, nullptr);
        const bool al = all_logits, hl = host_logits, ks = keep_states;
        feat = nullptr; all_logits = true; host_logits = false; keep_states = false; mrows = true;
        try { step(tok, n); } catch (...) {
            wsam_reset_ready();
            feat = ft; on_step = std::move(os); on_drafter_step = std::move(ds); all_logits = al; host_logits = hl; keep_states = ks; mrows = false;
            throw;
        }
        feat = ft; on_step = std::move(os); on_drafter_step = std::move(ds); all_logits = al; host_logits = hl; keep_states = ks; mrows = false;
        for (int t = 0; t < n; ++t) {
            const int s = seq[t];
            if (s == bound) { n_past += 1; cpar ^= 1; }
            else { seqs[s].n_past += 1; seqs[s].cpar ^= 1; }
        }
    }
#ifdef INK_WIDE_MULTI
    // One stage's existing per-slot descriptor construction, launches and host commit. The coordinator keeps pull=false
    // for the whole pipeline scope, so neither this method nor scalar step() can recursively pull the other engine.
    void step_rows_local(const int32_t *tok, const int *seq, int n) {
        if (prev && pull) throw std::runtime_error("step_rows: local tail called with split pull enabled");
        step_rows(tok, seq, n);
    }
    // Tail-local token selection. The pipeline coordinator owns cross-engine feedback and recovery; this primitive never
    // traverses prev, synchronizes slot states, or poisons a stage while its owner may still be running.
    void next_rows_local(const int *seq, int n, int32_t *out) {
        const HParams &h = m.hp;
        bool has_sample = false;
        for (int t = 0; t < n; ++t) {
            const int s = seq[t];
            has_sample |= (s == bound ? samp : seqs[s].samp).T > 0.0f;
        }
        const bool wsam_hit = !has_sample && wsam_ids_ready_n == n && wsam_ids_out == ids &&
                              wsam_ids_lg == lg && wsam_ids_ld == (size_t)h.vocab_padded;
        wsam_reset_ready();
        if (!has_sample) {
            if (!wsam_hit)
                // argmax_rows2 has two physical passes; pr records only the event returned by pass two.
                pr("argmax", ops::argmax_rows2(d.q, lg, h.vocab_padded, h.vocab, n, ids, amx_v, amx_i));
        } else
            for (int t = 0; t < n; ++t) {
                const int s = seq[t];
                const ops::SampleArgs &sa = s == bound ? samp : seqs[s].samp;
                const float *row = lg + (size_t)t * h.vocab_padded;
                if (sa.T > 0.0f) {
                    ops::SampleArgs a = sa;
                    a.u[0] = ops::sample_u(s == bound ? samp_seed : seqs[s].samp_seed, seq_past(s));
                    pr("sample", ops::sample_rows(d.q, row, h.vocab_padded, h.vocab, 1, a, ids + t));
                } else
                    pr("argmax", ops::argmax_rows2(d.q, row, h.vocab_padded, h.vocab, 1, ids + t, amx_v, amx_i));
            }
        d.q.memcpy(out, ids, sizeof(int32_t) * (size_t)n).wait_and_throw();
        d.rethrow_async_error();
        for (int t = 0; t < n; ++t) (seq[t] == bound ? last_tok : seqs[seq[t]].last_tok) = out[t];
    }
#endif
    // the next token of each row of the last step_rows (each sequence's sampling, else greedy), as next_token() would
    // choose it for that sequence alone; out[t] for row t, which also becomes the sequence's last_tok
    void next_rows(const int *seq, int n, int32_t *out) {
#ifdef INK_WIDE_MULTI
        try {
            next_rows_local(seq, n, out);
            if (prev && seqs.size() > 1)
                for (int t = 0; t < n; ++t) {
                    const int s = seq[t];
                    (s == prev->bound ? prev->last_tok : prev->seqs[s].last_tok) = out[t]; // explicit tail IDs, never head sampling
                }
        } catch (...) {
            if (prev && seqs.size() > 1) poison_rows(seq, n);
            throw;
        }
#else
        const HParams &h = m.hp;
        bool has_sample = false;
        for (int t = 0; t < n; ++t) {
            const int s = seq[t];
            has_sample |= (s == bound ? samp : seqs[s].samp).T > 0.0f;
        }
        const bool wsam_hit = !has_sample && wsam_ids_ready_n == n && wsam_ids_out == ids &&
                              wsam_ids_lg == lg && wsam_ids_ld == (size_t)h.vocab_padded;
        wsam_reset_ready();
        if (!wsam_hit) {
            for (int t = 0; t < n; ++t) {
                const int s = seq[t];
                const ops::SampleArgs &sa = s == bound ? samp : seqs[s].samp;
                const float *row = lg + (size_t)t * h.vocab_padded;
                if (sa.T > 0.0f) {
                    ops::SampleArgs a = sa;
                    a.u[0] = ops::sample_u(s == bound ? samp_seed : seqs[s].samp_seed, seq_past(s));
                    pr("sample", ops::sample_rows(d.q, row, h.vocab_padded, h.vocab, 1, a, ids + t));
                } else
                    pr("argmax", ops::argmax_rows2(d.q, row, h.vocab_padded, h.vocab, 1, ids + t, amx_v, amx_i));
            }
        }
        d.get(out, ids, n);
        for (int t = 0; t < n; ++t) (seq[t] == bound ? last_tok : seqs[seq[t]].last_tok) = out[t];
#endif
    }

#ifdef INK_WIDE_MULTI
    using SplitPipeRow = multi::SplitPipeRow;
    struct SplitPipeResult {
        uint64_t epoch = 0;
        std::span<const SplitPipeRow> rows;
        std::span<const int32_t> ids;
        std::span<const int> positions;
        std::span<const int> attention_groups;
    };
    struct SplitPipeHooks {
        // readback() stages optional device->host readbacks (e.g. logits) before retirement so any transfer error
        // stays recoverable; terminal() validates and classifies without emitting or polling. The planner then commits
        // retirement while holding the failure-latch lock; only after that commit may publish() write @@T/@@D.
        std::function<void(const SplitPipeResult &)> readback;
        std::function<std::vector<bool>(const SplitPipeResult &)> terminal;
        std::function<void(const SplitPipeResult &)> publish;
        std::function<bool()> drain;
        std::function<std::vector<SplitPipeRow>(int, const SplitPipeResult &)> next;
        std::function<void(const int *, int, const std::exception &)> poison;
    };

    // One head worker and the calling tail owner. A and B each own one compact host carry; a following head for a slot is
    // accepted only after that slot's previous tail result publishes. The execution planner is externally synchronized
    // by mu and is the same transition machine exercised by the host fake-event tests.
    void split_pipe_run(std::vector<SplitPipeRow> initial, const SplitPipeHooks &hooks) {
        using Cohort = multi::SplitPipeCohort;
        split_pipe_completion_failed = false;
        split_pipe_submissions = 0;
        if (!hooks.terminal || !hooks.publish || !hooks.drain || !hooks.next)
            throw std::runtime_error("split-pipe: missing scheduler hooks");
        if (!split_pipe_admitted()) throw std::runtime_error("split-pipe: topology is not admitted");
        if (initial.size() < 17 || initial.size() > 32) throw std::runtime_error("split-pipe: continuous decode needs 17..32 writers");
        Engine &head = *prev;
        sync_seq();
        multi::SplitPipeExecution execution((int)seqs.size(), m.hp.vocab, cap);
        const std::vector<int> cs = carry_set(false);
        head.validate_carry_pipe(16, true, cs);
        validate_carry_pipe(16, false, cs);

        std::vector<int> writer_slots;
        writer_slots.reserve(initial.size());
        for (const SplitPipeRow &r : initial) {
            writer_slots.push_back(r.slot);
            if (r.slot < 0 || r.slot >= (int)seqs.size() || !r.active || !r.pending_input || r.remaining_rounds < 1 ||
                r.input_id < 0 || r.input_id >= m.hp.vocab || r.pre_position < 0 || r.pre_position >= cap ||
                r.pre_cpar < 0 || r.pre_cpar > 1 || r.pre_position != seq_past(r.slot) || r.pre_position != head.seq_past(r.slot) ||
                r.pre_cpar != seq_cpar(r.slot) || r.pre_cpar != head.seq_cpar(r.slot))
                throw std::runtime_error("split-pipe: invalid immutable launch row");
        }
        const multi::SplitPipeCohorts cohorts = multi::split_pipe_cohorts(writer_slots, (int)seqs.size());
        if (cohorts.a.empty() || cohorts.b.empty()) throw std::runtime_error("split-pipe: both cohorts must be nonempty");

        struct Batch {
            std::vector<SplitPipeRow> rows;
            std::vector<int32_t> ids;
            std::vector<int> positions;
            std::vector<int> attention_groups;
            // Queue submissions read these host arrays. They stay alive through worker unwind, join and both recovery
            // drains; a block-local token array would be destroyed before a throwing H2D wait has drained its copy.
            std::array<int32_t, 16> tokens{};
            std::array<int, 16> slots{};
            std::array<std::pair<int, int32_t>, 16> feedback{};
            int feedback_n = 0;
            uint64_t epoch = 0;
            bool launch = false;
            bool ready = false;
        };
        std::array<Batch, 2> batches;
        std::array<std::vector<float>, 2> carry;
        for (Batch &b : batches) {
            b.rows.reserve(16); b.ids.reserve(16); b.positions.reserve(16); b.attention_groups.reserve(32);
        }
        for (auto &buffer : carry) buffer.resize(multi::SPLIT_PIPE_CARRY_BUFFER_BYTES / sizeof(float));

        std::array<std::vector<SplitPipeRow>, 2> pending;
        pending[0].reserve(cohorts.a.size()); pending[1].reserve(cohorts.b.size());
        const size_t na = cohorts.a.size();
        pending[0].insert(pending[0].end(), std::make_move_iterator(initial.begin()),
                          std::make_move_iterator(initial.begin() + (long)na));
        pending[1].insert(pending[1].end(), std::make_move_iterator(initial.begin() + (long)na),
                          std::make_move_iterator(initial.end()));

        std::mutex mu;
        std::condition_variable cv;
        bool closed = false;
        int head_queue[4] = {}, head_first = 0, head_count = 0, head_pending = 0;
        int tail_queue[2] = {}, tail_first = 0, tail_count = 0;
        std::exception_ptr first_error;

        auto prepare = [&](int c, std::vector<SplitPipeRow> &&rows, bool launch) {
            if (rows.size() > 16 || (launch && rows.empty())) throw std::runtime_error("split-pipe: invalid cohort size");
            Batch &b = batches[c];
            b.rows = std::move(rows);
            if (launch) for (const SplitPipeRow &r : b.rows) {
                if (r.slot < 0 || r.slot >= (int)seqs.size() || r.pre_position != seq_past(r.slot) ||
                    r.pre_position != head.seq_past(r.slot) || r.pre_cpar != seq_cpar(r.slot) ||
                    r.pre_cpar != head.seq_cpar(r.slot))
                    throw std::runtime_error("split-pipe: next-row state changed before submission");
            }
            b.ids.resize(b.rows.size());
            b.positions.resize(b.rows.size());
            b.attention_groups.clear();
            b.epoch = 0;
            b.launch = launch;
            b.ready = false;
        };
        auto queue_task = [&](int c, bool launch) {
            std::lock_guard<std::mutex> lock(mu);
            if (closed) throw std::runtime_error("split-pipe: dispatch is closed");
            if (head_count == 4 || (launch && tail_count == 2)) throw std::runtime_error("split-pipe: scheduler queue overflow");
            Batch &b = batches[c];
            b.launch = launch;
            head_queue[(head_first + head_count) % 4] = c;
            ++head_count;
            ++head_pending;
            if (launch) {
                tail_queue[(tail_first + tail_count) % 2] = c;
                ++tail_count;
            }
            cv.notify_all();
        };
        prepare(0, std::move(pending[0]), true);
        prepare(1, std::move(pending[1]), true);

        const bool saved_pull = pull, saved_head_pull = head.pull;
        multi::SplitPipeFailureStage main_stage = multi::SplitPipeFailureStage::WorkerStart;
        std::thread worker;
        try {
            pull = false;
            head.pull = false;
            worker = std::thread([&] {
                for (;;) {
                    int c = -1;
                    multi::SplitPipeFailureStage stage = multi::SplitPipeFailureStage::WorkerStart;
                    try {
                        {
                            std::unique_lock<std::mutex> lock(mu);
                            cv.wait(lock, [&] { return closed || head_count != 0; });
                            if (closed) return;
                            if (!head_count) continue;
                            c = head_queue[head_first];
                            head_first = (head_first + 1) % 4;
                            --head_count;
                            Batch &b = batches[c];
                            if (b.launch) {
                                stage = multi::SplitPipeFailureStage::HeadSubmit;
                                b.epoch = execution.begin_head(c == 0 ? Cohort::A : Cohort::B, b.rows, true);
                            }
                        }
                        Batch &b = batches[c];
                        for (int t = 0; t < b.feedback_n; ++t) {
                            const auto [slot, id] = b.feedback[t];
                            (slot == head.bound ? head.last_tok : head.seqs[slot].last_tok) = id;
                        }
                        if (b.launch) {
                            const int n = (int)b.rows.size();
                            for (int t = 0; t < n; ++t) { b.tokens[t] = b.rows[t].input_id; b.slots[t] = b.rows[t].slot; }
                            if (prof.on) std::fprintf(stderr, "[pipe] %.9f H%c begin epoch %llu rows %d\n", now_s(), 'A' + c,
                                                     (unsigned long long)b.epoch, n);
                            head.step_rows_local(b.tokens.data(), b.slots.data(), n);
                            stage = multi::SplitPipeFailureStage::D2H;
                            sycl::event copied = head.carry_copy_pipe(carry[c].data(), n, true, cs);
                            copied.wait_and_throw();
                            head.d.rethrow_async_error();
                            if (prof.on) std::fprintf(stderr, "[pipe] %.9f H%c end epoch %llu\n", now_s(), 'A' + c,
                                                     (unsigned long long)b.epoch);
                            std::lock_guard<std::mutex> lock(mu);
                            execution.complete_d2h(c == 0 ? Cohort::A : Cohort::B, b.epoch);
                            b.ready = true;
                        }
                        {
                            std::lock_guard<std::mutex> lock(mu);
                            --head_pending;
                            cv.notify_all();
                        }
                    } catch (...) {
                        std::lock_guard<std::mutex> lock(mu);
                        if (!first_error) first_error = std::current_exception();
                        execution.fail(stage, first_error);
                        closed = true;
                        cv.notify_all();
                        return;
                    }
                }
            });

            queue_task(0, true);
            queue_task(1, true);
            while (tail_count) {
                const int c = tail_queue[tail_first];
                Batch &b = batches[c];
                const Cohort cohort = c == 0 ? Cohort::A : Cohort::B;
                {
                    std::unique_lock<std::mutex> lock(mu);
                    cv.wait(lock, [&] { return closed || b.ready; });
                    if (closed) throw std::runtime_error("split-pipe: head worker failed");
                    execution.begin_tail(cohort, b.epoch);
                }
                const int n = (int)b.rows.size();
                for (int t = 0; t < n; ++t) { b.tokens[t] = b.rows[t].input_id; b.slots[t] = b.rows[t].slot; }
                main_stage = multi::SplitPipeFailureStage::H2D;
                if (prof.on) std::fprintf(stderr, "[pipe] %.9f T%c begin epoch %llu rows %d\n", now_s(), 'A' + c,
                                         (unsigned long long)b.epoch, n);
                sycl::event copied = carry_copy_pipe(carry[c].data(), n, false, cs);
                copied.wait_and_throw();
                d.rethrow_async_error();
                {
                    std::lock_guard<std::mutex> lock(mu);
                    if (closed) throw std::runtime_error("split-pipe: dispatch closed during tail input");
                    execution.complete_h2d(cohort, b.epoch);
                }
                main_stage = multi::SplitPipeFailureStage::TailSubmit;
                step_rows_local(b.tokens.data(), b.slots.data(), n);
                for (const SplitPipeRow &r : b.rows)
                    if (seq_past(r.slot) != r.pre_position + 1 || seq_cpar(r.slot) != (r.pre_cpar ^ 1))
                        throw std::runtime_error("split-pipe: tail position or parity does not match the immutable row");
                main_stage = multi::SplitPipeFailureStage::Sample;
                next_rows_local(b.slots.data(), n, b.ids.data());
                if (prof.on) std::fprintf(stderr, "[pipe] %.9f T%c ids epoch %llu\n", now_s(), 'A' + c,
                                         (unsigned long long)b.epoch);
                main_stage = multi::SplitPipeFailureStage::Readback;
                for (int t = 0; t < n; ++t) b.positions[t] = b.rows[t].pre_position + 1;
                b.attention_groups = multi_attn_groups;
                if (b.attention_groups.empty()) throw std::runtime_error("split-pipe: tail launched no full-attention group");
                SplitPipeResult result{b.epoch, b.rows, b.ids, b.positions, b.attention_groups};
                if (hooks.readback) hooks.readback(result);
                {
                    std::lock_guard<std::mutex> lock(mu);
                    if (closed) throw std::runtime_error("split-pipe: dispatch closed during readback");
                    execution.complete_sample(cohort, b.epoch);
                    execution.complete_ids(cohort, b.epoch, b.ids);
                }

                main_stage = multi::SplitPipeFailureStage::Publication;
                std::vector<bool> terminal = hooks.terminal(result);
                {
                    // The sibling worker takes this same lock before latching failure. Commit first, then emit: once
                    // publish() returns, a sibling failure can never add these delivered rows to its poison mask.
                    std::lock_guard<std::mutex> lock(mu);
                    if (closed) throw std::runtime_error("split-pipe: dispatch closed during publication");
                    execution.complete_logits(cohort, b.epoch);
                    execution.publish(cohort, b.epoch, terminal);
                    b.feedback_n = n;
                    for (int t = 0; t < n; ++t) b.feedback[t] = {b.rows[t].slot, b.ids[t]};
                }
                try {
                    hooks.publish(result);
                } catch (...) {
                    split_pipe_completion_failed = true;
                    throw;
                }
                const bool drain = hooks.drain();
                std::vector<SplitPipeRow> next;
                if (!drain) next = hooks.next(c, result);
                tail_first = (tail_first + 1) % 2;
                --tail_count;
                const bool launch = !next.empty();
                prepare(c, std::move(next), launch);
                queue_task(c, launch); // feedback-only tasks flush terminal mirrors before scalar callers resume
            }
            {
                std::unique_lock<std::mutex> lock(mu);
                cv.wait(lock, [&] { return closed || head_pending == 0; });
                if (closed) throw std::runtime_error("split-pipe: feedback worker failed");
                closed = true;
                cv.notify_all();
            }
            worker.join();
            split_pipe_submissions = execution.submissions();
            pull = saved_pull;
            head.pull = saved_head_pull;
            sync_seq();
        } catch (...) {
            std::exception_ptr error = std::current_exception();
            {
                std::lock_guard<std::mutex> lock(mu);
                if (!first_error) first_error = error;
                error = first_error;
                execution.fail(main_stage, error);
                split_pipe_submissions = execution.submissions();
                closed = true;
                cv.notify_all();
            }
            if (worker.joinable()) worker.join();
            // The head worker has ceased to exist, so ownership returns to the coordinator. Flush the newest feedback
            // even when dispatch closed before a feedback-only task ran; poisoning below then overrides unretired slots.
            for (const Batch &b : batches)
                for (int t = 0; t < b.feedback_n; ++t) {
                    const auto [slot, id] = b.feedback[t];
                    (slot == head.bound ? head.last_tok : head.seqs[slot].last_tok) = id;
                }
            // Both waits run before either async latch is consumed: a wait can invoke the handler and store an error.
            // A queue is cleanly drained only when its throwing wait succeeded and its latch was empty afterward.
            bool head_waited = false, tail_waited = false;
            try { head.d.q.wait_and_throw(); head_waited = true; } catch (...) {}
            try { d.q.wait_and_throw(); tail_waited = true; } catch (...) {}
            const std::exception_ptr head_async = head.d.take_async_error();
            const std::exception_ptr tail_async = d.take_async_error();
            const bool head_clean = head_waited && !head_async, tail_clean = tail_waited && !tail_async;
            if (!head_clean || !tail_clean) split_pipe_completion_failed = true;
            uint32_t mask = 0;
            {
                std::lock_guard<std::mutex> lock(mu);
                if (head_clean && tail_clean) {
                    execution.notify_drained(multi::SplitPipeWorker::Head);
                    execution.notify_drained(multi::SplitPipeWorker::Tail);
                }
                // An incomplete drain retires this worker. Still poison/report every submitted unretired row, but never
                // relabel that failed recovery as a clean planner drain or carry a consumed latch into a later request.
                mask = execution.failure_drained() ? execution.poisoned_mask() : execution.submitted_unretired_mask();
            }
            pull = saved_pull;
            head.pull = saved_head_pull;
            std::array<int, 32> affected{};
            int count = 0;
            for (int slot = 0; slot < (int)seqs.size(); ++slot) if (mask & (uint32_t{1} << slot)) affected[count++] = slot;
            if (count) poison_rows(affected.data(), count);
            try { sync_seq(); } catch (...) {}
            if (count && hooks.poison) {
                try {
                    std::rethrow_exception(error);
                } catch (const std::exception &ex) {
                    try { hooks.poison(affected.data(), count, ex); } catch (...) {}
                } catch (...) {}
            }
            std::rethrow_exception(error);
        }
    }
#endif

    // launch shapes per layout (tools/bench_gemv, card 3, 2026-11-22): rows per sub-group R, sub-groups per group
    // (honest timing from distinct copies, card 2-4, 2026-11-22: notes in README)
    static Tune tune(const W &w) {
        const int64_t rows = w.t->rows();
        switch (w.kind) {
        case K_Q8_0P: return rows <= 1024 ? Tune{1, 4} : Tune{2, 2};
        case K_Q6_KP: return Tune{2, 2}; // output too since the 4-values-at-a-time decode (720 vs 802 us)
        default: return w.t->ne[0] <= 64 ? Tune{2, 2} : Tune{1, 4}; // F32 / BF16 in the file layout
        }
    }
    static Tune tune_routed(const WView &v) { // IQ4 copies: one row per sub-group (their decode is the longer part)
        return (v.kind == K_IQ4_NLP || v.kind == K_IQ4_XSP) ? Tune{1, 2} : Tune{2, 2};
    }
    // several vectors: blocks of mr vectors per sub-group (bench_gemv BENCH_M=8, card 3, 2026-11-22)
    static Tune tune_m(const W &w) {
        switch (w.kind) {
        case K_Q8_0P: return Tune{2, 2, false, 8, false};
        case K_Q6_KP: return Tune{2, 2, false, 8, true};
        case K_NVFP4P: return Tune{2, 2, false, 8, false};
        default: return Tune{1, 4, false, 4, true};
        }
    }
    // y[t] = W x[t] for ntok vectors: one launch for the whole blocks of vectors, one for the rest
    // dense token-parallel kernels for this matrix at ntok tokens? (tools/bench_gemv BENCH_M=16..512, card 3,
    // 2026-11-22: Q8_0 / Q6_K / F32 2.5-4x from 16 tokens; F32 rows of 2304 need >= 128 tokens; few rows lose)
    bool dense_tiles(const W &w, int ntok, DTune &dt) const {
        // INK_DENSE_MINROWS (default 64): fewer rows go to the generic kernels; F32 / BF16 from INK_DENSE_MINROWS_F
        // (default 16: the 24-row sink product 61.7 -> 22.5 us per 1,024 tokens, INK_PROF card 3; 64 = before)
        static const int mrows = std::getenv("INK_DENSE_MINROWS") ? std::atoi(std::getenv("INK_DENSE_MINROWS")) : 64;
        static const int mrows_f = std::getenv("INK_DENSE_MINROWS_F") ? std::atoi(std::getenv("INK_DENSE_MINROWS_F")) : 16;
        const bool fb = (w.kind == K_RAW && (w.t->type == G_F32 || w.t->type == G_BF16)) || w.kind == K_F32H;
        if (!Xd || ntok < dense_min || w.t->ne[0] > XD_COLS || w.t->rows() < (fb ? mrows_f : mrows)) return false;
        // INK_DENSE_R / INK_DENSE_SGW: rows and sub-groups per work-group of the Q8_0 / Q6_K tiles from 64 tokens
        // (default 4 rows, 32 sub-groups; the same values. INK_PROF 3K prompt, card 3: attn_output 1,323 -> 935 us per
        // launch; rows are the independent sums a lane keeps going, 2 = before)
        static const int dr = std::getenv("INK_DENSE_R") ? std::atoi(std::getenv("INK_DENSE_R")) : 4;
        static const int dsg = std::getenv("INK_DENSE_SGW") ? std::max(1, std::atoi(std::getenv("INK_DENSE_SGW"))) : 32;
        switch (w.kind) {
        case K_Q8_0P: dt = ntok >= 64 ? DTune{dr, dsg} : DTune{1, 1}; return true;
        case K_Q6_KP: dt = ntok >= 64 ? DTune{dr, dsg} : DTune{1, 1}; return true;
        case K_F32H: // certified F32 halfwords (gemv2.hpp certify_half): the F32 tiles' shapes, LaneDec<pl::F32H>
        case K_RAW:
            // INK_DENSE_RF=<rows>,<sub-groups> (F32 / BF16 tiles from 64 tokens, the same values; default 4 rows, 32
            // sub-groups. INK_PROF 3K prompt, card 3: loop down products 137-140 -> 66-69 us, router 86.9 -> 34.0; 1,1 = before)
            if (w.t->type == G_F32 || w.t->type == G_BF16) {
                static const DTune rf = [] {
                    DTune t{4, 32};
                    if (const char *e = std::getenv("INK_DENSE_RF")) std::sscanf(e, "%d,%d", &t.R, &t.sgw);
                    return t;
                }();
                static const DTune rs = [] { // fewer than 64 rows (INK_DENSE_RFS; 2,4 22.6 us, 1,4 24.6, 1,8 24.5)
                    DTune t{2, 4};
                    if (const char *e = std::getenv("INK_DENSE_RFS")) std::sscanf(e, "%d,%d", &t.R, &t.sgw);
                    return t;
                }();
                dt = ntok < 64 ? DTune{1, 1} : w.t->rows() < 64 ? rs : rf;
                return w.t->ne[0] <= 64 || ntok >= 128;
            }
            // Q5_K (attn_q of layer 22, file layout): ran the generic multi-vector kernel in prompt steps
            if (w.t->type == G_Q5_K && q5k_tiles) { dt = ntok >= 64 ? DTune{dr, dsg} : DTune{1, 1}; return true; }
            return false;
        default: return false;
        }
    }
    // the parts of a step of n <= SB_MAX tokens (rows padded to 1, 2, 4 or 8) for the ESIMD kernels
    template <class F> static void with_mp(int n, F &&f) {
        if (n == 1) f.template operator()<1>();
        else if (n == 2) f.template operator()<2>();
        else if (n <= 4) f.template operator()<4>();
        else f.template operator()<8>();
    }
    void split_e(const float *x, int cols, int ntok, uint16_t *pe) {
        with_mp(ntok, [&]<int MP>() { pr("xe_split", xd::splite<MP>(d.q, x, cols, ntok, cols, pe)); });
    }
    void split_e3(const float *const *src, int cols, int ntok) {
        with_mp(ntok, [&]<int MP>() { pr("xe_split", xd::splite3<MP>(d.q, src[0], src[1], src[2], cols, ntok, cols,
                                                                       xdPe, xe_slot())); });
    }
    size_t owned_rem_of(const void *p) const { return d.owned_rem(p); }
    // one token: the jobs' P are the fp32 inputs (split inside the kernel); 2-8: PE parts from split_e
    bool xe_inside(int ntok) const { return ntok == 1; }
    void run_ej(const std::string &lab, const xd::EJobs &jb, int cols, int ntok) {
        if (ntok == 1) { pr(lab, xd::dgroupej<1, 128, true, true>(d.q, jb, cols, 1)); return; }
        with_mp(ntok, [&]<int MP>() { pr(lab, xd::dgroupej<MP>(d.q, jb, cols, ntok)); });
    }
    [[gnu::noinline]] bool try_run_rms_norm3_nopriv(const float *const in[3], float *const inp[3],
                                                    const float *const wn[3], const size_t wc[3],
                                                    float *ainl, size_t sbs, bool sb,
                                                    int E, int ntok, float eps) {
        if (!rms3_nopriv_on || ntok < 1 || E < 1) return false;
        const size_t row_el = static_cast<size_t>(ntok) * static_cast<size_t>(E);
        auto mk_job = [&](int j) -> rms3np::Job {
            rms3np::Job jb{};
            jb.x = in[j];
            jb.x_cap = in[j] ? std::min(row_el, d.owned_rem(in[j]) / sizeof(float)) : 0u;
            jb.ldx = E;
            jb.y = inp[j];
            jb.y_cap = inp[j] ? std::min(row_el, d.owned_rem(inp[j]) / sizeof(float)) : 0u;
            jb.ldy = E;
            jb.w = wn[j];
            jb.w_cap = wn[j] ? std::min(wc[j], d.owned_rem(wn[j]) / sizeof(float)) : 0u;
            jb.yl = (sb && ainl) ? (ainl + static_cast<size_t>(j) * sbs) : nullptr;
            jb.yl_cap = jb.yl ? std::min(sbs, d.owned_rem(jb.yl) / sizeof(float)) : 0u;
            return jb;
        };
        rms3np::Spec sp{};
        sp.j0 = mk_job(0);
        sp.j1 = mk_job(1);
        sp.j2 = mk_job(2);
        sp.n = E;
        sp.nrows = ntok;
        sp.eps = eps;
        std::optional<rms3np::Plan> plan;
        try {
            plan.emplace(rms3np::Plan::make(sp));
        } catch (const std::invalid_argument &) {
            return false;
        }
        pr("rms_norm3", rms3np::launch(d.q, *plan));
        return true;
    }
#ifndef INK_WIDE_MULTI
    // Win #58D: Zero-private-stack attn_prep dispatcher instantiating ONLY ApoDcNoPrivK & ApoRtNoPrivK<8, true>
    // (0 B private, 0 B spill, 1-bar wg_sum_1bar, 0-ULP bit-exact to apo::attn_prep_dc / apo::attn_prep_tiles<8, false>).
    [[gnu::noinline]] bool try_run_attn_prep_nopriv(const fz::PrepArgs &a, size_t conv_slot_f, aponp::Mode mode) {
        if (!apo_nopriv_on || a.mr != nullptr || a.tab == nullptr || a.q0 != 0 ||
            a.nkvh < 1 || a.nkvh > aponp::MAX_NKVH) {
            return false;
        }
        auto rem_f32 = [&](const void *p) -> size_t { return p ? (d.owned_rem(p) / sizeof(float)) : 0u; };
        auto rem_f16 = [&](const void *p) -> size_t { return p ? (d.owned_rem(p) / sizeof(uint16_t)) : 0u; };

        aponp::Spec sp{};
        sp.mode = mode;
        sp.D = 8;
        sp.TR = aponp::RT_BLK_FIXED;
        sp.S = 2;
        sp.bias_first = true;
        sp.ntok = a.ntok;
        sp.pos0 = a.pos0;
        sp.nh = a.nh;
        sp.nkvh = a.nkvh;
        sp.hd = a.hd;
        sp.nr = a.nr;
        sp.ext = a.ext;
        sp.q0 = a.q0;
        sp.tab_live = a.tab_live;
        sp.vld = a.vld;
        sp.km = a.km;
        sp.r_head_off = a.r_head_off;
        sp.r_head_stride = a.r_head_stride;
        sp.full = a.full;
        sp.qk_clip = a.qk_clip;
        sp.eps = a.eps;
        sp.kv_scale = a.kv_scale;
        sp.rel_clip_thr = a.rel_clip_thr;

        sp.tau = a.full ? a.tau : nullptr;
        sp.tau_cap = a.full ? rem_f32(a.tau) : 0u;
        sp.Q = a.Q;
        sp.q_cap = rem_f32(a.Q);
        sp.q_clip = a.q_clip;
        sp.q_clip_cap = rem_f32(a.q_clip);
        sp.Kr = a.Kr;
        sp.kr_cap = rem_f32(a.Kr);
        sp.Vr = a.Vr;
        sp.vr_cap = rem_f32(a.Vr);
        sp.dynK = a.full ? a.dynK : nullptr;
        sp.dynk_cap = a.full ? rem_f32(a.dynK) : 0u;
        sp.dynV = a.full ? a.dynV : nullptr;
        sp.dynv_cap = a.full ? rem_f32(a.dynV) : 0u;
        sp.k_conv = a.k_conv;
        sp.k_conv_cap = rem_f32(a.k_conv);
        sp.v_conv = a.v_conv;
        sp.v_conv_cap = rem_f32(a.v_conv);

        sp.st_in = a.st_in;
        sp.st_in_cap = a.st_in ? std::min(conv_slot_f, rem_f32(a.st_in)) : 0u;
        sp.st_out = a.st_out;
        sp.st_out_cap = a.st_out ? std::min(conv_slot_f, rem_f32(a.st_out)) : 0u;
        sp.st_tok = (a.st_tok && a.ntok > 1) ? a.st_tok : nullptr;
        sp.st_tok_cap = sp.st_tok ? rem_f32(sp.st_tok) : 0u;
        sp.sst = sp.st_tok ? a.sst : 0u;

        sp.Kx = a.Kx;
        sp.kx_cap = rem_f32(a.Kx);
        sp.Vx = a.Vx;
        sp.vx_cap = rem_f32(a.Vx);
        sp.Kc = reinterpret_cast<uint16_t *>(a.Kc);
        sp.kc_cap = rem_f16(a.Kc);
        sp.Vc = reinterpret_cast<uint16_t *>(a.Vc);
        sp.vc_cap = rem_f16(a.Vc);

        sp.R = a.R;
        sp.r_cap = rem_f32(a.R);
        sp.Rc = a.Rc;
        sp.rc_cap = rem_f32(a.Rc);
        sp.rel_clip = a.rel_clip;
        sp.rel_clip_cap = rem_f32(a.rel_clip);
        sp.rel_bias = a.rel_bias;
        sp.rel_bias_cap = rem_f32(a.rel_bias);
        sp.tab = a.tab;
        sp.tab_cap = rem_f32(a.tab);

        std::optional<aponp::Plan> plan;
        try {
            plan.emplace(aponp::Plan::make(sp));
        } catch (const std::invalid_argument &) {
            return false;
        }
        // Launch OUTSIDE try/catch; ONLY instantiate ApoDcNoPrivK and ApoRtNoPrivK<8, true> in ink_run.
        if (mode == aponp::Mode::Rt) {
            pr("attn_prep", aponp::launch_rt_exact<aponp::RT_BLK_FIXED, true>(d.q, *plan));
        } else {
            pr("attn_prep", aponp::launch_dc(d.q, *plan));
        }
        return true;
    }
    template <bool HAS_Q6C>
    bool try_run_xdr2_ej_m28(const std::string &lab, const q6c::JobSpec *js, int nj, int cols, int ntok) {
        if (!xwo_g2_on || nj < 1 || nj > xdr2::JOBS_MAX || ntok < 6 || ntok > SB_MAX) return false;
        xdr2::JobSpecM28 mjs[xdr2::JOBS_MAX]{};
        for (int k = 0; k < nj; ++k) {
            mjs[k] = xdr2::JobSpecM28{js[k].w, js[k].w_bytes, js[k].kind, js[k].rows,
                                      static_cast<const uint16_t *>(js[k].p), js[k].p_bytes,
                                      js[k].y, js[k].y_bytes, js[k].ldy};
        }
        try {
            const xdr2::EjG2M28Plan p = xdr2::EjG2M28Plan::make(8, HAS_Q6C, cols, ntok, mjs, nj);
            pr(lab, xdr2::launch_ej_g2_m28<8, HAS_Q6C>(d.q, p));
            return true;
        } catch (const std::invalid_argument &) {
            return false;
        }
    }
    template <bool TAIL>
    bool try_run_xdr2_wo_m1(const W &w, const float *x, size_t x_bytes, float *y, size_t y_bytes,
                            const xdr2::TailSpec *ts = nullptr) {
        if (!xwo_g2_on || w.kind != K_Q8_0E || !w.t || w.w_bytes == 0) return false;
        const int cols = (int)w.t->ne[0], rows = (int)w.t->rows();
        if (cols < 1536) return false;
        try {
            const xdr2::WoG2M1Plan wp = xdr2::WoG2M1Plan::make(rows, cols, w.p, w.w_bytes, x, x_bytes, y, y_bytes, ts);
            pr(wlabel(w), xdr2::launch_wo_g2_m1<TAIL>(d.q, wp));
            return true;
        } catch (const std::invalid_argument &) {
            return false;
        }
    }
    // Win #53D (INK_XDENSE_PIPE=1): GPU-proven 16/16 XWoPipe (WO_G1_COAL_TAIL, 0 B priv / 0 B spill) & XInPipeM1 (0 B spill).
    // Only winning arms/shapes are instantiated: WO_G1_COAL_TAIL (M=1 cols<=1536, M=2..8 cols<=1536 or ntok>=4 TAIL / ntok>=8)
    // and XInPipeM1 (M=1 w:attn_in_xe: IN_G3_BALANCED for total_rows>=3072, IN_G1_PIPE for total_rows<3072).
    template <bool TAIL>
    [[gnu::noinline]] bool try_run_xdp_wo_m1(const W &w, const float *x, size_t x_bytes, float *y, size_t y_bytes,
                                             const xdp::TailSpec *ts = nullptr) {
        if (!xdense_pipe_on || w.kind != K_Q8_0E || !w.t || w.w_bytes == 0) return false;
        const int cols = (int)w.t->ne[0], rows = (int)w.t->rows();
        if (cols > 1536) return false;
        if constexpr (TAIL) {
            if (!ts) return false;
        } else {
            if (ts) return false;
        }
        std::optional<xdp::WoM1Plan> plan;
        try {
            plan.emplace(xdp::WoM1Plan::make(xdp::WoArm::WO_G1_COAL_TAIL, rows, cols, w.p, w.w_bytes, x, x_bytes,
                                             y, y_bytes, ts));
        } catch (const std::invalid_argument &) {
            return false;
        }
        pr(wlabel(w), xdp::launch_wo_m1<xdp::WoArm::WO_G1_COAL_TAIL, TAIL>(d.q, *plan));
        return true;
    }
    [[gnu::noinline]] bool try_run_xdp_wo_m28(const W &w, int ntok, bool pe, const uint16_t *P, size_t pe_bytes,
                                              float *y, size_t y_bytes, const xdp::TailSpec *ts = nullptr) {
        if (!xdense_pipe_on || w.kind != K_Q8_0E || !w.t || w.w_bytes == 0 || ntok < 2 || ntok > SB_MAX) return false;
        const int cols = (int)w.t->ne[0], rows = (int)w.t->rows();
        if (!(cols <= 1536 || (ntok >= 4 && (ts != nullptr || ntok >= 8)))) return false;
#ifdef INK_NO_FMA
        if (ts != nullptr) return false;
#endif
        const int mr = (ntok <= 2) ? 2 : (ntok <= 4) ? 4 : 8;
        if (mr == 2 && ts != nullptr) return false;
        if (pe && mr != pe_mp(ntok)) throw std::runtime_error("engine: try_run_xdp_wo_m28: parts width");
        std::optional<xdp::WoM28Plan> plan;
        try {
            plan.emplace(xdp::WoM28Plan::make(xdp::WoArm::WO_G1_COAL_TAIL, mr, rows, cols, ntok, rows,
                                              w.p, w.w_bytes, P, pe_bytes, y, y_bytes, ts));
        } catch (const std::invalid_argument &) {
            return false;
        }
        if (mr == 2) {
            pr(wlabel(w), xdp::launch_wo_m28<xdp::WoArm::WO_G1_COAL_TAIL, 2, false>(d.q, *plan));
        } else if (mr == 4) {
#ifndef INK_NO_FMA
            if (ts) { pr(wlabel(w), xdp::launch_wo_m28<xdp::WoArm::WO_G1_COAL_TAIL, 4, true>(d.q, *plan)); return true; }
#endif
            pr(wlabel(w), xdp::launch_wo_m28<xdp::WoArm::WO_G1_COAL_TAIL, 4, false>(d.q, *plan));
        } else {
#ifndef INK_NO_FMA
            if (ts) { pr(wlabel(w), xdp::launch_wo_m28<xdp::WoArm::WO_G1_COAL_TAIL, 8, true>(d.q, *plan)); return true; }
#endif
            pr(wlabel(w), xdp::launch_wo_m28<xdp::WoArm::WO_G1_COAL_TAIL, 8, false>(d.q, *plan));
        }
        return true;
    }
    template <bool HAS_Q6C>
    [[gnu::noinline]] bool try_run_xdp_in_m1(const std::string &lab, const q6c::JobSpec *js, int nj, int cols) {
        if (!xdense_pipe_on || nj < 1 || nj > xdp::JOBS_MAX) return false;
        xdp::JobSpecM1 mjs[xdp::JOBS_MAX]{};
        int64_t total_rows = 0;
        for (int k = 0; k < nj; ++k) {
            if (js[k].rows <= 0) return false;
            total_rows += js[k].rows;
            mjs[k] = xdp::JobSpecM1{js[k].w, js[k].w_bytes, js[k].kind, js[k].rows,
                                    static_cast<const float *>(js[k].p), js[k].p_bytes,
                                    js[k].y, js[k].y_bytes, js[k].ldy};
        }
        const bool use_g3 = (total_rows >= 3072);
        const xdp::InArm arm = use_g3 ? xdp::InArm::IN_G3_BALANCED : xdp::InArm::IN_G1_PIPE;
        std::optional<xdp::InM1Plan> plan;
        try {
            plan.emplace(xdp::InM1Plan::make(arm, HAS_Q6C, cols, mjs, nj));
        } catch (const std::invalid_argument &) {
            return false;
        }
        if (use_g3) pr(lab, xdp::launch_in_m1<xdp::InArm::IN_G3_BALANCED, HAS_Q6C>(d.q, *plan));
        else pr(lab, xdp::launch_in_m1<xdp::InArm::IN_G1_PIPE, HAS_Q6C>(d.q, *plan));
        return true;
    }
    bool try_run_out_q6(const WView &wv, size_t w_bytes, const float *x1, size_t x_floats, int lx,
                        float *yout, size_t y_floats, int ldy, int nl) {
        if (!out_q6_on || nl < 2 || nl > 8 || wv.kind != K_Q6_KP || !wv.t || w_bytes == 0) return false;
        oq6::Spec sp{};
        sp.W = wv.p; sp.rb = wv.rb; sp.w_bytes = w_bytes;
        sp.x = x1; sp.ldx = lx; sp.x_floats = x_floats;
        sp.y = yout; sp.ldy = ldy; sp.y_floats = y_floats;
        sp.rows = (int)wv.t->rows(); sp.cols = (int)wv.t->ne[0]; sp.M = nl;
        sp.arm = (nl <= 7) ? oq6::Arm::R2_STREAM : oq6::Arm::R4_STREAM_256;
        std::optional<oq6::OutQ6Plan> plan;
        try {
            plan.emplace(oq6::OutQ6Plan::make(sp));
        } catch (const std::invalid_argument &) {
            return false;
        }
        if (nl <= 7) {
            pr(wlabel(m.output), oq6::launch_arm<oq6::Arm::R2_STREAM, 2, 7>(d.q, *plan));
        } else {
            pr(wlabel(m.output), oq6::launch_arm<oq6::Arm::R4_STREAM_256, 8, 8>(d.q, *plan));
        }
        return true;
    }
    [[gnu::noinline]] bool try_run_xsmall_q_slm_gu(const char *lab, int ip, int fg, const uint8_t *wp, size_t gs, int ne_wt,
                                                   int E, int nff, int n_used, int xq_tl, int K, int xq_p_rows, int an,
                                                   bool kq, const MoeGroups &gg, size_t xpp, size_t xhpp,
                                                   const xm::ActOp &aop, size_t gu_esc_cap) {
        if (!xsmall_q_slm_on || an < 2 || an > SB_MAX || !(an <= 7 || ne_wt < 128) ||
            !xqs::is_gu_fmt(fg) || E != xqs::GU_COLS || nff <= 0 || (nff % 16) != 0 || xq_tl < 0 || K < 1 ||
            !std::isfinite(aop.beta) || aop.beta <= 0.0f || !std::isfinite(aop.lb))
            return false;
        xqs::SmallQSlmGuArgs ga{};
        ga.fmt = fg;
        ga.W = wp; ga.estride = gs; ga.w_bytes = gu_w_bytes[ip]; ga.n_expert = ne_wt;
        ga.cols = E; ga.nff = nff; ga.tiles = xq_tl;
        ga.g = {gg.ntiles, gg.tile_exp, gg.tile_s0, gg.tile_n, grp_tiles_cap};
        ga.slots = gg.slots; ga.slots_cap = grp_slots_cap;
        ga.P = xP; ga.pp = xpp; ga.p_cap = xP_u16; ga.p_rows = xq_p_rows; ga.one = false;
        ga.X = kq ? xqX : nullptr; ga.x_cap = kq ? xqX_floats : 0;
        ga.x_rows = kq ? an : 0; ga.xdiv = kq ? n_used : 0;
        ga.escale = aop.escale; ga.escale_cap = gu_esc_cap; ga.beta = aop.beta; ga.lb = aop.lb;
        ga.Hp = xHp; ga.hpp = xhpp; ga.hp_cap = xHp_u16; ga.hp_rows = K;
        std::optional<xqs::SmallQSlmGuPlan> plan;
        try {
            plan.emplace(xqs::SmallQSlmGuPlan::make(ga));
        } catch (const std::invalid_argument &) {
            return false;
        }
        pr(lab, xqs::launch_gu(d.q, *plan));
        return true;
    }
    [[gnu::noinline]] bool try_run_xsmall_q_slm_dn(const char *lab, int ip, int fd, const uint8_t *wp, size_t ds, int ne_wt,
                                                   int nff, int E, int xq_tl, int K, int xq_p_rows, int an,
                                                   const MoeGroups &gg, size_t xhpp) {
        if (!xsmall_q_slm_on || an < 2 || an > SB_MAX ||
            !xqs::is_dn_fmt(fd) || nff <= 0 || (nff % 64) != 0 || E <= 0 || (E % 32) != 0 || xq_tl < 0 || K < 1 ||
            yk == nullptr)
            return false;
        xqs::SmallQSlmDnArgs da{};
        da.fmt = fd;
        da.W = wp; da.estride = ds; da.w_bytes = dn_w_bytes[ip]; da.n_expert = ne_wt;
        da.cols = nff; da.E = E; da.tiles = xq_tl;
        da.g = {gg.ntiles, gg.tile_exp, gg.tile_s0, gg.tile_n, grp_tiles_cap};
        da.slots = gg.slots; da.slots_cap = grp_slots_cap;
        da.P = xHp; da.pp = xhpp; da.p_cap = xHp_u16; da.p_rows = xq_p_rows; da.one = false;
        da.Y = yk; da.ldy = E; da.y_rows = K; da.y_cap = yk_floats;
        std::optional<xqs::SmallQSlmDnPlan> plan;
        try {
            plan.emplace(xqs::SmallQSlmDnPlan::make(da));
        } catch (const std::invalid_argument &) {
            return false;
        }
        pr(lab, xqs::launch_dn(d.q, *plan));
        return true;
    }
    bool try_run_router_ks5(const W &gi, int E, int an, int ntok) {
        if (!router_ks5_on || mm_multi != 0 || ntok < 2 || ntok > 7 || an != ntok ||
            !gi || gi.kind != K_F32H || !gi.t || gi.w_bytes == 0)
            return false;
        try {
            rks::Spec rs{};
            rs.w = gi.p; rs.w_bytes = gi.w_bytes;
            rs.x = fx; rs.x_floats = nonwide_fx_floats; rs.ldx = E;
            rs.y = rlog; rs.y_floats = tp2_rlog_floats; rs.ldy = (int)gi.t->rows();
            rs.rows = (int)gi.t->rows(); rs.cols = E; rs.M = an;
            const rks::RouterKSplitPlan rp = rks::RouterKSplitPlan::make(rs, rks::Arm::KSPLIT5);
            pr(wlabel(gi), rks::launch<2, 7>(d.q, rp));
            return true;
        } catch (const std::invalid_argument &) {
            return false;
        }
    }
    [[gnu::noinline]] bool try_run_router_prob_fuse(const Layer &l, int ip, int E, int an, int ntok) {
        const HParams &h = m.hp;
        const W &gi = l.gate_inp;
        if (!router_prob_fuse_on || dump.on() || mm_multi != 0 ||
            ntok < 2 || ntok > SB_MAX || an != ntok ||
            h.n_expert != rgo::NE || h.n_used != rgo::NU ||
            !route_grp_opt_on || ip < 0 || ip >= (int)rgo_caps.size() ||
            !gi || gi.kind != K_F32H || !gi.t || gi.w_bytes == 0 || (int)gi.t->rows() != rgo::NE ||
            !rprob || !rscore)
            return false;
        const float *bp = f32(l.exp_probs_b);
        const size_t bp_f = (bp && ip < (int)tp2_bias_floats.size()) ? tp2_bias_floats[ip] : 0;
        if (bp && bp_f < (size_t)rgo::NE) return false;
        try {
            w60c::RouterKSplitProbSpec rs{};
            rs.w = gi.p; rs.w_bytes = gi.w_bytes;
            rs.x = fx; rs.x_floats = nonwide_fx_floats; rs.ldx = E;
            rs.bias = bp; rs.bias_floats = bp_f;
            rs.rprob = rprob; rs.rprob_floats = rprob_floats;
            rs.rscore = rscore; rs.rscore_floats = rscore_floats;
            rs.rlog = nullptr; rs.rlog_floats = 0;
            rs.ldy = rgo::NE; rs.rows = rgo::NE; rs.cols = E; rs.M = an;
            const w60c::RouterKSplitProbPlan rp = w60c::RouterKSplitProbPlan::make(rs, rks::Arm::KSPLIT5);

            w60c::RouteGroupPreProbSpec gs{};
            gs.rprob = rprob; gs.rprob_floats = rprob_floats;
            gs.rscore = rscore; gs.rscore_floats = rscore_floats;
            gs.ne = h.n_expert; gs.nu = h.n_used; gs.wscale = h.expert_scale;
            gs.ids = eids; gs.ids_words = eids_cap;
            gs.wts = wts; gs.wts_words = wts_cap;
            gs.ntok = an; gs.g = grp; gs.g_caps = rgo_caps[ip];
            const w60c::RouteGroupPreProbPlan gp = w60c::RouteGroupPreProbPlan::make(gs);

            if (an == 8)
                pr(wlabel(gi), w60c::launch_router_mr4_prob<false>(d.q, rp));
            else
                pr(wlabel(gi), w60c::launch_router_ksplit_prob<2, 7, false>(d.q, rp));
            pr("moe_route_group", w60c::launch_route_group_preprob(d.q, gp));
            return true;
        } catch (const std::invalid_argument &) {
            return false;
        }
    }
    // Win #62C-4 (INK_ROUTER_M1_PROB_FUSE=1): parallel M=1 sigmoid+bias fused RouterM1ProbK + RouteM1PreProbK
    [[gnu::noinline]] bool try_run_router_m1_prob_fuse(const Layer &l, int ip, int E, int an, int ntok,
                                                       const float *fxl1, bool tp2_active) {
        const HParams &h = m.hp;
        const W &gi = l.gate_inp;
        if (!router_m1_prob_fuse_on || dump.on() || ntok != 1 || an != 1 || !route_sg || !route_opt_on ||
            (tp2_active && !tp2_nff_split) ||
            h.n_expert != rm1p::NE || h.n_used != rm1p::NU ||
            !gi || gi.kind != K_F32H || !gi.t || gi.w_bytes == 0 || (int)gi.t->rows() != rm1p::NE ||
            !rprob || !rscore)
            return false;
        const float *bp = f32(l.exp_probs_b);
        const size_t bp_f = (bp && ip >= 0 && ip < (int)tp2_bias_floats.size()) ? tp2_bias_floats[ip] : 0;
        if (bp && bp_f < (size_t)rm1p::NE) return false;
        try {
            rm1p::RouterM1ProbSpec rs{};
            rs.w = gi.p; rs.w_bytes = gi.w_bytes;
            rs.xl = (fxl1 != nullptr);
            rs.x = fxl1 ? fxl1 : fx;
            rs.x_floats = fxl1 ? nonwide_fxl_floats : nonwide_fx_floats;
            rs.bias = bp; rs.bias_floats = bp_f;
            rs.rprob = rprob; rs.rprob_floats = rprob_floats;
            rs.rscore = rscore; rs.rscore_floats = rscore_floats;
            rs.rlog = nullptr; rs.rlog_floats = 0;
            rs.rows = rm1p::NE; rs.cols = E;
            const rm1p::RouterM1ProbPlan rp = rm1p::RouterM1ProbPlan::make(rs);

            rm1p::RouteM1PreProbSpec gs{};
            gs.rprob = rprob; gs.rprob_floats = rprob_floats;
            gs.rscore = rscore; gs.rscore_floats = rscore_floats;
            gs.ne = h.n_expert; gs.nu = h.n_used; gs.wscale = h.expert_scale;
            gs.ids = eids; gs.ids_words = eids_cap;
            gs.wts = wts; gs.wts_words = wts_cap;
            const rm1p::RouteM1PreProbPlan gp = rm1p::RouteM1PreProbPlan::make(gs);

            pr(wlabel(gi), rm1p::launch_router_m1_prob<false>(d.q, rp));
            pr("moe_route", rm1p::launch_route_m1_preprob(d.q, gp));
            return true;
        } catch (const std::invalid_argument &) {
            return false;
        }
    }
    // Win #62A-1 (INK_NVDN_STRIP_TAIL=1): Strip-Tail grouped NVFP4 MoE down at M=5..8 for nff in {256, 320}
    [[gnu::noinline]] bool try_run_nvdn_strip_tail(int ip, int nff, int E, int tl, int K, int s3_p_rows,
                                                   const MoeGroups &gg) {
        if (!nvdn_strip_tail_on || !nvdn_st::shape_ok(nff, E) || !nvsp_view_dn[ip].ok() ||
            tl < 0 || K < 1 || yk == nullptr)
            return false;
        std::optional<nvdn_st::Plan> st_plan;
        try {
            nvsp::Small3SlmDnViewArgs da{};
            da.cert = nvsp_view_dn[ip];
            da.cols = nff; da.E = E; da.tiles = tl;
            da.g = {gg.ntiles, gg.tile_exp, gg.tile_s0, gg.tile_n, grp_tiles_cap};
            da.slots = gg.slots; da.slots_cap = grp_slots_cap;
            da.P = xHp; da.pp = xhpp; da.p_cap = xHp_u16; da.p_rows = s3_p_rows; da.one = false;
            da.Y = yk; da.ldy = E; da.y_rows = K; da.y_cap = yk_floats;
            st_plan.emplace(nvdn_st::Plan::make(da));
        } catch (const std::invalid_argument &) {
            return false;
        }
        pr("moe_down", nvdn_st::launch(d.q, *st_plan));
        return true;
    }
    // Win #62C-1 (INK_ATTN_PREP_WIN_M18=1): Fused single-seq SWA prep + window attention at 1-wave sweet spot
    [[gnu::noinline]] bool try_run_attn_prep_win_m18(const Layer &l, int il, int ip, int pos0, int ntok,
                                                     int nh, int nkvh, int hd, float kscale,
                                                     const float *st_in, float *st_out, float *st_tok, size_t sst,
                                                     const PeOut &wpe) {
        const HParams &h = m.hp;
        if (!attn_prep_win_m18_on || !prep_opt || !dec_attn || dump.on() || !fz::att_win_fused_on() ||
            ntok < apwm18::M_MIN || ntok > apwm18::M_MAX || pos0 < 0 || vld <= 0 ||
            hd != apwm18::HD || nh != apwm18::G * nkvh ||
            h.n_rel != apwm18::NR || h.n_conv != apwm18::CONV_W ||
            h.n_swa < 1 || h.n_swa > apwm18::WIN_MAX ||
            il < 0 || il >= (int)swa_k_halves.size() || il >= (int)swa_v_halves.size() ||
            ip < 0 || ip >= (int)awp_q_clip_f.size())
            return false;
        const int p_last = pos0 + ntok - 1;
        const int nk_max = p_last - std::max(0, p_last - h.n_swa + 1) + 1;
        int cs = 0;
        if (nk_max > 512 && ntok >= 1 && ntok <= 4) {
            cs = (ntok <= 2) ? 2 : 1;
        } else if (nk_max >= 448 && nk_max <= 512 && (ntok == 2 || ntok == 4 || ntok == 6 || ntok == 8)) {
            cs = (ntok == 2) ? 2 : 1;
        } else {
            return false;
        }
        apwm18::Input in{};
        in.Q = Q; in.q_clip = f32(l.q_clip);
        in.Kr = Kr; in.Vr = Vr;
        in.k_conv = f32(l.k_conv); in.v_conv = f32(l.v_conv);
        in.st_in = st_in; in.st_out = st_out;
        in.keep_states = (keep_states && ntok > 1);
        in.st_tok = in.keep_states ? st_tok : nullptr;
        in.sst = in.keep_states ? sst : 0u;
        in.R = R; in.rel_clip = f32(l.rel_clip); in.rel_bias = f32(l.rel_bias);
        in.sink = sinks; in.gate = gate;
        in.Kc = Kc[il]; in.Vc = Vc[il];
        in.out = att; in.pe = wpe;
        in.pos0 = pos0; in.ntok = ntok; in.nh = nh; in.nkvh = nkvh; in.hd = hd;
        in.nr = h.n_rel; in.ext = h.rel_extent; in.win = h.n_swa;
        in.vld = kvl[il]; in.km = kmask[il];
        in.r_head_off = 0; in.r_head_stride = nh;
        in.cs = cs; in.skip = win_skip_sg;
        in.scale = kscale; in.qk_clip = h.qk_clip; in.rel_clip_thr = h.rel_clip;
        in.eps = h.eps; in.kv_scale = fz::conv_scale(false);
        in.q_floats = q_floats; in.q_clip_floats = awp_q_clip_f[ip];
        in.kr_floats = xe_y_bytes[1] / sizeof(float);
        in.vr_floats = xe_y_bytes[2] / sizeof(float);
        in.k_conv_floats = awp_k_conv_f[ip]; in.v_conv_floats = awp_v_conv_f[ip];
        in.st_in_floats = conv_slot_floats; in.st_out_floats = conv_slot_floats;
        const size_t st_tok_off = (size_t)il * (size_t)conv_n;
        in.st_tok_floats = (in.keep_states && st_tok && cst_floats > st_tok_off) ? (cst_floats - st_tok_off) : 0u;
        in.r_floats = xe_y_bytes[5] / sizeof(float);
        in.rel_clip_floats = awp_rel_clip_f[ip]; in.rel_bias_floats = awp_rel_bias_f[ip];
        in.sink_floats = sinks_floats; in.gate_floats = gate_floats;
        in.kc_halves = swa_k_halves[il]; in.vc_halves = swa_v_halves[il];
        in.out_floats = att_floats;
        in.pe_halfwords = wpe.pe ? (xdPe_u16 > 3 * xe_slot() ? xdPe_u16 - 3 * xe_slot() : 0) : 0;
        std::optional<apwm18::Plan> plan;
        try {
            plan.emplace(apwm18::Plan::make(in));
        } catch (const std::invalid_argument &) {
            return false;
        }
        pr("attn_win", apwm18::launch(d.q, *plan));
        return true;
    }
    [[gnu::noinline]] bool try_run_tp2_combine_all8(const tp2m::CombineSpec &cs) {
        if (!tp_combine_all8_on || !tp2_nff_split || tp2_e_lo != 0 || tp2_e_hi != m.hp.n_expert ||
            m.hp.n_expert != tp2c8::NE_EXPERTS) {
            return false;
        }
        if (cs.ntok < tp2c8::M_MIN || cs.ntok > tp2c8::M_MAX ||
            cs.E < tp2c8::E_MIN || cs.E > tp2c8::E_MAX) {
            return false;
        }
        if (cs.segmented && !tp2c8::nseg_supported(cs.nseg)) return false;

        tp2c8::Spec sp{};
        sp.segmented = cs.segmented;
        sp.y_src = cs.y_src;
        sp.y_src_cap = cs.y_src ? std::min(cs.y_src_cap, d.owned_rem(cs.y_src) / sizeof(float)) : 0u;
        sp.sloc = cs.sloc;
        sp.sloc_cap = cs.sloc ? std::min(cs.sloc_cap, d.owned_rem(cs.sloc) / sizeof(int32_t)) : 0u;
        sp.ids = cs.ids;
        sp.ids_cap = cs.ids ? std::min(cs.ids_cap, d.owned_rem(cs.ids) / sizeof(int32_t)) : 0u;
        sp.wts = cs.wts;
        sp.wts_cap = cs.wts ? std::min(cs.wts_cap, d.owned_rem(cs.wts) / sizeof(float)) : 0u;
        sp.escale = cs.escale;
        sp.escale_cap = cs.escale ? std::min(cs.escale_cap, d.owned_rem(cs.escale) / sizeof(float)) : 0u;
        sp.y_out = cs.y_out;
        sp.y_out_cap = cs.y_out ? std::min(cs.y_out_cap, d.owned_rem(cs.y_out) / sizeof(float)) : 0u;
        sp.ntok = cs.ntok;
        sp.E = cs.E;
        sp.tiles = cs.tiles;
        sp.nseg = cs.nseg;
        sp.mmax = cs.mmax;

        std::optional<tp2c8::Plan> plan;
        try {
            plan.emplace(tp2c8::Plan::make(sp, tp2c8::Arm::SG_BCAST));
        } catch (const std::invalid_argument &) {
            return false;
        }
        // Instantiate ONLY the 5 tiny 0 B priv SG_BCAST kernels (Flat + NS={1,2,3,5}) in ink_run.
        pr("tp2_combine", tp2c8::detail::launch_arm<tp2c8::Arm::SG_BCAST>(d.q, *plan, nullptr));
        return true;
    }
    template <bool HAS_Q6C>
    void run_xdm28_jobs(const std::string &lab, const q6c::JobSpec *js, int nj, int cols, int ntok) {
        if (nj < 1 || nj > xdm28::JOBS_MAX) throw std::runtime_error("engine: run_xdm28_jobs: job count");
        xdm28::JobSpec mjs[xdm28::JOBS_MAX]{};
        for (int k = 0; k < nj; ++k) {
            mjs[k] = xdm28::JobSpec{js[k].w, js[k].w_bytes, js[k].kind, js[k].rows,
                                    static_cast<const uint16_t *>(js[k].p), js[k].p_bytes,
                                    js[k].y, js[k].y_bytes, js[k].ldy};
        }
        auto run_mp = [&]<int MP>() {
            const xdm28::EjPlan p = xdm28::EjPlan::make(MP, HAS_Q6C, cols, ntok, mjs, nj);
            pr(lab, xdm28::launch_ej_fast<MP, HAS_Q6C, false>(d.q, p));
        };
        if (ntok <= 2) run_mp.template operator()<2>();
        else if (ntok <= 4) run_mp.template operator()<4>();
        else run_mp.template operator()<8>();
    }
    void run_q6c(const std::string &lab, const q6c::JobSpec *js, int nj, int cols, int ntok) {
        if (ntok == 1) {
            const q6c::Plan p = q6c::Plan::make(q6c::V_Q6C, 1, true, cols, 1, js, nj);
            pr(lab, q6c::dgroupej_c<1, 128, true, true, q6c::V_Q6C>(d.q, p));
            return;
        }
        if (xdm28_on) {
            run_xdm28_jobs<true>(lab, js, nj, cols, ntok);
            return;
        }
        auto run_mp = [&]<int MP>() {
            const q6c::Plan p = q6c::Plan::make(q6c::V_Q6C, MP, false, cols, ntok, js, nj);
            pr(lab, q6c::dgroupej_c<MP, 128, false, false, q6c::V_Q6C>(d.q, p));
        };
        if (ntok <= 2) run_mp.operator()<2>();
        else if (ntok <= 4) run_mp.operator()<4>();
        else run_mp.operator()<8>();
    }
#endif
    static int ekind(int kind) { return kind == K_BF16E ? xd::EK_BF : (kind == K_Q6_KE || kind == K_Q6_KC) ? xd::EK_Q6 : xd::EK_Q8; }
    static bool is_xe(int kind) { return kind == K_Q8_0E || kind == K_BF16E || kind == K_Q6_KE || kind == K_Q6_KC; }
#ifdef INK_WIDE_MULTI
    // a Q8E / BFE / Q6E matrix the wide kernels take, writing y: xdw::refuse's conditions on this one job (inputs a
    // multiple of 256 up to 3,072, rows a multiple of 16, BFE 8, below 16,384, row stride = rows, 16-byte aligned weights
    // and outputs; the parts are xdPw's, 256-byte aligned). Any other goes to xd::dense
    static bool wide_fits(const W &w, const float *y) {
        if (!w || !is_xe(w.kind) || w.kind == K_Q6_KC) return false;
        const int64_t cols = w.t->ne[0], rows = (int64_t)w.t->rows();
        if (cols < 256 || cols > XE_COLS || !xdw::cols_ok((int)cols)) return false;
        if (rows < 1 || rows >= (1 << 14) || rows % (w.kind == K_BF16E ? 8 : 16) != 0) return false;
        return reinterpret_cast<uintptr_t>(w.p) % 16 == 0 && reinterpret_cast<uintptr_t>(y) % 16 == 0;
    }
    // one launch of the jobs on tokens 0 .. ntok - 1 (parts of xdw::shape_mp(shape) tokens): the engine's two shapes only
    void wide_run(const std::string &lab, const xd::EJobs &jb, int cols, int ntok, int shape) {
        static_assert(xdw::SHAPES[0].nt == 2 && xdw::SHAPES[0].ts == 1 && xdw::shape_mp(0) == 16, "engine: wide16<2,1>");
        static_assert(xdw::SHAPES[3].nt == 2 && xdw::SHAPES[3].ts == 2 && xdw::shape_mp(3) == 32, "engine: wide32<2,2>");
        const bool g9 = xdw::cols_ok(cols) && xdw::ng_class(cols / 256) == 9;
        if (shape == 0) pr(lab, g9 ? xdw::wide_ej<2, 1, 9>(d.q, jb, cols, ntok) : xdw::wide_ej<2, 1, 12>(d.q, jb, cols, ntok));
        else if (shape == 3) pr(lab, g9 ? xdw::wide_ej<2, 2, 9>(d.q, jb, cols, ntok) : xdw::wide_ej<2, 2, 12>(d.q, jb, cols, ntok));
        else throw std::runtime_error("engine: wide dense shape " + std::to_string(shape));
    }
    // the wide parts (mp tokens) of ntok rows of x (row stride cols): under xe_keep each distinct input once, into
    // slots 0-2 (a fourth, never seen, would go to slot 3 each time); every other call into slot 3
    uint16_t *xw_parts(const float *x, int cols, int ntok, int mp) {
        int sl = 3;
        if (xe_keep) {
            if (xw_n != ntok || xw_mp != mp || xw_cols != cols) { xw_keep_reset(); xw_n = ntok; xw_mp = mp; xw_cols = cols; }
            int k = 0;
            while (k < xw_ns && xw_src[k] != x) ++k;
            if (k < xw_ns) return xdPw + (size_t)k * xw_slot();
            if (xw_ns < 3) { sl = xw_ns; xw_src[xw_ns++] = x; }
        }
        if (!multi::wide_pe_fits(ntok, cols, XE_COLS) || xdw::mp_for(ntok) != mp) throw std::runtime_error("engine: wide parts: shapes");
        uint16_t *pe = xdPw + (size_t)sl * xw_slot();
        pr("xw_split", xdw::split(d.q, mp, x, cols, ntok, cols, pe));
        return pe;
    }
    // INK_WIDE_DENSE 1 / 2: one matrix, one job (wide_dense_at and wide_fits hold)
    void mm_wide(const W &w, const float *x, float *y, int ntok) {
        const int cols = (int)w.t->ne[0], rows = (int)w.t->rows(), shape = multi::wide_dense_shape(ntok);
        const uint16_t *pe = xw_parts(x, cols, ntok, xdw::shape_mp(shape));
        xd::EJobs jb;
        xd::ejob_add(jb, w.p, rows, pe, y, rows, ekind(w.kind));
        wide_run(wlabel(w), jb, cols, ntok, shape);
    }
#endif
    // a Q8E, BFE, Q6E or Q6C matrix (INK_XMX_DENSE, INK_XMX_Q6, INK_Q6C) on n tokens
    void mm_xe(const W &w, const float *x, float *y, int ntok, int dispatch_n) {
        const int cols = (int)w.t->ne[0], rows = (int)w.t->rows();
        const bool bfm = w.kind == K_BF16E;
        if (dispatch_n <= SB_MAX) {
#ifndef INK_WIDE_MULTI
            if (w.kind == K_Q6_KC) {
                if (w.w_bytes == 0) throw std::runtime_error("engine: mm_xe: unverified Q6C weight");
                const bool inside = xe_inside(ntok);
                uint16_t *pe = inside ? nullptr : (xdPe + 3 * xe_slot());
                if (!inside) split_e(x, cols, ntok, pe);
                const size_t pe_slot_bytes =
                    xdPe_u16 > 3 * xe_slot() ? std::min(xe_slot(), xdPe_u16 - 3 * xe_slot()) * sizeof(uint16_t) : 0;
                q6c::JobSpec js{};
                js.w = w.p;
                js.w_bytes = w.w_bytes;
                js.kind = q6c::K_Q6;
                js.rows = rows;
                js.p = inside ? static_cast<const void *>(x) : static_cast<const void *>(pe);
                js.p_bytes = inside ? owned_rem_of(x) : pe_slot_bytes;
                js.y = y;
                js.y_bytes = owned_rem_of(y);
                js.ldy = rows;
                run_q6c(wlabel(w), &js, 1, cols, ntok);
                return;
            }
#endif
            uint16_t *pe = xe_inside(ntok) ? (uint16_t *)x : xdPe + 3 * xe_slot();
            if (!xe_inside(ntok)) split_e(x, cols, ntok, pe);
#ifndef INK_WIDE_MULTI
            if ((xwo_g2_on || xdm28_on) && ntok >= 2 && w.w_bytes > 0) {
                const size_t pe_slot_bytes =
                    xdPe_u16 > 3 * xe_slot() ? std::min(xe_slot(), xdPe_u16 - 3 * xe_slot()) * sizeof(uint16_t) : 0;
                const size_t y_rem = owned_rem_of(y);
                if (cols == xdm28::WO_COLS && w.kind == K_Q8_0E) {
                    if (xwo_g2_on) {
                        bool g2_done = false;
                        try {
                            auto run_g2 = [&]<int MP>() {
                                const xdr2::WoG2M28Plan wp =
                                    xdr2::WoG2M28Plan::make(MP, rows, cols, ntok, rows, w.p, w.w_bytes, pe, pe_slot_bytes, y, y_rem);
                                pr(wlabel(w), xdr2::launch_wo_g2_m28<MP, false>(d.q, wp));
                            };
                            if (ntok <= 2) run_g2.template operator()<2>();
                            else if (ntok <= 4) run_g2.template operator()<4>();
                            else run_g2.template operator()<8>();
                            g2_done = true;
                        } catch (const std::invalid_argument &) {
                            g2_done = false;
                        }
                        if (g2_done) return;
                    }
                    if (xdm28_on) {
                        auto run_wo = [&]<int MP>() {
                            const xdm28::WoPlan wp = xdm28::WoPlan::make(MP, rows, ntok, rows, w.p, w.w_bytes, pe, pe_slot_bytes, y, y_rem);
                            pr(wlabel(w), xdm28::launch_wo_fast<MP, false>(d.q, wp));
                        };
                        if (ntok <= 2) run_wo.template operator()<2>();
                        else if (ntok <= 4) run_wo.template operator()<4>();
                        else run_wo.template operator()<8>();
                        return;
                    }
                }
                if (xdm28_on) {
                    q6c::JobSpec js{};
                    js.w = w.p; js.w_bytes = w.w_bytes; js.kind = ekind(w.kind); js.rows = rows;
                    js.p = pe; js.p_bytes = pe_slot_bytes; js.y = y; js.y_bytes = y_rem; js.ldy = rows;
                    run_xdm28_jobs<false>(wlabel(w), &js, 1, cols, ntok);
                    return;
                }
            }
#endif
            xd::EJobs jb;
            xd::ejob_add(jb, w.p, rows, pe, y, rows, ekind(w.kind));
            run_ej(wlabel(w), jb, cols, ntok);
            return;
        }
        const int Mpad = (ntok + 63) / 64 * 64;
        if (ntok > T) throw std::runtime_error("engine: mm_xe: step larger than the engine's");
#ifdef INK_WIDE_MULTI
        if (wide_dense_at(ntok, dispatch_n) && wide_fits(w, y)) { mm_wide(w, x, y, ntok); return; }
#endif
#ifndef INK_WIDE_MULTI
        if (w.kind == K_Q6_KC) {
            if (w.w_bytes == 0) throw std::runtime_error("engine: mm_xe: unverified Q6C weight");
            const size_t pp = (size_t)Mpad * (size_t)cols;
            const size_t p_need = (size_t)3 * pp * sizeof(uint16_t);
            const bool dense_ok = xdP != nullptr && ntok >= 1 && ntok <= Mpad &&
                                  rows > 0 && rows <= q6c::D_ROWS_MAX && (rows % q6c::D_RTILE) == 0 &&
                                  cols > 0 && cols <= XE_COLS && (cols % q6c::COLS) == 0 &&
                                  xdP_bytes >= p_need;
            if (dense_ok) {
                const size_t x_need = (size_t)ntok * (size_t)cols * sizeof(float);
                if (!x || owned_rem_of(x) < x_need)
                    throw std::runtime_error("engine: mm_xe: Q6C dense input extent too small");
                q6c::DenseSpec ds{};
                ds.w = w.p;
                ds.w_bytes = w.w_bytes;
                ds.rows = rows;
                ds.cols = cols;
                ds.p = xdP;
                ds.p_bytes = xdP_bytes;
                ds.pp = pp;
                ds.mpad = Mpad;
                ds.mst = ntok;
                ds.y = y;
                ds.y_bytes = owned_rem_of(y);
                ds.ldy = rows;
                const q6c::DensePlan dp = q6c::DensePlan::make(ds);
                if (!(xe_keep && x == xe_src && ntok == xe_n && cols == xe_cols)) {
                    pr("xd_split", xd::split(d.q, x, cols, ntok, Mpad, cols, xdP, pp));
                    xe_src = xe_keep ? x : nullptr; xe_n = ntok; xe_cols = cols;
                }
                pr(wlabel(w), q6c::dense_q6c(d.q, dp));
                return;
            }
            const size_t x_tot_bytes = owned_rem_of(x);
            const size_t y_tot_bytes = owned_rem_of(y);
            const size_t pe_slot_bytes =
                xdPe_u16 > 3 * xe_slot() ? std::min(xe_slot(), xdPe_u16 - 3 * xe_slot()) * sizeof(uint16_t) : 0;
            for (int t0 = 0; t0 < ntok; t0 += SB_MAX) {
                const int cn = std::min(SB_MAX, ntok - t0);
                const float *xc = x + (size_t)t0 * cols;
                float *yc = y + (size_t)t0 * rows;
                const bool inside = xe_inside(cn);
                uint16_t *pe = inside ? nullptr : (xdPe + 3 * xe_slot());
                if (!inside) split_e(xc, cols, cn, pe);
                const size_t x_off = (size_t)t0 * cols * sizeof(float);
                const size_t y_off = (size_t)t0 * rows * sizeof(float);
                q6c::JobSpec js{};
                js.w = w.p;
                js.w_bytes = w.w_bytes;
                js.kind = q6c::K_Q6;
                js.rows = rows;
                js.p = inside ? static_cast<const void *>(xc) : static_cast<const void *>(pe);
                js.p_bytes = inside ? (x_tot_bytes > x_off ? x_tot_bytes - x_off : 0) : pe_slot_bytes;
                js.y = yc;
                js.y_bytes = y_tot_bytes > y_off ? y_tot_bytes - y_off : 0;
                js.ldy = rows;
                run_q6c(wlabel(w), &js, 1, cols, cn);
            }
            return;
        }
#endif
        if (!(xe_keep && x == xe_src && ntok == xe_n && cols == xe_cols)) {
            pr("xd_split", xd::split(d.q, x, cols, ntok, Mpad, cols, xdP, (size_t)Mpad * cols));
            xe_src = xe_keep ? x : nullptr; xe_n = ntok; xe_cols = cols;
        }
        if (bfm)
            pr(wlabel(w), xd::dense<4, 1, 2, 2, 4, false, 8, false, false, true>(d.q, w.p, (rows + 31) / 32 * 32, cols, xdP, (size_t)Mpad * cols, Mpad, ntok, y,
                                                                              rows, nullptr, 0, rows));
        else if (w.kind == K_Q6_KE)
            pr(wlabel(w), xd::dense<4, 4, 2, 2, 4, false, 8, false, true, false, true>(d.q, w.p, rows, cols, xdP, (size_t)Mpad * cols, Mpad, ntok, y, rows));
        else pr(wlabel(w), xd::dense<4, 4, 2, 2, 4, false, 8, false, true>(d.q, w.p, rows, cols, xdP, (size_t)Mpad * cols, Mpad, ntok, y, rows));
    }
    // INK_WO_TAIL's path for this step's attention output (0: mm + attn_tail); an: the rows the tail writes
    int wo_tail_at(const W &w, const W &post_conv, int ntok, int an) const {
        if (!wo_tail || ntok != 1 || an != 1 || keep_states || mrows || dump.on() || w.kind != K_Q8_0E) return 0;
        const int64_t cols = (int64_t)w.t->ne[0], rows = (int64_t)w.t->rows();
        const int64_t att_w = (int64_t)m.hp.n_head * m.hp.head_dim;
        if (cols != xd::WO_COLS || att_w != xd::WO_COLS || rows != m.hp.n_embd || rows < 16 || rows % 16 != 0 || rows >= 16384)
            return 0;
        if (m.hp.n_conv != 4 || !post_conv.t || post_conv.t->ne[0] != 4 || post_conv.t->rows() != (uint64_t)rows)
            return 0;
#ifdef INK_NO_FMA
        return 1; // baseline v2's arithmetic: the tail inside is not checked in this build yet (bench_wo), attn_tail keeps it
#else
        return wo_tail;
#endif
    }
    // INK_WO_MR_*'s steps: 2-8 tokens of one sequence, no pruned row (an == ntok), the attention output a Q8E matrix of
    // WO_COLS inputs and n_embd rows, which mm() takes to mm_xe's one-job dgroupej<MP> (dispatch_n = ntok <= SB_MAX; the
    // lane-order branch before mm never takes a Q8E matrix, multi_ok, checked anyway). tail: also the 4-tap post
    // convolution of n_embd channels, and not an INK_NO_FMA build (as wo_tail_at). Dumps keep it (ob and att are not dumped).
    bool wo_mr_at(const W &w, const W &post_conv, int ntok, int an, bool tail) const {
        if (ntok < 2 || ntok > SB_MAX || an != ntok || mrows || !xdPe || w.kind != K_Q8_0E || (mm_wo > 0 && multi_ok(w.view())))
            return false;
        const int64_t cols = (int64_t)w.t->ne[0], rows = (int64_t)w.t->rows();
        const int64_t att_w = (int64_t)m.hp.n_head * m.hp.head_dim;
        if (cols != xd::WO_COLS || att_w != xd::WO_COLS || rows != m.hp.n_embd || rows < 16 || rows % 16 != 0 || rows >= 16384)
            return false;
        if (!tail) return true;
#ifndef INK_WIDE_MULTI
        if ((!(xdm28_on || xwo_g2_on || xdense_pipe_on) && ntok > 4) || dump.on()) return false; // xdense_pipe/xwo_g2/xdm28 enable zero-spill MR=8 EjTail
#else
        if (ntok > 4 || dump.on()) return false; // MR=8 keeps zero-spill EjNone (PE parts still run for 2..8 tokens)
#endif
        if (m.hp.n_conv != 4 || !post_conv.t || post_conv.t->ne[0] != 4 || post_conv.t->rows() != rows) return false;
#ifdef INK_NO_FMA
        return false; // (the tail inside is not checked in this build)
#else
        return true;
#endif
    }
    // the 2-8-token attention output (wo_mr_at): what mm() runs for it (mm_xe: split_e of x into slot 3, then the one-job
    // dgroupej<MP>), without the split when the attention wrote those parts (pe), with attn_tail's work inside when tl.cv
    // (y = attn_out then)
    void wo_mr(const W &w, const float *x, float *y, int ntok, bool pe, const xd::EjTail &tl) {
        const int cols = (int)w.t->ne[0], rows = (int)w.t->rows();
        uint16_t *P = xdPe + 3 * xe_slot();
        if (!pe) split_e(x, cols, ntok, P);
        xd::EJobs jb{};
        xd::ejob_add(jb, w.p, rows, P, y, rows, ekind(w.kind));
        with_mp(ntok, [&]<int MP>() {
            if (pe && MP != pe_mp(ntok)) throw std::runtime_error("engine: wo_mr: parts width");
            pr(wlabel(w), xd::dgroupej<MP>(d.q, jb, cols, ntok, tl));
        });
    }
#ifndef INK_WIDE_MULTI
    // Win #50B-v2 (INK_XWO_G2=1) / Win #39 (INK_XDM28=1): single-job XWoG2M28 (G2 K-group folding) or XWoQ8Fast
    // (STRM_1, PAR_RED=true, PA_STEP, grf_size<128>, 0 spills), including zero-spill fused EjTail for M=2..8!
    // Returns true iff the fused EjTail ran inside WO (caller suppresses separate attn_tail); returns false if non-tail
    // WO ran writing to ob (caller runs separate attn_tail).
    bool wo_mr_fast(const W &w, int ip, int il, const float *x, float *y, int ntok, bool pe, const xd::EjTail &tl) {
        const int cols = (int)w.t->ne[0], rows = (int)w.t->rows();
        if (cols != xdm28::WO_COLS || w.w_bytes == 0) throw std::runtime_error("engine: wo_mr_fast: unexpected shape");
        uint16_t *P = xdPe + 3 * xe_slot();
        if (!pe) split_e(x, cols, ntok, P);
        const size_t pe_bytes =
            xdPe_u16 > 3 * xe_slot() ? std::min(xe_slot(), xdPe_u16 - 3 * xe_slot()) * sizeof(uint16_t) : 0;
        const size_t y_bytes = (y == ob) ? ob_bytes : act_e_bytes;
        xdm28::TailSpec ts{};
        const xdm28::TailSpec *tsp = nullptr;
        xdr2::TailSpec xts{};
        const xdr2::TailSpec *xtsp = nullptr;
        if (tl.cv) {
            const size_t kd_off = size_t{6} * (size_t)m.hp.n_head_kv * (size_t)m.hp.head_dim;
            const size_t cv_f = (ip >= 0 && (size_t)ip < wo_conv_w_floats.size()) ? wo_conv_w_floats[ip] : 0;
            const size_t st_f = conv_slot_floats > kd_off ? conv_slot_floats - kd_off : 0;
            const size_t stok_off = (size_t)il * (size_t)conv_n + kd_off;
            const size_t stok_f = (tl.stok && cst_floats > stok_off) ? (cst_floats - stok_off) : 0;
            const size_t act_f = act_e_bytes / sizeof(float);
            ts.cv = tl.cv; ts.cv_floats = cv_f;
            ts.si = tl.si; ts.si_floats = st_f;
            ts.so = tl.so; ts.so_floats = st_f;
            ts.stok = tl.stok; ts.stok_floats = stok_f; ts.sst = tl.sst;
            ts.res = tl.res; ts.res_floats = tl.res ? act_f : 0;
            ts.fo = tl.fo; ts.fo_floats = tl.res ? act_f : 0;
            ts.sc = tl.sc;
            tsp = &ts;

            xts.cv = tl.cv; xts.cv_floats = cv_f;
            xts.si = tl.si; xts.si_floats = st_f;
            xts.so = tl.so; xts.so_floats = st_f;
            xts.stok = tl.stok; xts.stok_floats = stok_f; xts.sst = tl.sst;
            xts.res = tl.res; xts.res_floats = tl.res ? act_f : 0;
            xts.fo = tl.res ? tl.fo : nullptr; xts.fo_floats = tl.res ? act_f : 0;
            xts.sc = tl.sc;
            xtsp = &xts;
        }
        if (try_run_xdp_wo_m28(w, ntok, pe, P, pe_bytes, y, y_bytes, xtsp)) return xtsp != nullptr;
        if (xwo_g2_on && cols == xdr2::WO_COLS) {
            bool g2_done = false;
            try {
                auto run_g2 = [&]<int MP>() {
                    if (pe && MP != pe_mp(ntok)) throw std::runtime_error("engine: wo_mr_fast: parts width");
                    const xdr2::WoG2M28Plan wp =
                        xdr2::WoG2M28Plan::make(MP, rows, cols, ntok, rows, w.p, w.w_bytes, P, pe_bytes, y, y_bytes, xtsp);
#ifndef INK_NO_FMA
                    if (xtsp) { pr(wlabel(w), xdr2::launch_wo_g2_m28<MP, true>(d.q, wp)); return; }
#endif
                    pr(wlabel(w), xdr2::launch_wo_g2_m28<MP, false>(d.q, wp));
                };
                if (ntok <= 2) run_g2.template operator()<2>();
                else if (ntok <= 4) run_g2.template operator()<4>();
                else run_g2.template operator()<8>();
                g2_done = true;
            } catch (const std::invalid_argument &) {
                g2_done = false;
            }
            if (g2_done) return xtsp != nullptr;
        }
        if (!xdm28_on) {
            // xd::dgroupej<8> does not support fused EjTail: fall back to plain non-tail WO into ob so caller runs attn_tail.
            if (tl.cv && ntok > 4) {
                wo_mr(w, x, ob, ntok, true, xd::EjTail{}); // P was already populated above if !pe
                return false;
            }
            wo_mr(w, x, y, ntok, true, tl); // P was already populated above if !pe
            return tl.cv != nullptr;
        }
        auto run_mp = [&]<int MP>() {
            if (pe && MP != pe_mp(ntok)) throw std::runtime_error("engine: wo_mr_fast: parts width");
            const xdm28::WoPlan wp = xdm28::WoPlan::make(MP, rows, ntok, rows, w.p, w.w_bytes, P, pe_bytes, y, y_bytes, tsp);
#ifndef INK_NO_FMA
            if (tsp) { pr(wlabel(w), xdm28::launch_wo_fast<MP, true>(d.q, wp)); return; }
#endif
            pr(wlabel(w), xdm28::launch_wo_fast<MP, false>(d.q, wp));
        };
        if (ntok <= 2) run_mp.template operator()<2>();
        else if (ntok <= 4) run_mp.template operator()<4>();
        else run_mp.template operator()<8>();
        return tsp != nullptr;
    }
#endif
    // dispatch_n preserves the unpruned step's kernel family when app 47 evaluates only a live suffix.
    void mm(const W &w, const float *x, float *y, int ntok, int dispatch_n = 0) {
        if (dispatch_n < 1) dispatch_n = ntok;
        if (is_xe(w.kind)) { mm_xe(w, x, y, ntok, dispatch_n); return; }
        int cols = (int)w.t->ne[0], rows = (int)w.t->rows();
        if (dispatch_n == 1) {
            if (split_on && split_ok(w.view())) { // few F32 rows: chunks split across sub-groups (multi.hpp gemv_split)
                SplitJobs sj;
                split_add(sj, w.view(), x, y);
                pr(wlabel(w), gemv_split(d.q, sj));
                return;
            }
            pr(wlabel(w), gemv_v(d.q, w.view(), x, cols, y, rows, 1, tune(w)));
            return;
        }
        DTune dt;
        if (dense_tiles(w, dispatch_n, dt)) {
            if (!(xd_keep && x == xd_src && ntok == xd_n && cols == xd_cols)) {
                pr("dense_gather", dense_gather(d.q, x, cols, ntok, cols, Xd));
                xd_src = xd_keep ? x : nullptr; xd_n = ntok; xd_cols = cols;
            }
            WView v = w.view();
            if (v.kind == K_Q6_KP && !q6u.empty()) { auto it = q6u.find(w.t); if (it != q6u.end()) v = it->second; }
            pr(wlabel(w), dense_t(d.q, v, ntok, Xd, y, rows, dt));
            return;
        }
        if (mm_multi > 0 && dispatch_n <= 8 && rows >= mm_multi_minrows && multi_ok(w.view())) {
            MultiJobs mj;
            multi_add(mj, w.view(), x, y, mm_multi, cols, rows);
            pr(wlabel(w), gemv_multi_m(d.q, mj, ntok, false, 2, true));
            return;
        }
#ifndef INK_WIDE_MULTI
        if (df2_inj_gemv_on && w.kind == K_Q8_0P && dispatch_n >= 4 && dispatch_n <= 8 && ntok >= 1 && ntok <= dispatch_n &&
            cols > 0 && cols % 32 == 0 && rows > 0) {
            const size_t w_cap = w.w_bytes ? w.w_bytes : owned_rem_of(w.p);
            const size_t x_cap = owned_rem_of(x) / sizeof(float);
            const size_t y_cap = owned_rem_of(y) / sizeof(float);
            if (w_cap > 0 && x_cap > 0 && y_cap > 0) {
                df2inj::Spec sp{};
                sp.W = w.p; sp.rb = w.rb; sp.w_bytes = w_cap;
                sp.rows = rows; sp.cols = cols; sp.M = ntok; sp.sgw = 0;
                sp.x = x; sp.ldx = cols; sp.x_cap = x_cap;
                sp.y = y; sp.ldy = rows; sp.y_cap = y_cap;
                std::optional<df2inj::Plan> plan;
                try {
                    plan.emplace(df2inj::Plan::make(sp, df2inj::Arm::R2_IL4_G128));
                } catch (const std::invalid_argument &) {
                    plan.reset();
                }
                if (plan.has_value()) {
                    pr(wlabel(w), df2inj::launch_r2_il4_m18(d.q, *plan));
                    return;
                }
            }
        }
#endif
        Tune tm = tune_m(w);
        int nfull = ntok / tm.mr * tm.mr, rem = ntok - nfull;
        if (nfull) pr(wlabel(w), gemv_v(d.q, w.view(), x, cols, y, rows, nfull, tm));
        if (rem) {
            Tune tr = tm;
            tr.mr = rem;
            pr(wlabel(w), gemv_v(d.q, w.view(), x + (size_t)nfull * cols, cols, y + (size_t)nfull * rows, rows, rem, tr));
        }
    }
    const float *f32(const W &w) const {
        if (!w) return nullptr;
        if (w.t->type != G_F32) throw std::runtime_error("engine: expected F32 tensor " + w.t->name);
        if (w.kind != K_RAW) throw std::runtime_error("engine: F32 tensor " + w.t->name + " is not in the file layout");
        return (const float *)w.p;
    }
    Prof prof;
    void pr(const std::string &label, sycl::event e) { prof.add(label, e); }
#ifdef INK_WIDE_MULTI
    // A single-sequence ring9 step runs the incumbent prep/attention kernels on the shared staging ring. The tight-ring
    // members are restored immediately after commit is queued; on any earlier exception the destructor restores without a commit.
    struct Ring9Stage {
        Engine &e;
        int il, pos0, ntok, kd, win;
        sycl::half *Kt, *Vt;
        int old_vld, old_mask;
        bool active = false;
        Ring9Stage(Engine &e_, int il_, int pos0_, int ntok_, int kd_, int win_)
            : e(e_), il(il_), pos0(pos0_), ntok(ntok_), kd(kd_), win(win_), Kt(e.Kc[il]), Vt(e.Vc[il]),
              old_vld(e.kvl[il]), old_mask(e.kmask[il]) {
            if (e.mrows || !e.ring9[il]) return;
            if (!e.stK || !e.stV) throw std::runtime_error("engine: ring9 staging ring is not allocated");
            (void)fz::stage_gather_swa(e.d.q, Kt, Vt, e.stK, e.stV, kd, pos0, ntok, win);
            e.Kc[il] = e.stK; e.Vc[il] = e.stV; e.kvl[il] = swa9::STAGE; e.kmask[il] = swa9::STAGE - 1;
            active = true;
        }
        Ring9Stage(const Ring9Stage &) = delete;
        Ring9Stage &operator=(const Ring9Stage &) = delete;
        void restore() {
            e.Kc[il] = Kt; e.Vc[il] = Vt; e.kvl[il] = old_vld; e.kmask[il] = old_mask;
        }
        void finish() {
            if (!active) return;
            (void)fz::stage_commit_swa(e.d.q, e.stK, e.stV, Kt, Vt, kd, pos0, ntok, win);
            restore();
            active = false;
        }
        ~Ring9Stage() { if (active) restore(); }
    };
#endif
    // The last application (physical layer 23): the first query row whose attention a later value reads, rounded down
    // to attn_flash_tile's 8 queries (0: every row). The step's output is the last row's logits; the rows that live on
    // are the K/V cache (attn_prep, every row as before) and the convolution states (the last 3 rows of wo's output,
    // attn_tail; the last 3 expert combines, ffn_tail). l_out[t] reads combines t-3..t, combine u reads attn_out[u]
    // through ffn_inp and the MoE (each row its own), and attn_out[u] reads wo rows u-3..u. Thus attention rows
    // ntok-7..ntok-1 cover the last l_out and both states. The suffix's product calls keep the unpruned step's dispatch
    // family; only their row counts and base pointers move. Every row is needed by all-logit steps, the drafter,
    // observers, checks, rows of different sequences and dumps. The spec is shared by downstream and upstream pruning.
    App47LiveSpec app47_live_spec(int il, int ntok, bool flash_tile, bool loop_message) const {
        App47LiveSpec s{};
        s.ntok = ntok; s.app = il; s.n_app = m.hp.n_app; s.physical = m.hp.phys(il);
        s.att_live = att_live; s.no_prune = no_prune; s.flash_tile = flash_tile; s.loop_message = loop_message;
        s.swa = m.hp.swa[il]; s.all_logits = all_logits; s.drafter_features = feat; s.drafter_hook = !!on_drafter_step;
        s.observer = !!on_step; s.keep_states = keep_states; s.multi_sequence = mrows;
        s.route_stats = route_stats; s.dump = dump.on();
#ifndef INK_WIDE_MULTI
        if (tp2_rank > 0 && tp2_peer_obs) s.observer = true;
#endif
        return s;
    }
    // the token embedding table in host memory (ink_run leaves it off the card: m.tok_embd.p null; INK_EMBD_HOST=0 keeps
    // it there): each step's rows are decoded on the host with the kernel's expressions (F<type>::decode32: Q8_0 y = q * d,
    // one multiply) into one of two staging buffers and copied to the card in queue order
    std::vector<uint8_t> embd_tab;
    std::vector<float> embd_stage[2];
    sycl::event embd_ev[2];
    int embd_k = 0;
    int32_t last_tok = -1; // the host's copy of next_token()'s choice (ids[0] for step(nullptr, 1))
    // picture rows (src/vision.hpp) by their ids: ids from XID0 up stand for rows the caller registered here (2304
    // floats in host memory each), read in place of a token's embedding and without the token norm
    // (notes/inkling2-vision.md 4.2)
    static constexpr int32_t XID0 = 1 << 30;
    std::unordered_map<int32_t, const float *> xrow;
    void embed(const int32_t *tok, int ntok, float *dst) {
        const Tensor &t = *m.tok_embd.t;
        const int n = (int)t.ne[0], nc = n / 32;
        const size_t rb = t.row_bytes();
        const int64_t rows = (int64_t)t.rows();
        // (a split's later engines have no table of their own: the first one's, in host memory too; the drafter's anchor)
        const Engine *te = this;
        while (te->embd_tab.empty() && te->prev) te = te->prev;
        const std::vector<uint8_t> &tab = te->embd_tab;
        if (tab.size() < (size_t)rows * rb) throw std::runtime_error("engine: no embedding table in host memory");
        std::vector<float> &st = embd_stage[embd_k];
        embd_ev[embd_k].wait(); // the copy that last read this buffer
        st.resize((size_t)ntok * n);
        fmt::dispatch(t.type, [&]<class FT>() {
            for (int i = 0; i < ntok; ++i) {
                if (tok[i] >= XID0) {
                    auto it = xrow.find(tok[i]);
                    if (it == xrow.end()) throw std::runtime_error("engine: picture row " + std::to_string(tok[i]) + " is not loaded");
                    std::memcpy(st.data() + (size_t)i * n, it->second, sizeof(float) * n);
                    continue;
                }
                if (tok[i] < 0 || tok[i] >= rows) throw std::runtime_error("engine: token id " + std::to_string(tok[i]) + " out of range");
                const uint8_t *row = tab.data() + (size_t)tok[i] * rb;
                for (int c = 0; c < nc; ++c) FT::decode32(row, c, st.data() + (size_t)i * n + 32 * c);
            }
        });
        embd_ev[embd_k] = d.q.memcpy(dst, st.data(), sizeof(float) * (size_t)ntok * n);
        pr("get_rows", embd_ev[embd_k]);
        embd_k ^= 1;
    }
    static std::string wlabel(const W &w) {
        const std::string &n = w.t->name;
        size_t a = n.rfind(".weight");
        std::string s = n.substr(0, a);
        if (s.compare(0, 4, "blk.") == 0) s = s.substr(s.find('.', 4) + 1);
        static const bool types = std::getenv("INK_PROF_TYPES") != nullptr; // profile labels with the weight format
        return types ? "w:" + s + ":" + type_name(w.t->type) : "w:" + s;
    }
    std::string nm(const char *s, int il) const { return std::string(s) + "-" + std::to_string(il); }
    // an expert kernel's profile label, with the weight format under INK_PROF_TYPES
    static std::string mlabel(const char *b, const WView &v) {
        static const bool types = std::getenv("INK_PROF_TYPES") != nullptr;
        return types ? std::string(b) + ":" + type_name(v.t->type) : std::string(b);
    }

    // Win #58C: Zero-private-stack save-bearing mix dispatcher instantiating ONLY the 11 live Inkling-2-Mini variants
    // (SaveOnly<false>, OutSave<2/3, false/true>, NormSave<2/3/4, false/true>); any other shape falls back to fz::mix_fused.
    bool try_mix_save_nopriv(const fz::MixF &a, float *out, const fz::NormOut *no, int n, int ntok,
                             const fz::Warm &wm, const char *label) {
        if (!mix_save_nopriv_on || a.mk_slot < 0) return false;
        const uint64_t *qh = mix_qall_host.empty() ? nullptr : mix_qall_host.data();
        const size_t qhc = mix_qall_host.size();
        const size_t *qe = (qh && mix_qall_ext.size() == qhc) ? mix_qall_ext.data() : nullptr;
        const mixsnp::SaveSpec sp = mixsnp::make_spec(a, (int)lbuf.size(), (size_t)m.hp.n_embd, out, no, m.hp.eps,
                                                      n, ntok, wm, qh, qhc, qe);
        const mixsnp::SaveRoute r = mixsnp::save_decide(sp);
        if (r.route == mixsnp::SaveRouteKind::MALFORMED) {
            throw std::runtime_error(std::string("mix_save_nopriv: malformed call, nothing launched: ") +
                                     (r.why ? r.why : "invalid"));
        }
        if (!r.live) return false;
        const bool want_warm = r.has_warm;
        if (r.kind == mixsnp::SaveKind::SAVE_ONLY && want_warm) return false;
        if (r.kind == mixsnp::SaveKind::OUT_SAVE && (r.ns < 2 || r.ns > 3)) return false;
        if (r.kind == mixsnp::SaveKind::NORM_SAVE && (r.ns < 2 || r.ns > 4)) return false;

        std::optional<mixsnp::SavePlan> plan;
        try {
            plan.emplace(mixsnp::SavePlan::make(sp));
        } catch (const std::invalid_argument &) {
            return false;
        }
        sycl::event ev;
        if (plan->kind() == mixsnp::SaveKind::SAVE_ONLY) {
            ev = mixsnp::launch_save_only<false>(d.q, *plan);
        } else if (plan->kind() == mixsnp::SaveKind::OUT_SAVE) {
            if (want_warm) {
                ev = (plan->ns() == 2) ? mixsnp::launch_out_save<2, true>(d.q, *plan)
                                       : mixsnp::launch_out_save<3, true>(d.q, *plan);
            } else {
                ev = (plan->ns() == 2) ? mixsnp::launch_out_save<2, false>(d.q, *plan)
                                       : mixsnp::launch_out_save<3, false>(d.q, *plan);
            }
        } else {
            if (want_warm) {
                ev = (plan->ns() == 2) ? mixsnp::launch_norm_save<2, true>(d.q, *plan)
                   : (plan->ns() == 3) ? mixsnp::launch_norm_save<3, true>(d.q, *plan)
                                       : mixsnp::launch_norm_save<4, true>(d.q, *plan);
            } else {
                ev = (plan->ns() == 2) ? mixsnp::launch_norm_save<2, false>(d.q, *plan)
                   : (plan->ns() == 3) ? mixsnp::launch_norm_save<3, false>(d.q, *plan)
                                       : mixsnp::launch_norm_save<4, false>(d.q, *plan);
            }
        }
        pr(label, ev);
        return true;
    }

    // the table form of a mix (fz::mix_fused) when every block has a table slot and the query has a table index;
    // mk >= 0: also save cur at table slot mk
    bool mix_f(const std::vector<const float *> &blocks, const float *cur, const float *query, int nq, int qi0, int mk,
               float *out, const fz::NormOut *no, int n, const char *label, int t0 = 0) {
        if (!mix_tab || qi0 < 0) return false;
        fz::MixF a{};
        const int nb = (int)blocks.size();
        if (nb + 1 > ops::MIX_MAX) throw std::runtime_error("engine: too many blocks");
        for (int s = 0; s < nb; ++s) {
            a.st[s] = blocks[nb - 1 - s];
            a.slot[s] = slot_of(a.st[s]);
            if (a.slot[s] < 0) return false;
        }
        a.st[nb] = cur;
        a.ns = nb + 1;
        a.query = query; a.nq = nq; a.qi0 = qi0;
        a.tinv = tab_inv; a.tsc = tab_sc; a.T = T; a.NQA = mix_nqa; a.mk_slot = mk; a.qall = mix_qall; a.t0 = t0;
        if (!pend.sink) pend.sink = warm_sink;
        if (a.mk_slot >= 0 && mix_fast && try_mix_save_nopriv(a, out, no, n, n_tok, pend, label)) {
        } else if (mix_live_on && mix_fast) {
            if (mix_nopriv_on)
                pr(label, mixnp::mix_live_nopriv(d.q, mlo::MIX_NS_RMS, a, (int)lbuf.size(), m.hp.n_embd, out, no, m.hp.eps, n, n_tok, pend, 1));
            else
                pr(label, mlo::mix_live(d.q, mlo::MIX_NS_RMS, a, (int)lbuf.size(), m.hp.n_embd, out, no, m.hp.eps, n, n_tok, pend, 1));
        } else
            pr(label, fz::mix_fused(d.q, a, m.hp.n_embd, out, no, m.hp.eps, n, n_tok, pend, mix_fast ? 1 : 0));
        pend = {};
        return true;
    }
    // save cur's scale and query scores at table slot mk (role B of mix_fused alone)
    void save_state(const float *cur, int mk, int t0 = 0) {
        if (!mix_tab || mk < 0) return;
        fz::MixF a{};
        a.st[0] = cur; a.ns = 1; a.nq = 0;
        a.tinv = tab_inv; a.tsc = tab_sc; a.T = T; a.NQA = mix_nqa; a.mk_slot = mk; a.qall = mix_qall; a.t0 = t0;
        if (mix_fast && try_mix_save_nopriv(a, nullptr, nullptr, m.hp.n_embd, n_tok, fz::Warm{}, "mix_save")) return;
        pr("mix_save", fz::mix_fused(d.q, a, m.hp.n_embd, nullptr, nullptr, m.hp.eps, m.hp.n_embd, n_tok, fz::Warm{},
                                     mix_fast ? 1 : 0));
    }
    // mix(blocks, cur, query) with nq queries (inkling2.cpp:221); results query-major in out
    void mix(const std::vector<const float *> &blocks, const float *cur, const float *query, int nq, float *out, int n,
             int qi0 = -1, int mk = -1, int t0 = 0) {
        if (mix_f(blocks, cur, query, nq, qi0, mk, out, nullptr, n, "mix_out", t0)) return;
        save_state(cur, mk, t0);
        ops::MixArgs a;
        int nb = (int)blocks.size();
        if (nb + 1 > ops::MIX_MAX) throw std::runtime_error("engine: too many blocks");
        for (int s = 0; s < nb; ++s) a.st[s] = blocks[nb - 1 - s] + (size_t)t0 * n;
        a.st[nb] = cur + (size_t)t0 * n;
        a.ns = nb + 1;
        if (mix_v1) { pr("mix", ops::mix(d.q, a, m.hp.n_embd, query, nq, out, n, n_tok)); return; }
        pr("mix_scores", fz::mix_scores(d.q, a, m.hp.n_embd, query, nq, mix_inv, mix_sc, n, n_tok));
        pr("mix_out", ops::mix_out(d.q, a, m.hp.n_embd, nq, mix_inv, mix_sc, out, n, n_tok));
    }
    // mix() followed by rms_norm (eps of the model) of each query's result: no.y[j] = norm(mix_j) * no.w[j]
    void mix_norm(const std::vector<const float *> &blocks, const float *cur, const float *query, int nq, fz::NormOut no, int n,
                  int qi0 = -1, int mk = -1, int t0 = 0) {
        if (mix_f(blocks, cur, query, nq, qi0, mk, nullptr, &no, n, "mix_norm", t0)) return;
        save_state(cur, mk, t0);
        ops::MixArgs a;
        int nb = (int)blocks.size();
        if (nb + 1 > ops::MIX_MAX) throw std::runtime_error("engine: too many blocks");
        for (int s = 0; s < nb; ++s) a.st[s] = blocks[nb - 1 - s] + (size_t)t0 * n;
        a.st[nb] = cur + (size_t)t0 * n;
        a.ns = nb + 1;
        pr("mix_scores", fz::mix_scores(d.q, a, m.hp.n_embd, query, nq, mix_inv, mix_sc, n, n_tok));
        pr("mix_norm", fz::mix_out_norm(d.q, a, m.hp.n_embd, nq, mix_inv, mix_sc, nullptr, no, m.hp.eps, n, n_tok));
    }
    bool cdf_down_ok(const W &ld, size_t &w_bytes_out) const {
        if (!ld || !ld.p || !ld.t || ld.kind != K_F32H || ld.t->type != G_F32 || ld.rb != cdf::ROW_BYTES_F32H ||
            ld.t->n_dims != 2 || ld.t->ne.size() != 4 || ld.t->ne[0] != (int64_t)cdf::COLS ||
            ld.t->ne[1] != (int64_t)cdf::ROWS || ld.t->ne[2] != 1 || ld.t->ne[3] != 1 ||
            ld.t->rows() != (int64_t)cdf::ROWS ||
            ld.t->bytes != (uint64_t)cdf::ROWS * (uint64_t)cdf::COLS * sizeof(float) ||
            (reinterpret_cast<uintptr_t>(ld.p) % 16) != 0)
            return false;
        if (ld.w_bytes < (size_t)cdf::ROWS * cdf::ROW_BYTES_F32H) return false;
        w_bytes_out = ld.w_bytes;
        return true;
    }
    bool ctl64_pair_ok(const W &ga, const W &fo) const {
        return ctl64_pack_on && ga && fo && ga.p && fo.p && ctl64_pairs.count({ga.p, fo.p}) != 0;
    }
#ifdef INK_WIDE_MULTI
    bool ctl64w_pair_ok(const W &ga, const W &fo) const {
        return wide_cfg.ctl_wide_pack16 && ga && fo && ga.p && fo.p &&
               (reinterpret_cast<uintptr_t>(ga.p) % ctl64w::W_ALIGN) == 0 &&
               (reinterpret_cast<uintptr_t>(fo.p) % ctl64w::W_ALIGN) == 0 &&
               ctl64_pairs.count({ga.p, fo.p}) != 0;
    }
    static ctl64w::ModT<CtlOp> make_ctl64w_mod(const W &ga, const W &fo, const float *z, size_t z_floats,
                                               const float *cur, const float *mg, float *y, int n, int E, int R) {
        ctl64w::ModT<CtlOp> mo{};
        mo.g = ga.p;
        mo.f = fo.p;
        mo.x = z;
        mo.ldx = R;
        mo.op = CtlOp{cur, mg, y, E};
        mo.g_bytes = ctl64w::F32_BYTES;
        mo.f_bytes = ctl64w::F32_BYTES;
        mo.x_floats = z_floats;
        const size_t vf = (size_t)n * (size_t)E;
        mo.out_floats = vf;
        mo.cur_floats = vf;
        mo.msg_floats = vf;
        mo.packed_verified = true;
        return mo;
    }
#endif
    // control(cur, msg, layer, module) (inkling2.cpp:237) into y. reuse_state lives for exactly one same-application
    // control loop: entering any call consumes it, and only a completed ctl_norm_tiles -> dense_t -> ctl_out_r64 path arms it.
    void control(const float *cur, const float *mg, const Layer &l, int mod, float *y, CtlNormReuse &reuse_state) {
        const HParams &h = m.hp;
        int n = n_tok, E = h.n_embd;
        constexpr float eps = 1e-6f;
        const bool reuse_match = reuse_state.take(cur, Xd, n, E, eps); // also invalidates before any fallback can touch Xd
        bool made_tiles = false;
        DTune dd;
        const W &ld = l.loop_down[mod];
        size_t ld_cap_bytes = 0;
#ifdef INK_WIDE_MULTI
        if (n >= cdfw::M_MIN && n <= cdfw::M_MAX && wide_cfg.ctl_wide_fused && E == cdfw::E &&
            h.gate_rank == cdfw::ROWS && cur && mg && ctl_z && cdf_down_ok(ld, ld_cap_bytes)) {
            const size_t ab_f = (size_t)n * (size_t)E;
            const size_t z_f = (size_t)T * (size_t)h.gate_rank;
            const cdfw::ModuleInput mi = cdfw::from_wview(ld.view(), cur, ab_f, mg, ab_f, ld_cap_bytes,
                                                          ctl_z, z_f, h.gate_rank);
            const auto plan = cdfw::Plan<1>::make({mi}, n, eps);
            pr("ctl_down_fused1_w", cdfw::launch_tok2<1>(d.q, plan));
        } else
#endif
        if (n > 1 && ctl_nt_on() && E == 2304 && (int)ld.t->ne[0] == 2 * E && dense_tiles(ld, n, dd)) {
            // the norms straight into the tiles' input layout (ctl_norm_tiles: rms_norm_multi + dense_gather's values)
            // The direct dense_t below only reads Xd. Reuse requires the preceding call to have armed the same cur/shape.
            made_tiles = true;
            pr("ctl_norm", ctl_norm_tiles(d.q, cur, mg, E, n, eps, Xd, ctl_reuse_on && reuse_match));
            xd_src = nullptr;
            WView v = ld.view();
            if (v.kind == K_Q6_KP && !q6u.empty()) { auto it = q6u.find(ld.t); if (it != q6u.end()) v = it->second; }
            pr(wlabel(ld), dense_t(d.q, v, n, Xd, ctl_z, (int)ld.t->rows(), dd));
        } else if (n == 1 && ctl_down_fused_on && E == cdf::E && h.gate_rank == cdf::ROWS && cur && mg && ctl_z && cdf_down_ok(ld, ld_cap_bytes)) {
            const cdf::ModuleInput mi = cdf::from_wview(ld.view(), cur, (size_t)E, mg, (size_t)E, ld_cap_bytes, ctl_z, (size_t)h.gate_rank);
            const auto plan = cdf::Plan<1>::make({mi}, 2, eps);
            pr("ctl_down_fused", cdf::launch_rwg<2, 1>(d.q, plan));
        } else {
            const fz::NormJob jobs[2] = {{cur, ctl_h, nullptr, E, 2 * E}, {mg, ctl_h + E, nullptr, E, 2 * E}};
            pr("ctl_norm", fz::rms_norm_multi(d.q, jobs, 2, E, n, 1e-6f));
            mm(ld, ctl_h, ctl_z, n);
        }
        const W &ga = l.loop_gain[mod], &fo = l.loop_forget[mod];
        if (ga.t->type != fo.t->type || ga.rb != fo.rb || ga.kind != fo.kind) throw std::runtime_error("engine: gain/forget layouts differ");
#ifdef INK_WIDE_MULTI
        if (n >= 9 && n <= ctl64w::MAX_TOK && E == ctl64w::ROWS && h.gate_rank == ctl64w::COLS &&
            cur && mg && y && ctl_z && (reinterpret_cast<uintptr_t>(ctl_z) % ctl64w::X_ALIGN) == 0 &&
            ctl64w_pair_ok(ga, fo)) {
            ctl64w::JobsT<CtlOp> jb{};
            jb.nm = 1;
            jb.nt = n;
            jb.wg = ctl64w::WG_DEFAULT;
            jb.m[0] = make_ctl64w_mod(ga, fo, ctl_z, (size_t)T * (size_t)h.gate_rank, cur, mg, y, n, E, h.gate_rank);
            pr("ctl_out", ctl64w::launch_pack16_t1(d.q, ctl64w::Plan<CtlOp>::make(jb)));
            if (made_tiles && ctl_reuse_on) reuse_state.arm(cur, Xd, n, E, eps);
            return;
        }
#endif
        DTune dt;
        if (n > 1 && dense_tiles(ga, n, dt)) {
            // 64-column F32 rows: ctl_out_r64 reads ctl_z as it is (the same values; INK_CTL64=0: the tiles below)
            if (ctl64_on() && h.gate_rank == 64 && ga.kind == K_RAW && fo.kind == K_RAW && ga.t->type == G_F32 && ga.rb == 256 && fo.rb == 256 && E % 16 == 0) {
                pr("ctl_out", ctl_out_r64(d.q, (const float *)ga.p, (const float *)fo.p, E, ctl_z, n, CtlOp{cur, mg, y, E}));
                // ctl_out_r64 reads ctl_z/cur/mg and writes y, not Xd: the next same-loop module may reuse half 0.
                if (made_tiles && ctl_reuse_on) reuse_state.arm(cur, Xd, n, E, eps);
                return;
            }
            if (ctl64_on() && h.gate_rank == 64 && ga.kind == K_F32H && fo.kind == K_F32H && ga.rb == 128 && fo.rb == 128 && E % 16 == 0) { // (halfwords)
                pr("ctl_out", ctl_out_r64(d.q, (const uint16_t *)ga.p, (const uint16_t *)fo.p, E, ctl_z, n, CtlOp{cur, mg, y, E}));
                if (made_tiles && ctl_reuse_on) reuse_state.arm(cur, Xd, n, E, eps);
                return;
            }
            pr("dense_gather", dense_gather(d.q, ctl_z, h.gate_rank, n, h.gate_rank, Xd));
            // INK_CTL_T=<row pairs>,<sub-groups> (default 1,8): the op after a local-memory transpose (DensePairTS:
            // the op's reads and writes 16 consecutive rows per sub-group; the same values; INK_PROF 3K prompt, card 3:
            // 199.2 -> 146.5 us per launch, 1,16 150.9, 1,32 159.1, 2,16 215.9); 0,0 = DensePairT, 1 x 1 (before)
            static const DTune ct = [] {
                DTune t{1, 8};
                if (const char *e = std::getenv("INK_CTL_T")) std::sscanf(e, "%d,%d", &t.R, &t.sgw);
                return t;
            }();
            if (ct.R > 0) pr("ctl_out", dense_pair_ts(d.q, ga.view(), fo.p, E, n, Xd, CtlOp{cur, mg, y, E}, ct));
            else pr("ctl_out", dense_pair_t(d.q, ga.view(), fo.p, E, n, Xd, CtlOp{cur, mg, y, E}, DTune{1, 1}));
            return;
        }
        if (n == 1 && ctl_batch && ctl_multi_ok(ga.view(), fo.view())) {
            CtlJobs cj;
            ctl_add(cj, ga.view(), fo.view(), ctl_z, CtlOp{cur, mg, y, E});
            if (ctl_rows_ok(cj)) {
                if (ctl64_pair_ok(ga, fo) && E == ctl64::ROWS && h.gate_rank == ctl64::COLS)
                    pr("ctl_out", ctl64::ctl_rows64(d.q, cj, ctl64::CTL64_PACK16));
                else
                    pr("ctl_out", ctl_rows(d.q, cj));
                return;
            }
        }
        pr("ctl_out", gemv_pair(d.q, ga.view(), fo.p, 0, E, nullptr, n, ctl_z, h.gate_rank, 0, CtlOp{cur, mg, y, E}, 2));
    }

#ifdef INK_WIDE_MULTI
    // Win #40 (INK_CTL_WIDE_FUSED + INK_CTL_WIDE_PACK16): 9..32-token three-module attention controls in 2 launches
    // (ctl_down_fused3_w -> ctl_out PACK16_T1) using zero extra VRAM by aliasing <=16 KiB of idle P for z[1..2].
    bool control_wide_attn(const float *const *in, const float *const *mg, float *const *out, const Layer &l) {
        const HParams &h = m.hp;
        const int n = n_tok, E = h.n_embd, R = h.gate_rank;
        if (!wide_cfg.ctl_wide_fused || n < cdfw::M_MIN || n > cdfw::M_MAX || E != cdfw::E || R != cdfw::ROWS ||
            !ctl_z || !P || p_alloc_floats < (size_t)2 * (size_t)n * (size_t)R)
            return false;
        size_t ld_cap[3] = {0, 0, 0};
        for (int j = 0; j < 3; ++j) {
            const W &ga = l.loop_gain[j], &fo = l.loop_forget[j];
            if (!in[j] || !mg[j] || !out[j] || !ga || !fo || !ga.p || !fo.p ||
                ga.t->type != fo.t->type || ga.rb != fo.rb || ga.kind != fo.kind ||
                !cdf_down_ok(l.loop_down[j], ld_cap[j]))
                return false;
        }
        const size_t zn = (size_t)n * (size_t)R;
        float *z3[3] = {ctl_z, P, P + zn};
        const size_t z_cap[3] = {(size_t)T * (size_t)R, zn, zn};
        const size_t ab_f = (size_t)n * (size_t)E;
        bool tok4_done = false;
        if (ctl_down_wide_tok4_on && n >= 12 && n <= cdfwt4::W_MAX && E == cdfwt4::E && R == cdfwt4::ROWS) {
            std::optional<cdfwt4::WideTok4Plan<3>> wt4_plan;
            try {
                std::array<cdfwt4::ModuleInput, 3> mis4{};
                for (int j = 0; j < 3; ++j) {
                    const W &ld = l.loop_down[j];
                    mis4[j] = cdfwt4::ModuleInput{in[j], mg[j], ld.p, z3[j], ld.rb, (int)ld.t->rows(), (int)ld.t->ne[0],
                                                  ld.kind, ld.t->type, R, ab_f, ab_f, ld_cap[j], z_cap[j]};
                }
                wt4_plan.emplace(cdfwt4::WideTok4Plan<3>::make(mis4, n, 16, 1e-6f));
            } catch (const std::invalid_argument &) {
                wt4_plan.reset();
            }
            if (wt4_plan.has_value()) {
                pr("ctl_down_fused3_w", cdfwt4::launch_wide_tok4_tiled<16, 3, false>(d.q, *wt4_plan));
                tok4_done = true;
            }
        }
        if (!tok4_done) {
            std::array<cdfw::ModuleInput, 3> mis{};
            for (int j = 0; j < 3; ++j)
                mis[j] = cdfw::from_wview(l.loop_down[j].view(), in[j], ab_f, mg[j], ab_f, ld_cap[j], z3[j], z_cap[j], R);
            pr("ctl_down_fused3_w", cdfw::launch_tok2<3>(d.q, cdfw::Plan<3>::make(mis, n, 1e-6f)));
        }
        if ((reinterpret_cast<uintptr_t>(z3[0]) % ctl64w::X_ALIGN) == 0 &&
            (reinterpret_cast<uintptr_t>(z3[1]) % ctl64w::X_ALIGN) == 0 &&
            (reinterpret_cast<uintptr_t>(z3[2]) % ctl64w::X_ALIGN) == 0 &&
            ctl64w_pair_ok(l.loop_gain[0], l.loop_forget[0]) &&
            ctl64w_pair_ok(l.loop_gain[1], l.loop_forget[1]) &&
            ctl64w_pair_ok(l.loop_gain[2], l.loop_forget[2])) {
            ctl64w::JobsT<CtlOp> jb{};
            jb.nm = 3;
            jb.nt = n;
            jb.wg = ctl64w::WG_DEFAULT;
            for (int j = 0; j < 3; ++j)
                jb.m[j] = make_ctl64w_mod(l.loop_gain[j], l.loop_forget[j], z3[j], z_cap[j],
                                          in[j], mg[j], out[j], n, E, R);
            pr("ctl_out", ctl64w::launch_pack16_t1(d.q, ctl64w::Plan<CtlOp>::make(jb)));
            return true;
        }
        if (n >= 16 && ctl64_on()) {
            const W &ga0 = l.loop_gain[0], &fo0 = l.loop_forget[0];
            const bool gf_f32h = ga0.kind == K_F32H && fo0.kind == K_F32H && ga0.t->type == G_F32 &&
                                 fo0.t->type == G_F32 && ga0.rb == 128 && fo0.rb == 128;
            const bool gf_f32 = ga0.kind == K_RAW && fo0.kind == K_RAW && ga0.t->type == G_F32 &&
                                fo0.t->type == G_F32 && ga0.rb == 256 && fo0.rb == 256;
            bool all_same = gf_f32h || gf_f32;
            const size_t gf_align = gf_f32h ? sizeof(uint16_t) : sizeof(float);
            for (int j = 0; j < 3 && all_same; ++j) {
                const W &ga = l.loop_gain[j], &fo = l.loop_forget[j];
                all_same = ga.kind == ga0.kind && fo.kind == fo0.kind && ga.t->type == ga0.t->type &&
                           fo.t->type == fo0.t->type && ga.rb == ga0.rb && fo.rb == fo0.rb &&
                           ga.t->ne[0] == (int64_t)R && fo.t->ne[0] == (int64_t)R &&
                           ga.t->rows() == (int64_t)E && fo.t->rows() == (int64_t)E &&
                           (reinterpret_cast<uintptr_t>(ga.p) % gf_align) == 0 &&
                           (reinterpret_cast<uintptr_t>(fo.p) % gf_align) == 0;
            }
            if (all_same) {
                if (gf_f32h) {
                    std::array<CtlOut3Module<uint16_t>, 3> om{};
                    for (int j = 0; j < 3; ++j)
                        om[j] = CtlOut3Module<uint16_t>{(const uint16_t *)l.loop_gain[j].p,
                                                        (const uint16_t *)l.loop_forget[j].p,
                                                        z3[j], CtlOp{in[j], mg[j], out[j], E}};
                    pr("ctl_out", ctl_out_3<0, uint16_t>(d.q, om, E, n));
                } else {
                    std::array<CtlOut3Module<float>, 3> om{};
                    for (int j = 0; j < 3; ++j)
                        om[j] = CtlOut3Module<float>{(const float *)l.loop_gain[j].p,
                                                     (const float *)l.loop_forget[j].p,
                                                     z3[j], CtlOp{in[j], mg[j], out[j], E}};
                    pr("ctl_out", ctl_out_3<0, float>(d.q, om, E, n));
                }
                return true;
            }
        }
        for (int j = 0; j < 3; ++j)
            pr("ctl_out", gemv_pair(d.q, l.loop_gain[j].view(), l.loop_forget[j].p, 0, E, nullptr, n,
                                    z3[j], R, 0, CtlOp{in[j], mg[j], out[j], E}, 2));
        return true;
    }
    // INK_WIDE_CTL3: 16..32-token three-module attention controls in 3 launches (ctl_norm_tiles_3 -> dense_t_3 -> ctl_out_3)
    // using zero extra VRAM by aliasing the idle attention score buffer P for modules 1 and 2 scratch (ctl_wide_batch.hpp).
    bool control_wide3(const float *const *in, const float *const *mg, float *const *out, const Layer &l) {
        const HParams &h = m.hp;
        const int n = n_tok, E = h.n_embd;
        if (!wide_cfg.wide_ctl3 || n < 16 || n > 32 || !ctl_nt_on() || !ctl64_on() || E != 2304 || XD_COLS < 2 * E ||
            h.gate_rank != 64 || !Xd || !ctl_z || !P || p_alloc_floats < ctl_wide_alias_floats(E, n))
            return false;
        const W &ld0 = l.loop_down[0], &ga0 = l.loop_gain[0], &fo0 = l.loop_forget[0];
        if (!ld0 || !ga0 || !fo0 || !ld0.p || !ga0.p || !fo0.p) return false;
        const bool down_f32h = ld0.kind == K_F32H && ld0.t->type == G_F32;
        const bool down_f32 = ld0.kind == K_RAW && ld0.t->type == G_F32;
        if (!down_f32h && !down_f32) return false;
        const size_t down_align = down_f32h ? sizeof(uint16_t) : sizeof(float);
        const size_t down_min_rb = (size_t)2 * E * down_align;
        const bool gf_f32h = ga0.kind == K_F32H && fo0.kind == K_F32H && ga0.t->type == G_F32 && fo0.t->type == G_F32 &&
                             ga0.rb == 128 && fo0.rb == 128;
        const bool gf_f32 = ga0.kind == K_RAW && fo0.kind == K_RAW && ga0.t->type == G_F32 && fo0.t->type == G_F32 &&
                            ga0.rb == 256 && fo0.rb == 256;
        if (!gf_f32h && !gf_f32) return false;
        const size_t gf_align = gf_f32h ? sizeof(uint16_t) : sizeof(float);
        const uint64_t want_2e = (uint64_t)2 * (uint64_t)E, want_e = (uint64_t)E, want_r = 64ull;
        for (int j = 0; j < 3; ++j) {
            const W &ld = l.loop_down[j], &ga = l.loop_gain[j], &fo = l.loop_forget[j];
            if (!ld || !ga || !fo || !ld.p || !ga.p || !fo.p || !in[j] || !mg[j] || !out[j]) return false;
            if (ld.t->ne[0] != want_2e || ld.t->rows() != want_r || ld.kind != ld0.kind || ld.t->type != ld0.t->type ||
                ld.rb != ld0.rb || ld.rb < down_min_rb || (ld.rb % down_align) != 0 ||
                (reinterpret_cast<uintptr_t>(ld.p) % down_align) != 0)
                return false;
            if (ga.kind != ga0.kind || fo.kind != fo0.kind || ga.t->type != ga0.t->type || fo.t->type != fo0.t->type ||
                ga.rb != ga0.rb || fo.rb != fo0.rb || ga.t->ne[0] != want_r || fo.t->ne[0] != want_r ||
                ga.t->rows() != want_e || fo.t->rows() != want_e ||
                (reinterpret_cast<uintptr_t>(ga.p) % gf_align) != 0 ||
                (reinterpret_cast<uintptr_t>(fo.p) % gf_align) != 0)
                return false;
        }
        const CtlWideScratch3 sc = ctl_wide_scratch3(Xd, ctl_z, P, p_alloc_floats, E, n);
        std::array<CtlNormTiles3Module, 3> nm{};
        std::array<DenseT3Module, 3> dm{};
        for (int j = 0; j < 3; ++j) {
            nm[j] = CtlNormTiles3Module{in[j], mg[j], sc.Xd[j]};
            dm[j] = DenseT3Module{l.loop_down[j].view(), sc.Xd[j], sc.z[j], 64};
        }
        pr("ctl_norm", ctl_norm_tiles_3(d.q, nm, E, n, 1e-6f, false));
        xd_src = nullptr;
        pr("w:loop_down3", dense_t_3(d.q, dm, n, DTune{4, 2, false}));
        if ((reinterpret_cast<uintptr_t>(sc.z[0]) % ctl64w::X_ALIGN) == 0 &&
            (reinterpret_cast<uintptr_t>(sc.z[1]) % ctl64w::X_ALIGN) == 0 &&
            (reinterpret_cast<uintptr_t>(sc.z[2]) % ctl64w::X_ALIGN) == 0 &&
            ctl64w_pair_ok(l.loop_gain[0], l.loop_forget[0]) &&
            ctl64w_pair_ok(l.loop_gain[1], l.loop_forget[1]) &&
            ctl64w_pair_ok(l.loop_gain[2], l.loop_forget[2])) {
            ctl64w::JobsT<CtlOp> jb{};
            jb.nm = 3;
            jb.nt = n;
            jb.wg = ctl64w::WG_DEFAULT;
            const size_t zn = (size_t)n * 64;
            for (int j = 0; j < 3; ++j)
                jb.m[j] = make_ctl64w_mod(l.loop_gain[j], l.loop_forget[j], sc.z[j], zn,
                                          in[j], mg[j], out[j], n, E, 64);
            pr("ctl_out", ctl64w::launch_pack16_t1(d.q, ctl64w::Plan<CtlOp>::make(jb)));
        } else if (gf_f32h) {
            std::array<CtlOut3Module<uint16_t>, 3> om{};
            for (int j = 0; j < 3; ++j)
                om[j] = CtlOut3Module<uint16_t>{(const uint16_t *)l.loop_gain[j].p, (const uint16_t *)l.loop_forget[j].p,
                                                sc.z[j], CtlOp{in[j], mg[j], out[j], E}};
            pr("ctl_out", ctl_out_3<0, uint16_t>(d.q, om, E, n));
        } else {
            std::array<CtlOut3Module<float>, 3> om{};
            for (int j = 0; j < 3; ++j)
                om[j] = CtlOut3Module<float>{(const float *)l.loop_gain[j].p, (const float *)l.loop_forget[j].p,
                                             sc.z[j], CtlOp{in[j], mg[j], out[j], E}};
            pr("ctl_out", ctl_out_3<0, float>(d.q, om, E, n));
        }
        return true;
    }
#endif
    // control() of modules mods[0..nm) (nm <= 3) for n_tok <= SB_MAX tokens in three launches (norms, down products,
    // gain|forget outputs into out[j]); false (nothing launched) when a weight's format has no multi kernel. Each
    // (token, row) sum is the one-token kernels' (gemv1_rows / gemvM_rows, CtlRows), so the values are control()'s.
    bool control_multi(int nm, const int *mods, const float *const *in, const float *const *mg, float *const *out, const Layer &l) {
        const HParams &h = m.hp;
        const int E = h.n_embd, n = n_tok, R = h.gate_rank;
        if (nm < 1 || nm > 3 || n < 1 || n > SB_MAX) return false;
        CtlJobs cj;
        for (int j = 0; j < nm; ++j) {
            const int k = mods[j];
            // (ctl_join_ok: the modules' gain|forget pairs in one weight kind, FP32 or certified halfwords)
            if (!multi_ok(l.loop_down[k].view()) || !ctl_join_ok(cj, l.loop_gain[k].view(), l.loop_forget[k].view())) return false;
            ctl_add(cj, l.loop_gain[k].view(), l.loop_forget[k].view(), ctl_z3 + (size_t)j * SB_MAX * R, CtlOp{in[j], mg[j], out[j], E});
            cj.j[j].ldx = R;
        }
        cj.nt = n;
        if (n > 1 && !ctl_rows_ok(cj)) return false; // (ctl_multi takes one token)
        size_t ld3_cap[3] = {0, 0, 0};
        if (n == 1 && nm == 3 && ctl_down_fused_on && E == cdf::E && R == cdf::ROWS && ctl_z3 &&
            cdf_down_ok(l.loop_down[mods[0]], ld3_cap[0]) && cdf_down_ok(l.loop_down[mods[1]], ld3_cap[1]) &&
            cdf_down_ok(l.loop_down[mods[2]], ld3_cap[2]) &&
            in[0] && in[1] && in[2] && mg[0] && mg[1] && mg[2]) {
            std::array<cdf::ModuleInput, 3> mis{};
            for (int j = 0; j < 3; ++j) {
                const W &ld = l.loop_down[mods[j]];
                mis[j] = cdf::from_wview(ld.view(), in[j], (size_t)E, mg[j], (size_t)E, ld3_cap[j],
                                         ctl_z3 + (size_t)j * SB_MAX * R, (size_t)R);
            }
            const auto plan = cdf::Plan<3>::make(mis, 8, 1e-6f);
            pr("ctl_down_fused3", cdf::launch_rwg<8, 3>(d.q, plan));
        } else if (n >= cdfm::M_MIN && n <= cdfm::M_MAX && (nm == 1 || nm == 3) && ctl_down_m_on &&
                   E == cdfm::E && R == cdfm::ROWS && ctl_z3 &&
                   [&] {
                       for (int j = 0; j < nm; ++j)
                           if (!in[j] || !mg[j] || !cdf_down_ok(l.loop_down[mods[j]], ld3_cap[j])) return false;
                       return true;
                   }()) {
            const size_t ab_f = (size_t)n * (size_t)E;
            const size_t z_f = (size_t)SB_MAX * (size_t)R;
            if (nm == 3) {
#ifndef INK_WIDE_MULTI
                if (ctl_down_direct_on && n >= 5 && n <= cdfd::M_MAX && E == cdfd::E && R == cdfd::ROWS) {
                    std::array<cdfd::ModuleInput, 3> mis{};
                    for (int j = 0; j < 3; ++j) {
                        const W &ld = l.loop_down[mods[j]];
                        mis[j] = cdfd::from_wview(ld.view(), in[j], ab_f, mg[j], ab_f, ld3_cap[j],
                                                  ctl_z3 + (size_t)j * SB_MAX * R, z_f, R);
                    }
                    const auto plan = cdfd::DirectMPlan<3>::make(mis, n, 16, 1e-6f);
                    pr("ctl_down_fused3", cdfd::launch_direct_m<16, 3>(d.q, plan));
                } else
#endif
                {
                    std::array<cdfm::ModuleInput, 3> mis{};
                    for (int j = 0; j < 3; ++j) {
                        const W &ld = l.loop_down[mods[j]];
                        mis[j] = cdfm::from_wview(ld.view(), in[j], ab_f, mg[j], ab_f, ld3_cap[j],
                                                  ctl_z3 + (size_t)j * SB_MAX * R, z_f, R);
                    }
                    const auto plan = cdfm::Plan<3>::make(mis, n, 8, cdfm::Arm::TOK1, 1e-6f);
                    pr("ctl_down_fused3", cdfm::launch_cfg<8, 3, cdfm::Arm::TOK1>(d.q, plan));
                }
            } else {
                const W &ld = l.loop_down[mods[0]];
                const cdfm::ModuleInput mi = cdfm::from_wview(ld.view(), in[0], ab_f, mg[0], ab_f, ld3_cap[0],
                                                              ctl_z3, z_f, R);
                const auto plan = cdfm::Plan<1>::make({mi}, n, 4, cdfm::Arm::TOK1, 1e-6f);
                pr("ctl_down_fused1", cdfm::launch_cfg<4, 1, cdfm::Arm::TOK1>(d.q, plan));
            }
        } else {
            fz::NormJob jobs[6];
            for (int j = 0; j < nm; ++j) {
                jobs[2 * j] = {in[j], ctl_h3 + (size_t)j * SB_MAX * 2 * E, nullptr, E, 2 * E};
                jobs[2 * j + 1] = {mg[j], ctl_h3 + (size_t)j * SB_MAX * 2 * E + E, nullptr, E, 2 * E};
            }
            pr("ctl_norm", fz::rms_norm_multi(d.q, jobs, 2 * nm, E, n, 1e-6f));
            MultiJobs mj; // (gemv_split is slower for these three: multi.hpp split_ok)
            for (int j = 0; j < nm; ++j)
                multi_add(mj, l.loop_down[mods[j]].view(), ctl_h3 + (size_t)j * SB_MAX * 2 * E, ctl_z3 + (size_t)j * SB_MAX * R, 1, 2 * E, R);
            pr(nm == 3 ? "w:loop_down3" : "w:loop_down1", n == 1 ? gemv_multi(d.q, mj, 2) : gemv_multi_m(d.q, mj, n, false, 2));
        }
        bool use_ctl64 = ctl64_pack_on && E == ctl64::ROWS && R == ctl64::COLS && cj.nt <= ctl64::MAX_TOK && ctl_rows_ok(cj);
        for (int j = 0; j < nm && use_ctl64; ++j)
            use_ctl64 = ctl64_pair_ok(l.loop_gain[mods[j]], l.loop_forget[mods[j]]);
        pr("ctl_out", use_ctl64 ? ctl64::ctl_rows64(d.q, cj, ctl64::CTL64_PACK16)
                                : (n > 1 || ctl_rows_ok(cj) ? ctl_rows(d.q, cj) : ctl_multi(d.q, cj, 2)));
        return true;
    }

    int n_tok = 0;

    // one step of ntok <= T tokens at positions n_past..; logits for the last token (or all, if all_logits)
    void step(const int32_t *tok, int ntok) {
        wsam_reset_ready();
#ifndef INK_WIDE_MULTI
        if (tp2_slice_rank >= 0 && (tp2_rank < 0 || !tp2))
            throw std::runtime_error("Engine: sliced TP engine cannot run before tp2_attach()");
        if (tp2_rank == 0 && tp2 && tp2_world >= 2) {
            for (int r = 1; r < tp2_world; ++r) {
                if (tp2_peers[r]->n_past != n_past || tp2_peers[r]->cpar != cpar)
                    throw std::runtime_error("tp: peer engine state diverged before step");
                if (all_logits && (ntok > tp2_lg_rows || ntok > tp2_peers[r]->tp2_lg_rows))
                    throw std::runtime_error("tp: all_logits ntok exceeds allocated lg rows");
            }
            const int32_t *tptr = tok;
            if (!tptr) {
                if (ntok != 1 || last_tok < 0) throw std::runtime_error("engine: step(nullptr) needs next_token() first");
                tptr = &last_tok;
            }
            const bool obs = (feat != nullptr) || bool(on_drafter_step) || bool(on_step) || dump.on();
            const bool dout = dump.want("result_output");
            for (int r = 1; r < tp2_world; ++r) {
                Engine *p = tp2_peers[r];
                p->all_logits = all_logits;
                p->host_logits = host_logits;
                p->keep_states = keep_states;
                p->samp = samp;
                p->tp2_full_logits = tp2_full_logits;
                p->tp2_peer_obs = obs;
                p->tp2_peer_dump_out = dout;
            }
            tp2->bar.reset();
            tp2->worker.run_all(tp2_world, [&](int r) { tp2_peers[r]->step_local(tptr, ntok); });
            if (tp2_greedy_ready) tp2->merge_greedy(n_logit_rows);
            return;
        }
#endif
        step_local(tok, ntok);
    }

    // ---- Mega-Win #61 Outlined Dispatch Helpers ([[gnu::noinline]] to keep step_local L1I footprint lean) ----
#ifdef INK_WIDE_MULTI
    mpnp::Consumer make_mpnp_consumer_for(const Layer &l, bool swa, int ntok, int E, bool xdense,
                                          const float *in0, const float *in1, const float *in2) const {
        mpnp::Consumer kc{};
        const W *ws[8] = {&l.wq, &l.wk, &l.wv, swa ? nullptr : &l.k_conv_proj, swa ? nullptr : &l.v_conv_proj, &l.rel, &l.sink, &l.wgate};
        float *ys[8] = {Q, Kr, Vr, dynK, dynV, R, sinks, gate};
        for (int k = 0; k < 8; ++k) {
            kc.present[k] = ws[k] && *ws[k];
            kc.xe[k] = kc.present[k] && wide_fits(*ws[k], ys[k]) && (int)ws[k]->t->ne[0] == E;
        }
        kc.in[0] = in0; kc.in[1] = in1; kc.in[2] = in2;
        kc.launch = xdense && multi_proj && wide_cfg.wide_dense == 2 &&
                    wide_dense_at(ntok, ntok) && multi::wide_pe_fits(ntok, E, XE_COLS);
        kc.other_reader = dump.on();
        kc.pe_base = xdPw;
        kc.pe_cap = xdPw_u16;
        kc.slot_stride = xw_slot();
        return kc;
    }

    [[gnu::noinline]] bool try_run_wide_mix_pe(const Layer &l, int ip, bool swa, int nq, int ntok, int E, int mk, bool xdense,
                                               const std::vector<const float *> &blocks, const float *cur, float *const inp[3]) {
        const HParams &h = m.hp;
        const int nb = (int)blocks.size();
        mpnp::MixDesc md{};
        md.ns = nb + 1;
        const size_t row_cap = (size_t)ntok * (size_t)E;
        for (int s = 0; s < nb; ++s) {
            md.st[s] = blocks[nb - 1 - s];
            md.st_cap[s] = row_cap;
            md.slot[s] = slot_of(md.st[s]);
            if (md.slot[s] < 0) return false;
        }
        md.st[nb] = cur;
        md.st_cap[nb] = row_cap;
        md.ld = (size_t)E;
        md.t0 = 0; md.m = ntok; md.mp = mpnp::pe_mp_wide(ntok); md.cols = E;
        md.query = f32(l.attn_res_query);
        md.q_cap = aip_attn_q_floats[ip];
        md.nq = nq; md.qi0 = qi_attn[ip];
        md.tinv = tab_inv; md.tsc = tab_sc; md.T = T; md.NQA = mix_nqa; md.slot_cap = (int)lbuf.size();
        md.mk_slot = mk;
        md.qall = mix_qall; md.qall_cap = mix_qall_host.size();
        md.qall_host = mix_qall_host.data(); md.qall_ext = mix_qall_ext.data();
        if (swa) {
            md.w[0] = f32(l.attn_norm); md.w_cap[0] = aip_attn_norm_floats[ip];
            md.y[0] = inp[0]; md.y_cap[0] = row_cap;
        } else {
            md.w[0] = f32(l.q_inp_norm); md.w_cap[0] = aip_q_norm_floats[ip];
            md.w[1] = f32(l.k_inp_norm); md.w_cap[1] = aip_k_norm_floats[ip];
            md.w[2] = f32(l.v_inp_norm); md.w_cap[2] = aip_v_norm_floats[ip];
            for (int j = 0; j < 3; ++j) { md.y[j] = inp[j]; md.y_cap[j] = row_cap; }
        }
        md.eps = h.eps;
        md.nW = 0;
        const mpnp::Consumer kc = make_mpnp_consumer_for(l, swa, ntok, E, xdense, inp[0], inp[swa ? 0 : 1], inp[swa ? 0 : 2]);
        const mpnp::MixPlan mp = mpnp::plan_mix(md, kc);
        if (mp.route() != mpnp::ROUTE_PE) return false;
        pr("mix_norm_pe_w", mpnp::launch_mix_pe(d.q, mp));
        return true;
    }

    [[gnu::noinline]] bool try_run_wide_rms_pe(const Layer &l, bool swa, int ntok, int E, bool xdense, int nj,
                                               const float *const *in_ptrs, float *const *out_ptrs,
                                               const float *const *w_ptrs, const size_t *w_caps) {
        const size_t row_cap = (size_t)ntok * (size_t)E;
        mpnp::NormDesc nd{};
        nd.nj = nj; nd.m = ntok; nd.mp = mpnp::pe_mp_wide(ntok); nd.cols = E; nd.eps = m.hp.eps;
        for (int j = 0; j < nj; ++j)
            nd.j[j] = {in_ptrs[j], (size_t)E, row_cap, w_ptrs[j], w_caps[j], out_ptrs[j], (size_t)E, row_cap, nullptr, 0};
        const mpnp::Consumer kc = (nj == 1)
            ? make_mpnp_consumer_for(l, swa, ntok, E, xdense, out_ptrs[0], out_ptrs[0], out_ptrs[0])
            : make_mpnp_consumer_for(l, swa, ntok, E, xdense, out_ptrs[0], out_ptrs[1], out_ptrs[2]);
        const mpnp::NormPlan np = mpnp::plan_norm(nd, kc);
        if (np.route() != mpnp::ROUTE_PE) return false;
        pr("rms_norm_pe_w", mpnp::launch_rms_pe(d.q, np));
        return true;
    }

    [[gnu::noinline]] bool try_run_wide_fused_attn(const Layer &l, int il, int ip, int ntok, int nh, int nkvh, int hd,
                                                   int lq0, float kscale, float *ob, bool &wide_b2_pe_ready) {
        const HParams &h = m.hp;
        const fz::SeqRow *mr_host_il = mrow_host.data() + (size_t)il * (size_t)ntok;
        int max_nk = 0;
        for (int t = 0; t < ntok; ++t) {
            const int p = mr_host_il[t].pos;
            if (p < 0) return false;
            const int lo = std::max(0, p - h.n_swa + 1);
            const int nk = p - lo + 1;
            if (nk > max_nk) max_nk = nk;
        }
        const int wgt = awns::select_wgt(max_nk);
        if (max_nk < 1 || (wgt == 512 && ntok < 16)) return false;
        const bool is_r9 = ring9[il] != 0;
        const bool want_b2_pe =
            !dump.on() && lq0 == 0 && !xe_keep &&
            wide_dense_at(ntok, ntok) && multi::wide_pe_fits(ntok, nh * hd, XE_COLS) &&
            xdPw != nullptr && xdPw_u16 >= (size_t)4 * xw_slot() &&
            is_xe(l.wo.kind) && wide_fits(l.wo, ob) && (int)l.wo.t->ne[0] == nh * hd;
        awns::FusedInput fi{};
        fi.ntok = ntok; fi.nh = nh; fi.nkvh = nkvh; fi.hd = hd;
        fi.nr = h.n_rel; fi.ext = h.rel_extent; fi.win = h.n_swa;
        fi.k_cap_pos = is_r9 ? swa9::RING : (kmask[il] == std::numeric_limits<int>::max() ? cap : kvl[il]);
        fi.vld = kvl[il]; fi.km = is_r9 ? 0 : kmask[il];
        fi.is_ring9 = is_r9; fi.skip = win_skip_sg;
        fi.scale = kscale; fi.qk_clip = h.qk_clip; fi.rel_clip_thr = h.rel_clip;
        fi.eps = h.eps; fi.kv_scale = fz::conv_scale(false);
        fi.Q = Q; fi.q_clip = f32(l.q_clip);
        fi.Kr = Kr; fi.Vr = Vr;
        fi.k_conv = f32(l.k_conv); fi.v_conv = f32(l.v_conv);
        fi.R = R; fi.rel_clip = f32(l.rel_clip); fi.rel_bias = f32(l.rel_bias);
        fi.sink = sinks; fi.gate = gate;
        if (want_b2_pe) {
            fi.out = nullptr; fi.out_floats = 0;
            fi.pe_out = xdPw + (size_t)3 * xw_slot();
            fi.pe_u16_cap = xw_slot();
            fi.pe_mp = awns::wide_pe_mp(ntok);
        } else {
            fi.out = att; fi.out_floats = att_floats;
            fi.pe_out = nullptr; fi.pe_u16_cap = 0; fi.pe_mp = 0;
        }
        fi.mr = mrow_dev + (size_t)il * (size_t)ntok;
        fi.mr_host = mr_host_il; fi.mr_count = (size_t)ntok;
        fi.q_floats = q_floats; fi.q_clip_floats = awp_q_clip_f[ip];
        fi.kr_floats = xe_y_bytes[1] / sizeof(float);
        fi.vr_floats = xe_y_bytes[2] / sizeof(float);
        fi.k_conv_floats = awp_k_conv_f[ip]; fi.v_conv_floats = awp_v_conv_f[ip];
        fi.r_floats = xe_y_bytes[5] / sizeof(float);
        fi.rel_clip_floats = awp_rel_clip_f[ip]; fi.rel_bias_floats = awp_rel_bias_f[ip];
        fi.sink_floats = sinks_floats; fi.gate_floats = gate_floats;
        fi.st_slot_floats = conv_slot_floats;
        fi.k_slot_halves = swa_k_halves[il]; fi.v_slot_halves = swa_v_halves[il];
        auto try_fused = [&]<int WGT, bool FPE>() -> bool {
            std::optional<awns::FusedPlan<WGT, FPE>> plan;
            try { plan.emplace(awns::FusedPlan<WGT, FPE>::make(fi)); } catch (const std::exception &) { return false; }
            if constexpr (WGT == 128) {
                if (wide_attn_pf_on && ntok <= 24)
                    pr("attn_prep_win_w", awns::launch_fused<WGT, FPE, true>(d.q, *plan));
                else
                    pr("attn_prep_win_w", awns::launch_fused<WGT, FPE, false>(d.q, *plan));
            } else if constexpr (WGT == 256) {
                if (wide_attn_pf_on && ntok <= 32)
                    pr("attn_prep_win_w", awns::launch_fused<WGT, FPE, true>(d.q, *plan));
                else
                    pr("attn_prep_win_w", awns::launch_fused<WGT, FPE, false>(d.q, *plan));
            } else {
                pr("attn_prep_win_w", awns::launch_fused<WGT, FPE, false>(d.q, *plan));
            }
            return true;
        };
        bool done = false;
        if (want_b2_pe) {
            if (wgt == 128) done = try_fused.template operator()<128, true>();
            else if (wgt == 256) done = try_fused.template operator()<256, true>();
            else if (wgt == 512) done = try_fused.template operator()<512, true>();
            else done = try_fused.template operator()<1024, true>();
            wide_b2_pe_ready = done;
        } else {
            if (wgt == 128) done = try_fused.template operator()<128, false>();
            else if (wgt == 256) done = try_fused.template operator()<256, false>();
            else if (wgt == 512) done = try_fused.template operator()<512, false>();
            else done = try_fused.template operator()<1024, false>();
        }
        return done;
    }

    // Win #62B-2a (INK_WIDE_XQ_DIRECT=1): direct-B BF16-DPAS Wide L20-23 XQ MoE gate|up + down
    [[gnu::noinline]] bool try_run_wide_xq_direct(const char *lab_gu, const char *lab_dn,
                                                  int fg, int fd, const uint8_t *gp, size_t gs,
                                                  const uint8_t *dp, size_t ds, int E, int nff,
                                                  const MoeGroups &grp, int ch, int prs, const xm::ActOp &aop) {
        if (!wide_xq_direct_on) return false;
        if (!(fg == xq::F_Q5_K || fg == xq::F_Q4_K || fg == xq::F_IQ4_XS)) return false;
        if (!(fd == xq::F_Q5_0 || fd == xq::F_IQ4_NL)) return false;
        if (E <= 0 || (E % 256) != 0 || nff <= 0 || (nff % 64) != 0 || ((E / 16) % 4) != 0) return false;
        if (!xqwd::a4_ok(wide_xq.P, wide_xq.pp, E) || !xqwd::a4_ok(wide_xq.Hp, wide_xq.hpp, nff)) return false;
        const int nu = m.hp.n_used;
        pr(lab_gu, xqwd::small_q_wide_direct<0>(d.q, fg, gp, gs, E, nff, 2 * nff, grp, wide_xq.p, ch, prs,
                                                wide_xq.P, wide_xq.pp, xqX, nu, aop, wide_xq.Hp, wide_xq.hpp, nullptr, 0));
        pr(lab_dn, xqwd::small_q_wide_direct<1>(d.q, fd, dp, ds, nff, nff, E, grp, wide_xq.p, ch, prs,
                                                wide_xq.Hp, wide_xq.hpp, nullptr, nu, aop, nullptr, 0, yk, E));
        return true;
    }

    [[gnu::noinline]] bool try_run_wide_short_attn(int il, int ntok, int nh, int nkvh, int hd, int win,
                                                   float kscale, const fz::SeqRow *mr) {
        const HParams &h = m.hp;
        const bool is_r9 = ring9[il] != 0;
        const fz::SeqRow *mr_host_il = mrow_host.data() + (size_t)il * (size_t)ntok;
        int max_nk = 0;
        for (int t = 0; t < ntok; ++t) {
            const int p = mr_host_il[t].pos;
            if (p < 0) return false;
            const int lo = std::max(0, p - win + 1);
            const int nk = p - lo + 1;
            if (nk > max_nk) max_nk = nk;
        }
        if (max_nk < 1 || max_nk > 256) return false;
        awns::Input in{};
        in.Q = Q; in.tab = tab; in.sink = sinks; in.gate = gate; in.out = att;
        in.mr = mr; in.mr_host = mr_host_il; in.mr_count = (size_t)ntok;
        in.vld = kvl[il]; in.ntok = ntok; in.nh = nh; in.nkvh = nkvh; in.hd = hd;
        in.ext = h.rel_extent; in.win = win; in.scale = kscale;
        in.km = is_r9 ? 0 : kmask[il]; in.is_ring9 = is_r9; in.skip = win_skip_sg;
        in.q_floats = q_floats; in.tab_floats = tab_floats; in.sink_floats = sinks_floats;
        in.gate_floats = gate_floats; in.out_floats = att_floats;
        in.k_slot_halves = swa_k_halves[il]; in.v_slot_halves = swa_v_halves[il];
        in.st_slot_floats = conv_slot_floats;
        if (max_nk <= 128) {
            std::optional<awns::ShortPlan<128>> plan;
            try { plan.emplace(awns::ShortPlan<128>::make(in)); } catch (const std::exception &) { plan.reset(); }
            if (plan.has_value()) { pr("attn_win", awns::launch_short<128>(d.q, *plan)); return true; }
        } else {
            std::optional<awns::ShortPlan<256>> plan;
            try { plan.emplace(awns::ShortPlan<256>::make(in)); } catch (const std::exception &) { plan.reset(); }
            if (plan.has_value()) { pr("attn_win", awns::launch_short<256>(d.q, *plan)); return true; }
        }
        return false;
    }
#else
    [[gnu::noinline]] bool try_run_nvgu_m1_k9(int ip, int E, int nff, int tl, const MoeGroups &gg, size_t gcap_m1,
                                              const xm::ActOp &aop, size_t gu_esc_cap, int hp_rows) {
        std::optional<nvgu_m1::Plan> k9_plan;
        try {
            nvgu_m1::Spec sp{};
            sp.cert = nvsp_view_gu[ip];
            sp.cols = E; sp.nff = nff; sp.tiles = tl;
            sp.g = {gg.ntiles, gg.tile_exp, gg.tile_s0, gg.tile_n, gcap_m1};
            sp.P = xP; sp.pp = (size_t)E; sp.p_cap = xP_u16; sp.p_rows = 1; sp.one = true;
            sp.escale = aop.escale; sp.escale_cap = aop.escale ? gu_esc_cap : 0u;
            sp.beta = aop.beta; sp.lb = aop.lb;
            sp.Hp = xHp; sp.hpp = xhpp; sp.hp_cap = xHp_u16; sp.hp_rows = hp_rows;
            k9_plan.emplace(nvgu_m1::Plan::make(sp, nvgu_m1::Arm::K9_9SG));
        } catch (const std::invalid_argument &) {
            return false;
        }
        pr("moe_gate_up", nvgu_m1::launch_arm<nvgu_m1::Arm::K9_9SG>(d.q, *k9_plan));
        return true;
    }

    [[gnu::noinline]] void launch_nvgu_m24_small(const nvsp::Small3SlmGuPlan &gu_slm_plan) {
        pr("moe_gate_up", nvgu_m24::launch_arm<nvgu_m24::Arm::K9_9SG_M24>(d.q, gu_slm_plan));
    }
#endif

    [[gnu::noinline]] bool try_run_mcd_attn_m1(const Layer &l, int ip, bool swa, int nq, int E,
                                               const std::vector<const float *> &blocks, const float *cur,
                                               const float *const mg[4], float *const msg[4], const float *in_out[3]) {
        const HParams &h = m.hp;
        const int nb = (int)blocks.size();
        const int R = h.gate_rank;
        size_t ld_cap[3] = {0, 0, 0};
        CtlJobs cj;
        const float *minp[3] = {mixb, mixb + (swa ? 0 : E), mixb + (swa ? 0 : 2 * E)};
        for (int j = 0; j < 3; ++j) {
            if (!cdf_down_ok(l.loop_down[j], ld_cap[j]) ||
                !ctl_join_ok(cj, l.loop_gain[j].view(), l.loop_forget[j].view()))
                return false;
            ctl_add(cj, l.loop_gain[j].view(), l.loop_forget[j].view(),
                    ctl_z3 + (size_t)j * SB_MAX * R, CtlOp{minp[j], mg[j], msg[j], E});
            cj.j[j].ldx = R;
        }
        cj.nt = 1;
        if (!ctl_rows_ok(cj)) return false;
        mcd::PlanInput<3> pi{};
        pi.ns = nb + 1;
        const size_t st_cap = (size_t)T * (size_t)E;
        for (int s = 0; s < nb; ++s) {
            pi.st[(size_t)s] = blocks[nb - 1 - s];
            pi.st_floats[(size_t)s] = st_cap;
            pi.slot[(size_t)s] = slot_of(pi.st[(size_t)s]);
            if (pi.slot[(size_t)s] < 0) return false;
        }
        pi.st[(size_t)nb] = cur;
        pi.st_floats[(size_t)nb] = st_cap;
        pi.ld = (size_t)E;
        pi.query = f32(l.attn_res_query);
        pi.query_floats = aip_attn_q_floats[ip];
        pi.nq = nq;
        pi.tinv = tab_inv;
        pi.tinv_floats = lbuf.size() * (size_t)T;
        pi.tsc = tab_sc;
        pi.tsc_floats = lbuf.size() * (size_t)T * (size_t)mix_nqa;
        pi.T = T; pi.NQA = mix_nqa; pi.qi0 = qi_attn[ip]; pi.t0 = 0;
        pi.ntok = 1; pi.slot_cap = (int)lbuf.size(); pi.mk_slot = -1;
        pi.out = mixb; pi.out_floats = mixb_floats;
        pi.eps = 1e-6f;
        for (int j = 0; j < 3; ++j) {
            const W &ld = l.loop_down[j];
            pi.mods[(size_t)j] = mcd::ModuleInput{
                mg[j], ld.p, ctl_z3 + (size_t)j * SB_MAX * R,
                ld.rb, (int)ld.t->rows(), (int)ld.t->ne[0], ld.kind, ld.t->type,
                R, (size_t)E, ld_cap[j], (size_t)SB_MAX * (size_t)R};
        }
        if (pend.nwg > 0) {
            pi.warm.nW = pend.nwg;
            pi.warm.k = pend.s.k;
            pi.warm.sink = pend.sink ? pend.sink : warm_sink;
            for (int r = 0; r < pend.s.k && r < mcd::WARM_MAX; ++r) {
                pi.warm.p[(size_t)r] = pend.s.p[r];
                pi.warm.n[(size_t)r] = pend.s.n[r];
            }
        }
        std::optional<mcd::Plan<3>> mplan;
        try { mplan.emplace(mcd::Plan<3>::make(pi)); } catch (const std::invalid_argument &) { return false; }
        auto launch_m1_attn = [&]() {
            switch (mplan->ns()) {
            case 2: return mcd::launch_split_ns<2, 8, 3>(d.q, *mplan);
            case 3: return mcd::launch_split_ns<3, 8, 3>(d.q, *mplan);
            case 4: return mcd::launch_split_ns<4, 8, 3>(d.q, *mplan);
            default: return mcd::launch_split_ns<5, 8, 3>(d.q, *mplan);
            }
        };
        pr("mix_ctl_down3", launch_m1_attn());
        pend = {};
        bool use_ctl64 = ctl64_pack_on && E == ctl64::ROWS && R == ctl64::COLS && ctl_rows_ok(cj);
        for (int j = 0; j < 3 && use_ctl64; ++j)
            use_ctl64 = ctl64_pair_ok(l.loop_gain[j], l.loop_forget[j]);
        pr("ctl_out", use_ctl64 ? ctl64::ctl_rows64(d.q, cj, ctl64::CTL64_PACK16) : ctl_rows(d.q, cj));
        for (int j = 0; j < 3; ++j) in_out[j] = msg[j];
        return true;
    }

    [[gnu::noinline]] bool try_run_mcd_ffn(const Layer &l, int ip, int ntok, int an, int E,
                                           const std::vector<const float *> &blocks, const float *fi,
                                           const float *mg3, float *fxl1, float *fyl, uint16_t *xp1) {
        const HParams &h = m.hp;
        const int nb = (int)blocks.size();
        const int R = h.gate_rank;
        const W &ld = l.loop_down[3], &ga = l.loop_gain[3], &fo = l.loop_forget[3];
        size_t ld_cap_bytes = 0;
#ifdef INK_WIDE_MULTI
        const size_t cur_fx_floats = fx_floats;
#else
        const size_t cur_fx_floats = nonwide_fx_floats;
#endif
        const size_t ab_f = (size_t)ntok * (size_t)E;
        if (cur_fx_floats < ab_f || !cdf_down_ok(ld, ld_cap_bytes)) return false;

        auto build_ffn_mcd_plan = [&](float *z_dst, size_t z_cap) -> std::optional<mcd::Plan<1>> {
            mcd::PlanInput<1> pi{};
            pi.ns = nb + 1;
            const size_t st_cap = (size_t)T * (size_t)E;
            for (int s = 0; s < nb; ++s) {
                pi.st[(size_t)s] = blocks[nb - 1 - s];
                pi.st_floats[(size_t)s] = st_cap;
                pi.slot[(size_t)s] = slot_of(pi.st[(size_t)s]);
                if (pi.slot[(size_t)s] < 0) return std::nullopt;
            }
            pi.st[(size_t)nb] = fi;
            pi.st_floats[(size_t)nb] = act_e_bytes / sizeof(float);
            pi.ld = (size_t)E;
            pi.query = f32(l.ffn_res_query);
            pi.query_floats = ffn_q_floats[ip];
            pi.nq = 1;
            pi.tinv = tab_inv;
            pi.tinv_floats = lbuf.size() * (size_t)T;
            pi.tsc = tab_sc;
            pi.tsc_floats = lbuf.size() * (size_t)T * (size_t)mix_nqa;
            pi.T = T; pi.NQA = mix_nqa; pi.qi0 = qi_ffn[ip]; pi.t0 = 0;
            pi.ntok = ntok; pi.slot_cap = (int)lbuf.size(); pi.mk_slot = -1;
            pi.out = fx; pi.out_floats = cur_fx_floats;
            pi.eps = 1e-6f;
            pi.mods[0] = mcd::ModuleInput{
                mg3, ld.p, z_dst, ld.rb, (int)ld.t->rows(), (int)ld.t->ne[0], ld.kind, ld.t->type,
                R, ab_f, ld_cap_bytes, z_cap};
            try { return mcd::Plan<1>::make(pi); } catch (const std::invalid_argument &) { return std::nullopt; }
        };
#ifdef INK_WIDE_MULTI
        if (ntok >= 9 && ntok <= mcd::NTOK_MAX && wide_cfg.ctl_wide_fused && ctl_z) {
            const size_t z_f = (size_t)T * (size_t)R;
            auto mplan = build_ffn_mcd_plan(ctl_z, z_f);
            auto launch_d16 = [&](const mcd::Plan<1> &pl) {
                switch (pl.ns()) {
                case 2: return mcd::launch_direct16_ns<2, 1>(d.q, pl);
                case 3: return mcd::launch_direct16_ns<3, 1>(d.q, pl);
                case 4: return mcd::launch_direct16_ns<4, 1>(d.q, pl);
                default: return mcd::launch_direct16_ns<5, 1>(d.q, pl);
                }
            };
            if (mplan.has_value()) {
                if (ctl_out_norm_on && !fyl && !xp1 && !fxl1 &&
                    ntok >= 16 && ntok <= ctlnorm::MAX_TOK &&
                    E == ctlnorm::ROWS && R == ctlnorm::COLS &&
                    ga && fo && ga.p && fo.p &&
                    (reinterpret_cast<uintptr_t>(ga.p) % ctlnorm::W_ALIGN) == 0 &&
                    (reinterpret_cast<uintptr_t>(fo.p) % ctlnorm::W_ALIGN) == 0 &&
                    ctl64_pairs.count({ga.p, fo.p}) != 0 &&
                    f32(l.ffn_norm) != nullptr && ffn_norm_floats[ip] >= (size_t)E) {
                    std::optional<ctlnorm::PlanFfn> ffn_plan;
                    try {
                        ctlnorm::FfnSpec fs{};
                        fs.g = ga.p; fs.g_bytes = ctlnorm::F32_BYTES;
                        fs.f = fo.p; fs.f_bytes = ctlnorm::F32_BYTES;
                        fs.x = ctl_z; fs.ldx = R; fs.x_floats = z_f;
                        fs.cur = fx; fs.cur_floats = fx_floats;
                        fs.msg = mg3; fs.msg_floats = ab_f;
                        fs.w = f32(l.ffn_norm); fs.w_floats = ffn_norm_floats[ip];
                        fs.y = fx; fs.ldy = E; fs.y_floats = fx_floats;
                        fs.packed_verified = true;
                        fs.nt = ntok;
                        fs.eps = h.eps;
                        ffn_plan.emplace(ctlnorm::PlanFfn::make(fs));
                    } catch (const std::invalid_argument &) {
                        ffn_plan.reset();
                    }
                    if (ffn_plan.has_value()) {
                        pr("mix_ctl_down1_w", launch_d16(*mplan));
                        pr("ctl_out_norm_ffn", ctlnorm::launch_ffn_tok1<3>(d.q, *ffn_plan));
                        return true;
                    }
                }
                if (ntok <= ctl64w::MAX_TOK && E == ctl64w::ROWS && R == ctl64w::COLS &&
                    ctl_y && (reinterpret_cast<uintptr_t>(ctl_z) % ctl64w::X_ALIGN) == 0 &&
                    ga && fo && ga.t->type == fo.t->type && ga.rb == fo.rb && ga.kind == fo.kind &&
                    ctl64w_pair_ok(ga, fo)) {
                    std::optional<ctl64w::Plan<CtlOp>> c64_plan;
                    try {
                        ctl64w::JobsT<CtlOp> jb{};
                        jb.nm = 1; jb.nt = ntok; jb.wg = ctl64w::WG_DEFAULT;
                        jb.m[0] = make_ctl64w_mod(ga, fo, ctl_z, z_f, fx, mg3, ctl_y, ntok, E, R);
                        c64_plan.emplace(ctl64w::Plan<CtlOp>::make(jb));
                    } catch (const std::invalid_argument &) {
                        c64_plan.reset();
                    }
                    if (c64_plan.has_value()) {
                        pr("mix_ctl_down1_w", launch_d16(*mplan));
                        pr("ctl_out", ctl64w::launch_pack16_t1(d.q, *c64_plan));
                        pr("rms_norm", ops::rms_norm(d.q, ctl_y, fxl1 ? nullptr : fx, f32(l.ffn_norm), E, an, h.eps, -1, -1, fyl, xp1));
                        return true;
                    }
                }
            }
        }
#endif
        if (ntok == 1 && ctl_down_fused_on && ctl_batch && ctl_z && ctl_y &&
            ga && fo && ga.t->type == fo.t->type && ga.rb == fo.rb && ga.kind == fo.kind &&
            ctl_multi_ok(ga.view(), fo.view())) {
            CtlJobs cj;
            ctl_add(cj, ga.view(), fo.view(), ctl_z, CtlOp{fx, mg3, ctl_y, E});
            if (ctl_rows_ok(cj)) {
                auto mplan = build_ffn_mcd_plan(ctl_z, (size_t)T * (size_t)R);
                if (mplan.has_value()) {
                    auto launch_s2 = [&]() {
                        switch (mplan->ns()) {
                        case 2: return mcd::launch_split_ns<2, 2, 1>(d.q, *mplan);
                        case 3: return mcd::launch_split_ns<3, 2, 1>(d.q, *mplan);
                        case 4: return mcd::launch_split_ns<4, 2, 1>(d.q, *mplan);
                        default: return mcd::launch_split_ns<5, 2, 1>(d.q, *mplan);
                        }
                    };
                    pr("mix_ctl_down1", launch_s2());
                    if (ctl64_pack_on && ctl64_pair_ok(ga, fo) && E == ctl64::ROWS && R == ctl64::COLS)
                        pr("ctl_out", ctl64::ctl_rows64(d.q, cj, ctl64::CTL64_PACK16));
                    else
                        pr("ctl_out", ctl_rows(d.q, cj));
                    pr("rms_norm", ops::rms_norm(d.q, ctl_y, fxl1 ? nullptr : fx, f32(l.ffn_norm), E, an, h.eps, -1, -1, fyl, xp1));
                    return true;
                }
            }
        } else if (ntok >= 2 && ntok <= SB_MAX && ctl_down_m_on && ctl_batch && ctl_z3 && ctl_y &&
                   ga && fo && ga.t->type == fo.t->type && ga.rb == fo.rb && ga.kind == fo.kind) {
            CtlJobs cj;
            if (ctl_join_ok(cj, ga.view(), fo.view())) {
                ctl_add(cj, ga.view(), fo.view(), ctl_z3, CtlOp{fx, mg3, ctl_y, E});
                cj.j[0].ldx = R;
                cj.nt = ntok;
                if (ctl_rows_ok(cj)) {
                    auto mplan = build_ffn_mcd_plan(ctl_z3, (size_t)SB_MAX * (size_t)R);
                    if (mplan.has_value()) {
                        auto launch_s4 = [&]() {
                            switch (mplan->ns()) {
                            case 2: return mcd::launch_split_ns<2, 4, 1>(d.q, *mplan);
                            case 3: return mcd::launch_split_ns<3, 4, 1>(d.q, *mplan);
                            case 4: return mcd::launch_split_ns<4, 4, 1>(d.q, *mplan);
                            default: return mcd::launch_split_ns<5, 4, 1>(d.q, *mplan);
                            }
                        };
                        pr("mix_ctl_down1", launch_s4());
                        const bool use_ctl64 = ctl64_pack_on && E == ctl64::ROWS && R == ctl64::COLS &&
                                               cj.nt <= ctl64::MAX_TOK && ctl64_pair_ok(ga, fo);
                        pr("ctl_out", use_ctl64 ? ctl64::ctl_rows64(d.q, cj, ctl64::CTL64_PACK16) : ctl_rows(d.q, cj));
                        pr("rms_norm", ops::rms_norm(d.q, ctl_y, fxl1 ? nullptr : fx, f32(l.ffn_norm), E, an, h.eps, -1, -1, fyl, xp1));
                        return true;
                    }
                }
            }
        }
        return false;
    }

    void step_local(const int32_t *tok, int ntok) {
#ifndef INK_WIDE_MULTI
        if (tp2_slice_rank >= 0 && (tp2_rank < 0 || !tp2))
            throw std::runtime_error("Engine: half-weight TP2 engine cannot run before tp2_attach()");
        struct Tp2AbortGuard {
            tp2m::Bridge *br;
            Device &dev;
            bool active;
            int entered;
            Tp2AbortGuard(tp2m::Bridge *b, Device &dv, bool a) noexcept
                : br(b), dev(dv), active(a), entered(std::uncaught_exceptions()) {}
            ~Tp2AbortGuard() noexcept {
                if (active && std::uncaught_exceptions() > entered) {
                    if (br) br->bar.abort();
                    try { dev.q.wait(); } catch (...) {}
                }
            }
        } tp2_abort_guard(tp2, d, tp2_rank >= 0);
        if (tp2_rank >= 0) {
            tp2_greedy_ready = false;
            tp2_exch_idx = 0;
        }
#endif
        const HParams &h = m.hp;
        const int E = h.n_embd, hd = h.head_dim, nh = h.n_head, nkvh = h.n_head_kv, kd = nkvh * hd;
#ifdef INK_WIDE_MULTI
        // step_rows() has already validated its participants; slot 0 may be poisoned while healthy slot 1 decodes.
        const int pos0 = multi::split_step_position(mrows, mrows ? &mrow_host[0].pos : nullptr, ntok, n_past);
#else
        const int pos0 = n_past; // (rows of different sequences: their own positions, mrow_host)
#endif
        n_tok = ntok;
#ifdef INK_WIDE_MULTI
        if (prev && pull && seqs.size() > 1) sync_seq();
#endif
        // 64-bit end; the attention kernels form pos0 + ntok (+ 15 in attn_flash_dec's last key group) in int (Audit #52)
        if (!mrows && ((std::int64_t)pos0 + ntok > cap || (std::int64_t)pos0 + ntok > (std::int64_t)std::numeric_limits<int>::max() - APP47_FLASH_END_MARGIN))
            throw std::runtime_error("engine: context full");
        if (shard_S > 0 && !shard_copy && (ntok > dec_rows || pos0 < shard_S + m.hp.rel_extent || !flash || !flash_dec || mrows))
            throw std::runtime_error("engine: a shared cache takes writing steps past S only (shard_end first)");
        if (ntok < 1 || ntok > T) // the buffers hold T tokens: a bigger step writes past them (a card page fault)
            throw std::runtime_error("engine: step of " + std::to_string(ntok) + " tokens, buffers hold " + std::to_string(T));
        tau = tau_all + pos0;
#ifdef INK_WIDE_MULTI
        BoundRecovery scalar_recovery{*this};
#endif
        if (prev && pull) {
            if (!tok && (ntok != 1 || last_tok < 0)) throw std::runtime_error("engine: step(nullptr) needs next_token() first");
#ifdef INK_WIDE_MULTI
            // Arm only after step preflight. The guard stays live through the tail as well as carry delivery.
            scalar_recovery.armed = seqs.size() > 1 && !mrows;
#endif
            pull_rows(tok ? tok : &last_tok, ntok);
        }
        if (a0 == 0) {
        if (tok) d.put(ids, tok, ntok); // else ids[0..ntok) are on the card already (next_token())
        // embedding and token norm (inkling2.cpp:347-352)
        bool pics = false;
        if (tok) for (int i = 0; i < ntok; ++i) pics |= tok[i] >= XID0;
        if (m.tok_embd.p) {
            if (pics) throw std::runtime_error("engine: picture rows need the host embedding table (INK_EMBD_HOST)");
            pr("get_rows", ops::get_rows(d.q, *m.tok_embd.t, m.tok_embd.p, ids, lbuf[0], ntok));
        } else {
            if (!tok && (ntok != 1 || last_tok < 0)) throw std::runtime_error("engine: step(nullptr) needs next_token() first");
            embed(tok ? tok : &last_tok, ntok, lbuf[0]);
        }
        if (!pics) pr("rms_norm", ops::rms_norm(d.q, lbuf[0], lbuf[0], f32(m.tok_norm), E, ntok, h.eps));
        else // the token rows' norm, run by run (a row's norm does not depend on the others); picture rows stay as they are
            for (int i = 0; i < ntok;) {
                if (tok[i] >= XID0) { ++i; continue; }
                int j = i;
                while (j < ntok && tok[j] < XID0) ++j;
                pr("rms_norm", ops::rms_norm(d.q, lbuf[0] + (size_t)i * E, lbuf[0] + (size_t)i * E, f32(m.tok_norm), E, j - i, h.eps));
                i = j;
            }
        } // (a0 > 0: the rows of applications before a0 came by carry_in)

        std::vector<const float *> blocks, prelude_blocks, bank;
        const float *cur = lbuf[0], *prelude_cur = nullptr, *bank_last = nullptr;
        // Win #58C: per-step provenance of completed table saves (fail-closed duplicate-save suppression at apps 18 & 30).
        struct StepSavedSlot {
            const float *src = nullptr;
            int ntok = 0;
            int t0 = 0;
            bool valid = false;
        };
        std::vector<StepSavedSlot> step_saved(lbuf.size());
        int out_q0 = 0; // app 47's live suffix starts here; final output then needs only its last row
        const int nloop = h.passes > 1 ? h.loop_len() : 0;
        const float kscale = 1.0f / std::sqrt((float)hd);
        // every loop mix of a pass (12 layers x 2 calls x 2 queries) in two launches, from the previous pass's bank
        const auto loop_mix_pre = [&]() {
            if (!(loop_pre && (ntok <= lp_tok || loop_sc))) return;
            ops::MixArgs a;
            const int nb = (int)bank.size();
            if (nb + 1 > ops::MIX_MAX) throw std::runtime_error("engine: too many blocks");
            for (int s = 0; s < nb; ++s) a.st[s] = bank[nb - 1 - s];
            a.st[nb] = bank_last;
            a.ns = nb + 1;
            const int nr = loop_nq / 2;
            const size_t st_cap = (size_t)T * (size_t)E;
            const float *qa_p = f32(m.loop_res_query);
            const float *qb_p = f32(m.loop_kv_res_query);
            std::optional<lmnp::ScoresPlan> sc_plan;
            if (loop_mix_nopriv_on) {
                lmnp::ScoresInput si{};
                si.ns = a.ns;
                si.ld = (size_t)E;
                for (int s = 0; s < a.ns && s < lmnp::MIX_MAX; ++s) {
                    si.st[(size_t)s] = a.st[s];
                    si.st_floats[(size_t)s] = st_cap;
                }
                si.qa = qa_p;
                si.nqa = nr;
                si.qa_floats = m.loop_res_query.t ? (size_t)m.loop_res_query.t->bytes / sizeof(float) : 0u;
                si.qb = qb_p;
                si.nqb = nr;
                si.qb_floats = m.loop_kv_res_query.t ? (size_t)m.loop_kv_res_query.t->bytes / sizeof(float) : 0u;
                si.inv = lmix_inv;
                si.inv_floats = lmix_inv_floats;
                si.sc = lmix_sc;
                si.sc_floats = lmix_sc_floats;
                si.n = E;
                si.ntok = ntok;
                try {
                    sc_plan.emplace(lmnp::ScoresPlan::make(si));
                } catch (const std::invalid_argument &) {
                }
            }
            if (sc_plan)
                pr("loop_mix_scores", lmnp::launch_scores(d.q, *sc_plan));
            else
                pr("loop_mix_scores", fz::mix_scores_many(d.q, a, E, qa_p, nr, qb_p, nr, lmix_inv, lmix_sc, E, ntok));
            if (ntok <= lp_tok) {
                std::optional<lmnp::OutAllPlan> oa_plan;
                if (loop_mix_nopriv_on && ntok >= 4) {
                    lmnp::OutAllInput oa{};
                    oa.ns = a.ns;
                    oa.ld = (size_t)E;
                    for (int s = 0; s < a.ns && s < lmnp::MIX_MAX; ++s) {
                        oa.st[(size_t)s] = a.st[s];
                        oa.st_floats[(size_t)s] = st_cap;
                    }
                    oa.nq = loop_nq;
                    oa.nq_total = loop_nq;
                    oa.q0 = 0;
                    oa.inv = lmix_inv;
                    oa.inv_floats = lmix_inv_floats;
                    oa.sc = lmix_sc;
                    oa.sc_floats = lmix_sc_floats;
                    oa.out = lmix_out;
                    oa.out_floats = lmix_out_floats;
                    oa.n = E;
                    oa.ntok = ntok;
                    try {
                        oa_plan.emplace(lmnp::OutAllPlan::make(oa));
                    } catch (const std::invalid_argument &) {
                    }
                }
                if (oa_plan)
                    pr("loop_mix_out", lmnp::launch_out_all(d.q, *oa_plan));
                else
                    pr("loop_mix_out", ops::mix_out(d.q, a, E, loop_nq, lmix_inv, lmix_sc, lmix_out, E, ntok));
            }
        };

        for (int il = 0; il < a1; ++il) {
            const int ip = h.phys(il);
            const Layer &l = m.L[ip];
            const bool swa = h.swa[il];
            const float *mg[4] = {nullptr, nullptr, nullptr, nullptr};
            if (nloop > 0 && ip >= h.core_start && ip < h.core_end) { // inkling2.cpp:367-399
                const int pass = (il - h.core_start) / nloop;
                if (ip == h.core_start) {
                    if (pass == 0) { prelude_blocks = blocks; prelude_cur = cur; }
                    else {
                        bank.assign(blocks.begin() + prelude_blocks.size() + 1, blocks.end());
                        bank_last = cur;
                        blocks = prelude_blocks;
                        cur = prelude_cur;
                        if (il >= a0) loop_mix_pre();
                    }
                } else if (pass > 0 && il == a0) loop_mix_pre(); // a split's second engine starting inside a pass
                if (pass > 0 && il >= a0) {
                    const int row = 2 * (ip - h.core_start);
                    const size_t S = (size_t)ntok * E;
                    if (loop_pre && ntok <= lp_tok) {
                        const float *res = lmix_out + (size_t)row * S, *kv = lmix_out + (size_t)(loop_nq / 2 + row) * S;
                        mg[0] = res; mg[3] = res + S; mg[1] = kv; mg[2] = kv + S;
                    } else {
                        if (loop_pre && loop_sc) {
                            ops::MixArgs a;
                            const int nb = (int)bank.size();
                            for (int s = 0; s < nb; ++s) a.st[s] = bank[nb - 1 - s];
                            a.st[nb] = bank_last;
                            a.ns = nb + 1;
                            if (fz::mix_out4_on()) { // both mixes in one pass over the bank (INK_MIX4=0: two ops::mix_out)
                                std::optional<lmnp::Out4Plan> o4_plan;
                                if (loop_mix_nopriv_on) {
                                    const size_t st_cap = (size_t)T * (size_t)E;
                                    const size_t mm2_cap = (size_t)2 * (size_t)T * (size_t)E;
                                    lmnp::Out4Input o4{};
                                    o4.ns = a.ns;
                                    o4.ld = (size_t)E;
                                    for (int s = 0; s < a.ns && s < lmnp::MIX_MAX; ++s) {
                                        o4.st[(size_t)s] = a.st[s];
                                        o4.st_floats[(size_t)s] = st_cap;
                                    }
                                    o4.inv = lmix_inv;
                                    o4.inv_floats = lmix_inv_floats;
                                    o4.sc = lmix_sc;
                                    o4.sc_floats = lmix_sc_floats;
                                    o4.nq_total = loop_nq;
                                    o4.qi = {row, row + 1, loop_nq / 2 + row, loop_nq / 2 + row + 1};
                                    o4.out0 = mm2[0];
                                    o4.out0_floats = mm2_cap;
                                    o4.out1 = mm2[1];
                                    o4.out1_floats = mm2_cap;
                                    o4.n = E;
                                    o4.ntok = ntok;
                                    try {
                                        o4_plan.emplace(lmnp::Out4Plan::make(o4));
                                    } catch (const std::invalid_argument &) {
                                    }
                                }
                                if (o4_plan)
                                    pr("loop_mix_out", lmnp::launch_out4(d.q, *o4_plan));
                                else
                                    pr("loop_mix_out", fz::mix_out4(d.q, a, E, lmix_inv, lmix_sc, loop_nq,
                                                                    sycl::int4{row, row + 1, loop_nq / 2 + row, loop_nq / 2 + row + 1},
                                                                    mm2[0], mm2[1], E, ntok));
                            } else {
                                pr("mix_out", ops::mix_out(d.q, a, E, 2, lmix_inv, lmix_sc, mm2[0], E, ntok, loop_nq, row));
                                pr("mix_out", ops::mix_out(d.q, a, E, 2, lmix_inv, lmix_sc, mm2[1], E, ntok, loop_nq, loop_nq / 2 + row));
                            }
                        } else {
                            mix(bank, bank_last, f32(m.loop_res_query) + (size_t)row * E, 2, mm2[0], E);
                            mix(bank, bank_last, f32(m.loop_kv_res_query) + (size_t)row * E, 2, mm2[1], E);
                        }
                        mg[0] = mm2[0]; mg[3] = mm2[0] + S; mg[1] = mm2[1]; mg[2] = mm2[1] + S;
                    }
                }
            }
            if (il < a0) { // the other engine's application: its block bookkeeping only (carry_slots replays the same)
                if (feat) // (the drafter's feature rows of visits before a0 came with the rows, carry_set)
                    for (int j = 0; j < 3; ++j)
                        if (il == feat_vis[j]) d.q.memcpy(feat + (size_t)j * T * E, cur, sizeof(float) * (size_t)ntok * E);
                if (ip % h.res_block == 0) blocks.push_back(cur);
                cur = lbuf[il + 1];
                continue;
            }
            const float *inpSA = cur;
            if (feat)
                for (int j = 0; j < 3; ++j)
                    if (il == feat_vis[j]) d.q.memcpy(feat + (size_t)j * T * E, cur, sizeof(float) * (size_t)ntok * E);
            // a block starts here: cur is saved (its mix scores into the table) by the attention mix, or alone.
            // Win #58C (INK_MIX_DUP_SAVE_SKIP=1): suppress redundant Role B save when cur & slot were already saved
            // unmodified in this same step on this same non-split engine (apps 18 & 30 restoring prelude_cur = lbuf[6]).
            const int mk_raw = (ip % h.res_block == 0 && mix_tab) ? slot_of(cur) : -1;
            const bool dup_save_skip =
                mix_dup_save_skip_on && !split() && a0 == 0 &&
                mk_raw >= 0 && (size_t)mk_raw < step_saved.size() &&
                step_saved[mk_raw].valid &&
                step_saved[mk_raw].src == cur &&
                step_saved[mk_raw].ntok == ntok &&
                step_saved[mk_raw].t0 == 0;
            const int mk = dup_save_skip ? -1 : mk_raw;
            // attention inputs (inkling2.cpp:418-444)
            const float *in[3] = {cur, cur, cur};
            bool normed = false;
            bool pe_ready = false; // INK_ATTN_IN_PE: norm wrote xdPe directly (suppressing dead y/yl & xe_split)
            // a step of 2-8 tokens: the norms also write their outputs in lane order (inl), for gemv_multi_m
            const bool sb = sb_on && multi_proj && ntok >= 2 && ntok <= SB_MAX;
            const size_t sbs = (size_t)SB_MAX * xlane_floats(E);
            const float *inl[3] = {nullptr, nullptr, nullptr};
            auto make_aip_consumer = [&](const float *in0, const float *in1, const float *in2) -> aip::Consumer {
                aip::Consumer kc{};
                const W *ws[8] = {&l.wq, &l.wk, &l.wv, swa ? nullptr : &l.k_conv_proj, swa ? nullptr : &l.v_conv_proj, &l.rel, &l.sink, &l.wgate};
                for (int k = 0; k < 8; ++k) {
                    kc.present[k] = ws[k] && *ws[k];
                    kc.xe[k] = kc.present[k] && is_xe(ws[k]->kind) && (int)ws[k]->t->ne[0] == E;
                }
                kc.in[0] = in0; kc.in[1] = in1; kc.in[2] = in2;
                kc.launch = xdense && multi_proj && sb && ntok >= aip::M_MIN && ntok <= aip::M_MAX && !xe_inside(ntok);
                kc.other_reader = dump.on();
                kc.xdPe = xdPe;
                kc.pe_cap = xdPe_u16;
                return kc;
            };
            bool mcd_attn_done = false;
            if (!l.attn_res_query) save_state(cur, mk);
            if (warm_on && ntok == 1) { wsrc = attn_in_set(il); wcur = 0; pend = take_warm(warm_bytes); }
            if (l.attn_res_query) {
                int nq = (int)l.attn_res_query.t->rows();
                if (!mg[0] && (!swa || nq == 1)) { // the norm follows the mix directly: one kernel for both
                    if (attn_in_pe_on && sb && xdense && multi_proj && !xe_inside(ntok) && !dump.on() &&
                        mix_tab && mix_fast && mix_qall && !qi_attn.empty() && qi_attn[ip] >= 0 &&
                        nq == (swa ? 1 : 3) && (int)blocks.size() + 1 <= aip::MIXN) {
                        const int nb = (int)blocks.size();
                        bool slots_ok = true;
                        aip::MixDesc md{};
                        md.ns = nb + 1;
                        const size_t row_cap = (size_t)ntok * (size_t)E;
                        for (int s = 0; s < nb; ++s) {
                            md.st[s] = blocks[nb - 1 - s];
                            md.st_cap[s] = row_cap;
                            md.slot[s] = slot_of(md.st[s]);
                            if (md.slot[s] < 0) slots_ok = false;
                        }
                        if (slots_ok) {
                            md.st[nb] = cur;
                            md.st_cap[nb] = row_cap;
                            md.ld = (size_t)E;
                            md.t0 = 0; md.m = ntok; md.mp = pe_mp(ntok); md.cols = E;
                            md.query = f32(l.attn_res_query);
                            md.q_cap = aip_attn_q_floats[ip];
                            md.nq = nq; md.qi0 = qi_attn[ip];
                            md.tinv = tab_inv; md.tsc = tab_sc; md.T = T; md.NQA = mix_nqa; md.slot_cap = (int)lbuf.size();
                            md.mk_slot = mk;
                            md.qall = mix_qall; md.qall_cap = mix_qall_host.size();
                            md.qall_host = mix_qall_host.data(); md.qall_ext = mix_qall_ext.data();
                            if (swa) {
                                md.w[0] = f32(l.attn_norm); md.w_cap[0] = aip_attn_norm_floats[ip];
                                md.y[0] = inp[0]; md.y_cap[0] = row_cap;
                                md.yl[0] = ainl; md.yl_cap[0] = sbs;
                            } else {
                                md.w[0] = f32(l.q_inp_norm); md.w_cap[0] = aip_q_norm_floats[ip];
                                md.w[1] = f32(l.k_inp_norm); md.w_cap[1] = aip_k_norm_floats[ip];
                                md.w[2] = f32(l.v_inp_norm); md.w_cap[2] = aip_v_norm_floats[ip];
                                for (int j = 0; j < 3; ++j) {
                                    md.y[j] = inp[j]; md.y_cap[j] = row_cap;
                                    md.yl[j] = ainl + j * sbs; md.yl_cap[j] = sbs;
                                }
                            }
                            md.eps = h.eps;
                            md.nW = pend.nwg;
                            const aip::Consumer kc = make_aip_consumer(inp[0], inp[swa ? 0 : 1], inp[swa ? 0 : 2]);
                            const aip::MixPlan mp = aip::admit_mix(md, kc);
                            if (mp.route() == aip::ROUTE_PE) {
                                pr("mix_norm_pe", aip::mix_live_pe_m(d.q, mp));
                                pend = {};
                                pe_ready = true;
                            }
                        }
                    }
#ifdef INK_WIDE_MULTI
                    if (wide_mix_pe_on && !pe_ready && !dump.on() && pend.nwg == 0 &&
                        ntok >= 9 && ntok <= mpnp::M_MAX && xdense && multi_proj &&
                        wide_cfg.wide_dense == 2 && wide_dense_at(ntok, ntok) &&
                        multi::wide_pe_fits(ntok, E, XE_COLS) && xdPw &&
                        mix_tab && mix_fast && mix_qall && !qi_attn.empty() && qi_attn[ip] >= 0 &&
                        nq == (swa ? 1 : 3) &&
                        (int)blocks.size() + 1 >= mpnp::NS_MIN && (int)blocks.size() + 1 <= mpnp::NS_MAX) {
                        pe_ready = try_run_wide_mix_pe(l, ip, swa, nq, ntok, E, mk, xdense, blocks, cur, inp);
                    }
#endif
                    if (!pe_ready) {
                        fz::NormOut no{};
                        if (swa) { no.y[0] = inp[0]; no.w[0] = f32(l.attn_norm); }
                        else {
                            no.y[0] = inp[0]; no.y[1] = inp[1]; no.y[2] = inp[2];
                            no.w[0] = f32(l.q_inp_norm); no.w[1] = f32(l.k_inp_norm); no.w[2] = f32(l.v_inp_norm);
                        }
                        if (sb) for (int j = 0; j < (swa ? 1 : 3); ++j) no.yl[j] = ainl + j * sbs;
                        mix_norm(blocks, cur, f32(l.attn_res_query), nq, no, E, qi_attn.empty() ? -1 : qi_attn[ip], mk);
                    }
                    for (int j = 0; j < 3; ++j) in[j] = inp[swa ? 0 : j];
                    if (sb) for (int j = 0; j < 3; ++j) inl[j] = ainl + (swa ? 0 : j) * sbs;
                    normed = true;
                } else {
                    // Win #61D-1a (INK_MIX_CTL_DOWN=1): M=1 Attn NM=3 SPLIT_8 non-save apps (mk < 0)
                    if (mix_ctl_down_on && !dump.on() && ntok == 1 && mk < 0 &&
                        mg[0] && mg[1] && mg[2] && ctl_batch && ctl_down_fused_on &&
                        mix_tab && mix_fast && !qi_attn.empty() && qi_attn[ip] >= 0 &&
                        E == mcd::E && h.gate_rank == mcd::ROWS && ctl_z3 && mixb &&
                        nq == (swa ? 1 : 3) &&
                        (int)blocks.size() + 1 >= mcd::NS_MIN && (int)blocks.size() + 1 <= mcd::NS_MAX) {
                        mcd_attn_done = try_run_mcd_attn_m1(l, ip, swa, nq, E, blocks, cur, mg, msg, in);
                    }
                    if (!mcd_attn_done) {
                        mix(blocks, cur, f32(l.attn_res_query), nq, mixb, E, qi_attn.empty() ? -1 : qi_attn[ip], mk);
                        for (int j = 0; j < 3; ++j) in[j] = mixb + (size_t)(swa ? 0 : j) * ntok * E;
                    }
                }
            }
            if (mk >= 0 && (size_t)mk < step_saved.size()) {
                step_saved[mk] = StepSavedSlot{cur, ntok, 0, true};
            }
            if (mg[0] && !mcd_attn_done) {
                bool ctl_norm_pe_done = false;
                if (ctl_out_norm_on && !dump.on() && E == ctlnorm::ROWS && h.gate_rank == ctlnorm::COLS) {
                    const float *wn[3] = {f32(l.attn_norm), f32(l.attn_norm), f32(l.attn_norm)};
                    size_t wc[3] = {aip_attn_norm_floats[ip], aip_attn_norm_floats[ip], aip_attn_norm_floats[ip]};
                    if (!swa) {
                        wn[0] = f32(l.q_inp_norm); wn[1] = f32(l.k_inp_norm); wn[2] = f32(l.v_inp_norm);
                        wc[0] = aip_q_norm_floats[ip]; wc[1] = aip_k_norm_floats[ip]; wc[2] = aip_v_norm_floats[ip];
                    }
                    const W *ws[8] = {&l.wq, &l.wk, &l.wv, swa ? nullptr : &l.k_conv_proj, swa ? nullptr : &l.v_conv_proj, &l.rel, &l.sink, &l.wgate};
                    const int GR = h.gate_rank;
                    auto gf_pack_ok = [&](int j) -> bool {
                        const W &ga = l.loop_gain[j], &fo = l.loop_forget[j];
                        return ga && fo && ga.p && fo.p &&
                               (reinterpret_cast<uintptr_t>(ga.p) % ctlnorm::W_ALIGN) == 0 &&
                               (reinterpret_cast<uintptr_t>(fo.p) % ctlnorm::W_ALIGN) == 0 &&
                               ctl64_pairs.count({ga.p, fo.p}) != 0;
                    };
#ifdef INK_WIDE_MULTI
                    if (ntok >= 9 && ntok <= ctlnorm::MAX_TOK && xdense && multi_proj && wide_cfg.wide_dense == 2 &&
                        wide_dense_at(ntok, ntok) && multi::wide_pe_fits(ntok, E, XE_COLS) && xdPw &&
                        wide_cfg.ctl_wide_fused && ctl_z && P && p_alloc_floats >= (size_t)2 * (size_t)ntok * (size_t)GR &&
                        ws[0] && *ws[0] && ws[1] && *ws[1] && ws[2] && *ws[2]) {
                        float *ys[8] = {Q, Kr, Vr, dynK, dynV, R, sinks, gate};
                        bool all_xe = true;
                        for (int k = 0; k < 8 && all_xe; ++k) {
                            if (ws[k] && *ws[k] && (!wide_fits(*ws[k], ys[k]) || (int)ws[k]->t->ne[0] != E))
                                all_xe = false;
                        }
                        size_t ld_cap[3] = {0, 0, 0};
                        for (int j = 0; j < 3 && all_xe; ++j) {
                            if (!in[j] || !mg[j] || !wn[j] || !cdf_down_ok(l.loop_down[j], ld_cap[j]) || !gf_pack_ok(j))
                                all_xe = false;
                        }
                        if (all_xe) {
                            const int shape = multi::wide_dense_shape(ntok), mp = xdw::shape_mp(shape);
                            const size_t zn = (size_t)ntok * (size_t)GR;
                            float *z3[3] = {ctl_z, P, P + zn};
                            const size_t z_cap[3] = {(size_t)T * (size_t)GR, zn, zn};
                            const size_t ab_f = (size_t)ntok * (size_t)E;
                            std::optional<cdfwt4::WideTok4Plan<3>> down_tok4_plan;
                            std::optional<cdfw::Plan<3>> down_plan;
                            std::optional<ctlnorm::PlanPe> pe_plan;
                            try {
                                if (ctl_down_wide_tok4_on && ntok >= 12 && ntok <= cdfwt4::W_MAX &&
                                    E == cdfwt4::E && GR == cdfwt4::ROWS) {
                                    std::array<cdfwt4::ModuleInput, 3> mis4{};
                                    for (int j = 0; j < 3; ++j) {
                                        const W &ld = l.loop_down[j];
                                        mis4[j] = cdfwt4::ModuleInput{in[j], mg[j], ld.p, z3[j], ld.rb, (int)ld.t->rows(),
                                                                      (int)ld.t->ne[0], ld.kind, ld.t->type, GR, ab_f, ab_f,
                                                                      ld_cap[j], z_cap[j]};
                                    }
                                    down_tok4_plan.emplace(cdfwt4::WideTok4Plan<3>::make(mis4, ntok, 16, 1e-6f));
                                } else {
                                    std::array<cdfw::ModuleInput, 3> mis{};
                                    for (int j = 0; j < 3; ++j)
                                        mis[j] = cdfw::from_wview(l.loop_down[j].view(), in[j], ab_f, mg[j], ab_f, ld_cap[j],
                                                                  z3[j], z_cap[j], GR);
                                    down_plan.emplace(cdfw::Plan<3>::make(mis, ntok, 1e-6f));
                                }
                                ctlnorm::PeSpec ps{};
                                ps.nt = ntok; ps.mp = mp; ps.eps = h.eps;
                                ctlnorm::ModPeInput *mods[3] = {&ps.m0, &ps.m1, &ps.m2};
                                for (int j = 0; j < 3; ++j) {
                                    const size_t pe_off = (size_t)j * xw_slot();
                                    const size_t pe_rem = xdPw_u16 > pe_off ? std::min<size_t>(xw_slot(), xdPw_u16 - pe_off) : 0;
                                    *mods[j] = ctlnorm::ModPeInput{
                                        l.loop_gain[j].p, ctlnorm::F32_BYTES,
                                        l.loop_forget[j].p, ctlnorm::F32_BYTES,
                                        z3[j], GR, z_cap[j],
                                        in[j], ab_f, mg[j], ab_f,
                                        wn[j], wc[j],
                                        xdPw + pe_off, pe_rem, true};
                                }
                                pe_plan.emplace(ctlnorm::PlanPe::make(ps));
                            } catch (const std::invalid_argument &) {
                                down_tok4_plan.reset();
                                down_plan.reset();
                                pe_plan.reset();
                            }
                            if ((down_tok4_plan.has_value() || down_plan.has_value()) && pe_plan.has_value()) {
                                if (down_tok4_plan.has_value())
                                    pr("ctl_down_fused3_w", cdfwt4::launch_wide_tok4_tiled<16, 3, false>(d.q, *down_tok4_plan));
                                else
                                    pr("ctl_down_fused3_w", cdfw::launch_tok2<3>(d.q, *down_plan));
                                if (ntok <= 16) pr("ctl_out_norm_pe", ctlnorm::launch_pe_tok2<3>(d.q, *pe_plan));
                                else pr("ctl_out_norm_pe", ctlnorm::launch_pe_tok4(d.q, *pe_plan));
                                in[0] = inp[0]; in[1] = inp[1]; in[2] = inp[2];
                                normed = true;
                                pe_ready = true;
                                ctl_norm_pe_done = true;
                            }
                        }
                    }
#else
                    if (ntok == 8 && ctl_batch && ctl_down_m_on && sb && xdense && multi_proj && !xe_inside(ntok) &&
                        xdPe && pe_mp(ntok) == 8 && ctl_z3 &&
                        ws[0] && *ws[0] && ws[1] && *ws[1] && ws[2] && *ws[2]) {
                        bool all_xe = true;
                        for (int k = 0; k < 8 && all_xe; ++k) {
                            if (ws[k] && *ws[k] && (!is_xe(ws[k]->kind) || (int)ws[k]->t->ne[0] != E))
                                all_xe = false;
                        }
                        size_t ld_cap[3] = {0, 0, 0};
                        for (int j = 0; j < 3 && all_xe; ++j) {
                            if (!in[j] || !mg[j] || !wn[j] || !cdf_down_ok(l.loop_down[j], ld_cap[j]) || !gf_pack_ok(j))
                                all_xe = false;
                        }
                        if (all_xe) {
                            const size_t ab_f = (size_t)ntok * (size_t)E;
                            const size_t z_f = (size_t)SB_MAX * (size_t)GR;
                            std::optional<cdfd::DirectMPlan<3>> dplan_dir;
                            std::optional<cdfm::Plan<3>> dplan_m;
                            std::optional<ctlnorm::PlanPe> pe_plan;
                            try {
                                if (ctl_down_direct_on) {
                                    std::array<cdfd::ModuleInput, 3> mis{};
                                    for (int j = 0; j < 3; ++j)
                                        mis[j] = cdfd::from_wview(l.loop_down[j].view(), in[j], ab_f, mg[j], ab_f, ld_cap[j],
                                                                  ctl_z3 + (size_t)j * SB_MAX * GR, z_f, GR);
                                    dplan_dir.emplace(cdfd::DirectMPlan<3>::make(mis, ntok, 16, 1e-6f));
                                } else {
                                    std::array<cdfm::ModuleInput, 3> mis{};
                                    for (int j = 0; j < 3; ++j)
                                        mis[j] = cdfm::from_wview(l.loop_down[j].view(), in[j], ab_f, mg[j], ab_f, ld_cap[j],
                                                                  ctl_z3 + (size_t)j * SB_MAX * GR, z_f, GR);
                                    dplan_m.emplace(cdfm::Plan<3>::make(mis, ntok, 8, cdfm::Arm::TOK1, 1e-6f));
                                }
                                ctlnorm::PeSpec ps{};
                                ps.nt = ntok; ps.mp = 8; ps.eps = h.eps;
                                ctlnorm::ModPeInput *mods[3] = {&ps.m0, &ps.m1, &ps.m2};
                                for (int j = 0; j < 3; ++j) {
                                    const size_t pe_off = (size_t)j * xe_slot();
                                    const size_t pe_rem = xdPe_u16 > pe_off ? std::min<size_t>(xe_slot(), xdPe_u16 - pe_off) : 0;
                                    *mods[j] = ctlnorm::ModPeInput{
                                        l.loop_gain[j].p, ctlnorm::F32_BYTES,
                                        l.loop_forget[j].p, ctlnorm::F32_BYTES,
                                        ctl_z3 + (size_t)j * SB_MAX * GR, GR, z_f,
                                        in[j], ab_f, mg[j], ab_f,
                                        wn[j], wc[j],
                                        xdPe + pe_off, pe_rem, true};
                                }
                                pe_plan.emplace(ctlnorm::PlanPe::make(ps));
                            } catch (const std::invalid_argument &) {
                                dplan_dir.reset();
                                dplan_m.reset();
                                pe_plan.reset();
                            }
                            if ((dplan_dir.has_value() || dplan_m.has_value()) && pe_plan.has_value()) {
                                if (dplan_dir.has_value())
                                    pr("ctl_down_fused3", cdfd::launch_direct_m<16, 3>(d.q, *dplan_dir));
                                else
                                    pr("ctl_down_fused3", cdfm::launch_cfg<8, 3, cdfm::Arm::TOK1>(d.q, *dplan_m));
                                pr("ctl_out_norm_pe", ctlnorm::launch_pe_tok1<3>(d.q, *pe_plan));
                                in[0] = inp[0]; in[1] = inp[1]; in[2] = inp[2];
                                if (sb) for (int j = 0; j < 3; ++j) inl[j] = ainl + j * sbs;
                                normed = true;
                                pe_ready = true;
                                ctl_norm_pe_done = true;
                            }
                        }
                    }
#endif
                }
                if (!ctl_norm_pe_done) {
                    static constexpr int m012[3] = {0, 1, 2};
                    CtlNormReuse reuse_state; // fresh for every application; cannot cross into the later module-3 control
                    if (ctl_batch && control_multi(3, m012, in, mg, msg, l)) {
#ifdef INK_WIDE_MULTI
                    } else if (control_wide_attn(in, mg, msg, l)) {
                    } else if (control_wide3(in, mg, msg, l)) {
#endif
                    } else {
                        for (int j = 0; j < 3; ++j) control(in[j], mg[j], l, j, msg[j], reuse_state);
                    }
                    for (int j = 0; j < 3; ++j) in[j] = msg[j];
                    dump.put(d, nm("loop_q_inp", il), msg[0], E, ntok);
                }
            }
            if (normed) {
            } else if (swa && !mg[0]) {
                if (attn_in_pe_on && sb && xdense && multi_proj && !xe_inside(ntok) && !dump.on()) {
                    const size_t row_cap = (size_t)ntok * (size_t)E;
                    aip::NormDesc nd{};
                    nd.nj = 1; nd.m = ntok; nd.mp = pe_mp(ntok); nd.cols = E; nd.eps = h.eps;
                    nd.j[0] = {in[0], (size_t)E, row_cap, f32(l.attn_norm), aip_attn_norm_floats[ip],
                               inp[0], (size_t)E, row_cap, ainl, sbs};
                    const aip::NormPlan np = aip::admit_norm(nd, make_aip_consumer(inp[0], inp[0], inp[0]));
                    if (np.route() == aip::ROUTE_PE) {
                        pr("rms_norm_pe", aip::rms_norm_pe_m(d.q, np));
                        pe_ready = true;
                    }
                }
#ifdef INK_WIDE_MULTI
                if (wide_mix_pe_on && !pe_ready && !dump.on() && ntok >= 9 && ntok <= mpnp::M_MAX &&
                    xdense && multi_proj && wide_cfg.wide_dense == 2 && wide_dense_at(ntok, ntok) &&
                    multi::wide_pe_fits(ntok, E, XE_COLS) && xdPw) {
                    const float *w0[1] = {f32(l.attn_norm)};
                    const size_t wc0[1] = {aip_attn_norm_floats[ip]};
                    pe_ready = try_run_wide_rms_pe(l, swa, ntok, E, xdense, 1, in, inp, w0, wc0);
                }
#endif
                if (!pe_ready)
                    pr("rms_norm", ops::rms_norm(d.q, in[0], inp[0], f32(l.attn_norm), E, ntok, h.eps, -1, -1, sb ? ainl : nullptr));
                in[0] = in[1] = in[2] = inp[0];
                if (sb) inl[0] = inl[1] = inl[2] = ainl;
            } else {
                const float *wn[3] = {f32(l.attn_norm), f32(l.attn_norm), f32(l.attn_norm)};
                size_t wc[3] = {aip_attn_norm_floats[ip], aip_attn_norm_floats[ip], aip_attn_norm_floats[ip]};
                if (!swa) {
                    wn[0] = f32(l.q_inp_norm); wn[1] = f32(l.k_inp_norm); wn[2] = f32(l.v_inp_norm);
                    wc[0] = aip_q_norm_floats[ip]; wc[1] = aip_k_norm_floats[ip]; wc[2] = aip_v_norm_floats[ip];
                }
                if (attn_in_pe_on && sb && xdense && multi_proj && !xe_inside(ntok) && !dump.on()) {
                    const size_t row_cap = (size_t)ntok * (size_t)E;
                    aip::NormDesc nd{};
                    nd.nj = 3; nd.m = ntok; nd.mp = pe_mp(ntok); nd.cols = E; nd.eps = h.eps;
                    for (int j = 0; j < 3; ++j)
                        nd.j[j] = {in[j], (size_t)E, row_cap, wn[j], wc[j], inp[j], (size_t)E, row_cap, ainl + j * sbs, sbs};
                    const aip::NormPlan np = aip::admit_norm(nd, make_aip_consumer(inp[0], inp[1], inp[2]));
                    if (np.route() == aip::ROUTE_PE) {
                        pr("rms_norm_pe", aip::rms_norm_pe_m(d.q, np));
                        pe_ready = true;
                    }
                }
#ifdef INK_WIDE_MULTI
                if (wide_mix_pe_on && !pe_ready && !dump.on() && ntok >= 9 && ntok <= mpnp::M_MAX &&
                    xdense && multi_proj && wide_cfg.wide_dense == 2 && wide_dense_at(ntok, ntok) &&
                    multi::wide_pe_fits(ntok, E, XE_COLS) && xdPw) {
                    pe_ready = try_run_wide_rms_pe(l, swa, ntok, E, xdense, 3, in, inp, wn, wc);
                }
#endif
                if (!pe_ready) {
                    if (!try_run_rms_norm3_nopriv(in, inp, wn, wc, ainl, sbs, sb, E, ntok, h.eps)) {
                        fz::NormJob jobs[3];
                        for (int j = 0; j < 3; ++j) jobs[j] = {in[j], inp[j], wn[j], E, E, sb ? ainl + j * sbs : nullptr};
                        pr("rms_norm3", fz::rms_norm_multi(d.q, jobs, 3, E, ntok, h.eps));
                    }
                }
                in[0] = inp[0]; in[1] = inp[1]; in[2] = inp[2];
                if (sb) for (int j = 0; j < 3; ++j) inl[j] = ainl + j * sbs;
            }
            // projections, convolutions, clips (inkling2.cpp:446-463)
            // this call reads the state of the previous call and writes its own (two copies)
            const float *st_in = conv + ((size_t)cpar * h.n_app + il) * conv_n;
            float *st_out = conv + ((size_t)(cpar ^ 1) * h.n_app + il) * conv_n;
            float *st_tok = keep_states ? cst + (size_t)il * conv_n : nullptr;
            const size_t sst = (size_t)h.n_app * conv_n;
            // The incumbent app-47 fused flash path consumes only this suffix. Decide before the projections so Q, R,
            // sink and gate can be produced at their original suffix offsets; K/V and dynamic taps never use qp0.
            const bool tiles = !mrows && att_tile > 0 && ntok >= att_tile && vld > 0 && nh == 3 * nkvh && h.n_rel == 16;
            const bool fl = flash && (swa ? h.n_swa : 0) == 0; // HEAD's flash && win == 0 (win is defined below)
            const bool fl_tile = !mrows && fl && tiles && ntok >= flash_min && (shard_S == 0 || shard_copy);
            const App47LiveSpec live_spec = app47_live_spec(il, ntok, fl_tile, mg[3] != nullptr);
            const int lq0 = app47_live_q0(live_spec);
            bool qprune_allow = app47_qprune_on && seqs.size() <= 1 && drafter_ring == 0;
#ifdef INK_WIDE_MULTI
            if (wide_dense_at(ntok, ntok)) qprune_allow = false;
#endif
            const App47QPrunePlan qprune = app47_qprune_plan_from_lq0(ntok, lq0, qprune_allow, split());
            const int qp0 = qprune.q0, qn = qprune.rows;
#ifndef INK_WIDE_MULTI
            const bool tp2_full_app = (!swa && tp2_rank >= 0 && tp2 != nullptr && tp2_full_attn_on);
            const int nh_a = tp2_full_app ? (nh / tp2_world) : nh;
            const int nkvh_a = tp2_full_app ? (nkvh / tp2_world) : nkvh;
            const int kd_a = nkvh_a * hd;
            const int sink_stride_a = tp2_full_app ? nh : 0;
            const int sink_off_a = tp2_full_app ? (tp2_rank * nh_a) : 0;
#else
            const int nh_a = nh, nkvh_a = nkvh;
            const int sink_stride_a = 0, sink_off_a = 0;
#endif
            const float *q_in = in[0] + (size_t)qp0 * E;
            float *q_Q = Q + (size_t)qp0 * nh_a * hd, *q_R = R + (size_t)qp0 * nh * h.n_rel;
            float *q_sinks = sinks + (size_t)qp0 * nh, *q_gate = gate + (size_t)qp0 * nh_a * hd;
            // INK_XMX_DENSE, steps of 1-8 tokens: the Q8E / BFE / Q6E matrices among the attention inputs in one ESIMD launch (each input
            // split once into its slot of xdPe), the others below as before
            bool xe_done[8] = {false, false, false, false, false, false, false, false};
            if (xdense && ntok <= SB_MAX && multi_proj) {
                const W *ws[8] = {&l.wq, &l.wk, &l.wv, swa ? nullptr : &l.k_conv_proj, swa ? nullptr : &l.v_conv_proj, &l.rel, &l.sink, &l.wgate};
                const float *xs[8] = {in[0], in[1], in[2], in[1], in[2], in[0], in[0], in[0]};
                float *ys[8] = {Q, Kr, Vr, dynK, dynV, R, sinks, gate};
                xd::EJobs jb;
                const float *src[3] = {nullptr, nullptr, nullptr};
                int ns = 0;
#ifndef INK_WIDE_MULTI
                q6c::JobSpec qjs[8] = {};
                int qnj = 0;
                bool has_q6c = false;
#endif
                for (int k = 0; k < 8; ++k) {
                    if (!ws[k] || !*ws[k] || !is_xe(ws[k]->kind) || (int)ws[k]->t->ne[0] != E) continue;
                    int sl = 0;
                    while (sl < ns && src[sl] != xs[k]) ++sl;
                    if (sl == ns) src[ns++] = xs[k];
                    const int r = (int)ws[k]->t->rows();
                    const int ek = ekind(ws[k]->kind);
                    const uint16_t *pin = xe_inside(ntok) ? (const uint16_t *)xs[k] : xdPe + sl * xe_slot();
                    xd::ejob_add(jb, ws[k]->p, r, pin, ys[k], r, ek);
#ifndef INK_WIDE_MULTI
                    if (ws[k]->kind == K_Q6_KC) has_q6c = true;
                    const size_t pe_bytes = xdPe_u16 > (size_t)sl * xe_slot()
                                                ? std::min(xe_slot(), xdPe_u16 - (size_t)sl * xe_slot()) * sizeof(uint16_t)
                                                : 0;
                    qjs[qnj++] = q6c::JobSpec{ws[k]->p, ws[k]->w_bytes, ek, r,
                                              xe_inside(ntok) ? static_cast<const void *>(xs[k]) : static_cast<const void *>(pin),
                                              xe_inside(ntok) ? act_e_bytes : pe_bytes, ys[k], xe_y_bytes[k], r};
#endif
                    xe_done[k] = true;
                }
                if (!xe_inside(ntok) && !pe_ready) {
                    if (ns == 3) split_e3(src, E, ntok);
                    else
                        for (int sl = 0; sl < ns; ++sl) split_e(src[sl], E, ntok, xdPe + sl * xe_slot());
                }
#ifndef INK_WIDE_MULTI
                if (xdense_pipe_on && ntok == 1 && qnj > 0 &&
                    (has_q6c ? try_run_xdp_in_m1<true>("w:attn_in_xe", qjs, qnj, E)
                             : try_run_xdp_in_m1<false>("w:attn_in_xe", qjs, qnj, E))) {
                } else if (xwo_g2_on && tp2_world >= 2 && ntok >= 6 && ntok <= SB_MAX && qnj > 0 &&
                    (has_q6c ? try_run_xdr2_ej_m28<true>("w:attn_in_xe", qjs, qnj, E, ntok)
                             : try_run_xdr2_ej_m28<false>("w:attn_in_xe", qjs, qnj, E, ntok))) {
                } else if (has_q6c) run_q6c("w:attn_in_xe", qjs, qnj, E, ntok);
                else if (xdm28_on && ntok >= 2 && qnj > 0) run_xdm28_jobs<false>("w:attn_in_xe", qjs, qnj, E, ntok);
                else
#endif
                if (jb.nj) run_ej("w:attn_in_xe", jb, E, ntok);
            }
#ifdef INK_WIDE_MULTI
            // INK_WIDE_DENSE=2, unpruned steps of 9-32 tokens: the same matrices in one wide launch, each distinct input
            // split once into its slot of xdPw (one shared input on the windowed applications of the first pass, three
            // otherwise: in[] as the norms above left it, the sharing of the 1-8-token launch above), the others below
            if (xdense && multi_proj && wide_cfg.wide_dense == 2 && wide_dense_at(ntok, ntok) && multi::wide_pe_fits(ntok, E, XE_COLS)) {
                const W *ws[8] = {&l.wq, &l.wk, &l.wv, swa ? nullptr : &l.k_conv_proj, swa ? nullptr : &l.v_conv_proj, &l.rel, &l.sink, &l.wgate};
                const float *xs[8] = {in[0], in[1], in[2], in[1], in[2], in[0], in[0], in[0]};
                float *ys[8] = {Q, Kr, Vr, dynK, dynV, R, sinks, gate};
                const int shape = multi::wide_dense_shape(ntok), mp = xdw::shape_mp(shape);
                xd::EJobs jb;
                const float *src[3] = {nullptr, nullptr, nullptr};
                int ns = 0;
                for (int k = 0; k < 8; ++k) {
                    if (!ws[k] || !*ws[k] || !wide_fits(*ws[k], ys[k]) || (int)ws[k]->t->ne[0] != E) continue;
                    int sl = 0;
                    while (sl < ns && src[sl] != xs[k]) ++sl;
                    if (sl == ns) src[ns++] = xs[k];
                    xd::ejob_add(jb, ws[k]->p, (int)ws[k]->t->rows(), xdPw + (size_t)sl * xw_slot(), ys[k], (int)ws[k]->t->rows(),
                                 ekind(ws[k]->kind));
                    xe_done[k] = true;
                }
                if (!pe_ready) {
                    if (ns == 3) {
                        if (mp == 16) pr("xw_split", xd::splite3<16>(d.q, src[0], src[1], src[2], E, ntok, E, xdPw, xw_slot()));
                        else pr("xw_split", xd::splite3<32>(d.q, src[0], src[1], src[2], E, ntok, E, xdPw, xw_slot()));
                    } else
                        for (int sl = 0; sl < ns; ++sl) pr("xw_split", xdw::split(d.q, mp, src[sl], E, ntok, E, xdPw + (size_t)sl * xw_slot()));
                }
                if (jb.nj) {
                    const bool g9 = xdw::cols_ok(E) && xdw::ng_class(E / 256) == 9;
                    if (wide_dense_r2_on && g9 && E == 2304 &&
                        ((shape == 0 && xdwr2::refuse_jobs_r2(jb, E, ntok, 16, 9) == nullptr) ||
                         (shape == 3 && xdwr2::refuse_jobs_r2(jb, E, ntok, 32, 9) == nullptr))) {
                        pr("w:attn_in_xe", shape == 0 ? xdwr2::wide_ej_r2<2, 1, 9>(d.q, jb, E, ntok)
                                                      : xdwr2::wide_ej_r2<2, 2, 9>(d.q, jb, E, ntok));
                    } else {
                        wide_run("w:attn_in_xe", jb, E, ntok, shape);
                    }
                }
            }
#endif
            if (ntok == 1 && multi_proj) { // one launch for the matrices that read the attention inputs (multi.hpp)
                MultiJobs mj;
                const W *ws[8] = {&l.wq, &l.wk, &l.wv, swa ? nullptr : &l.k_conv_proj, swa ? nullptr : &l.v_conv_proj, &l.rel, &l.sink, &l.wgate};
                const float *xs[8] = {in[0], in[1], in[2], in[1], in[2], in[0], in[0], in[0]};
                float *ys[8] = {Q, Kr, Vr, dynK, dynV, R, sinks, gate};
                bool ok = true;
                for (int k = 0; k < 8; ++k) if (ws[k] && !xe_done[k] && !multi_ok(ws[k]->view())) ok = false;
                if (ok) {
                    for (int k = 0; k < 8; ++k) if (ws[k] && !xe_done[k]) multi_add(mj, ws[k]->view(), xs[k], ys[k], std::min(tune(*ws[k]).R, 2));
                    if (mj.nj) pr("w:attn_in", gemv_multi(d.q, mj, 2));
                } else {
                    for (int k = 0; k < 8; ++k) if (ws[k] && !xe_done[k]) mm(*ws[k], xs[k], ys[k], ntok);
                }
            } else if (sb && inl[0] && multi_proj) { // 2-8 tokens: the same matrices in one launch, inputs in lane order
                MultiJobs mj;
                const W *ws[8] = {&l.wq, &l.wk, &l.wv, swa ? nullptr : &l.k_conv_proj, swa ? nullptr : &l.v_conv_proj, &l.rel, &l.sink, &l.wgate};
                const float *xs[8] = {inl[0], inl[1], inl[2], inl[1], inl[2], inl[0], inl[0], inl[0]};
                float *ys[8] = {Q, Kr, Vr, dynK, dynV, R, sinks, gate};
                bool ok = true;
                for (int k = 0; k < 8; ++k) if (ws[k] && !xe_done[k] && !multi_ok(ws[k]->view())) ok = false;
                if (ok) {
                    const int lx = (int)xlane_floats(E);
                    const bool big = mm_big == 1 || (mm_big == 2 && ntok > 4);
                    for (int k = 0; k < 8; ++k)
                        if (ws[k] && !xe_done[k]) multi_add(mj, ws[k]->view(), xs[k], ys[k],
                                             big ? (ntok > 4 ? mm_r : mm_r4) : ntok > 4 ? 1 : std::min(tune(*ws[k]).R, sb_r), lx,
                                             (int)ws[k]->t->rows());
                    if (mj.nj) pr("w:attn_in", gemv_multi_m(d.q, mj, ntok, true, sb_sgw, big));
                } else {
                    for (int k = 0; k < 8; ++k) if (ws[k] && !xe_done[k]) mm(*ws[k], in[k < 3 ? k : (k < 5 ? k - 2 : 0)], ys[k], ntok);
                }
            } else {
                // grouped by input, each gathered once for the dense tiles (xd_keep; the inputs do not change here)
                xd_keep = xd_keep_on; xd_src = nullptr;
                xe_keep = true; xe_src = nullptr;
#ifdef INK_WIDE_MULTI
                // (past 8 tokens xe_done marks the matrices of the wide attention-input launch above, ws[] order there;
                // steps of 1-8 tokens run every product here as before)
                xw_keep_reset();
                const bool wdone = ntok > SB_MAX;
                const auto mmk = [&](int k, const W &w, const float *x, float *y, int n) { if (!(wdone && xe_done[k])) mm(w, x, y, n, ntok); };
                mmk(0, l.wq, q_in, q_Q, qn);
                mmk(5, l.rel, q_in, q_R, qn);
                mmk(6, l.sink, q_in, q_sinks, qn);
                mmk(7, l.wgate, q_in, q_gate, qn);
                mmk(1, l.wk, in[1], Kr, ntok);
                if (!swa) mmk(3, l.k_conv_proj, in[1], dynK, ntok);
                mmk(2, l.wv, in[2], Vr, ntok);
                if (!swa) mmk(4, l.v_conv_proj, in[2], dynV, ntok);
                xw_keep_reset();
#else
                mm(l.wq, q_in, q_Q, qn, ntok);
                mm(l.rel, q_in, q_R, qn, ntok);
                mm(l.sink, q_in, q_sinks, qn, ntok);
                mm(l.wgate, q_in, q_gate, qn, ntok);
                mm(l.wk, in[1], Kr, ntok);
                if (!swa) mm(l.k_conv_proj, in[1], dynK, ntok);
                mm(l.wv, in[2], Vr, ntok);
                if (!swa) mm(l.v_conv_proj, in[2], dynV, ntok);
#endif
                xd_keep = false; xd_src = nullptr;
                xe_keep = false; xe_src = nullptr;
            }
            // INK_WO_MR_PE (wo_mr_at): pre-computed ahead of attn_prep so Win #62C-1 fused single-seq SWA prep+win
            // can also emit PE parts directly into mm_xe's slot of xdPe (counted in pe_rows).
            PeOut wpe{};
            if (wo_mr_pe && wo_mr_at(l.wo, l.attn_post_conv, ntok, ntok, false)) wpe = PeOut{xdPe + 3 * xe_slot(), pe_mp(ntok), ntok, 0, nh * hd};
#ifndef INK_WIDE_MULTI
            else if (tp2_full_app && wo_mr_pe && lq0 == 0 && ntok >= 2 && ntok <= SB_MAX && !mrows && xdPe &&
                     l.wo.kind == K_Q8_0E && (int)l.wo.t->ne[0] == nh_a * hd)
                wpe = PeOut{xdPe + 3 * xe_slot(), pe_mp(ntok), ntok, 0, nh_a * hd};
#endif
            int pe_rows = 0;
#ifdef INK_WIDE_MULTI
            Ring9Stage rs(*this, il, pos0, ntok, kd, h.n_swa); // before tiles: remains live through every attention path
            // Win #61B-2 (+ B2-PE): Fused Wide attn_prep + SWA attn_win (WGT in {128,256,512,1024}; WGT=512 strictly W>=16)
            bool wide_fused_attn_done = false;
            bool wide_b2_pe_ready = false;
            if (wide_attn_short_on && prep_opt && swa && mrows && mr_batch && !dump.on() && !keep_states && st_tok == nullptr &&
                qp0 == 0 && ntok >= awns::M_MIN && ntok <= awns::M_MAX &&
                nh == awns::NH_REQ && nkvh == awns::NKVH_REQ && hd == awns::HD &&
                h.n_rel == awns::NR_REQ && h.rel_extent == awns::EXT_REQ && h.n_conv == awns::CONV_W &&
                h.n_swa >= 1 && h.n_swa <= awns::WIN_MAX &&
                conv_slot_floats >= awns::PROD_ST_SLOT_F &&
                mrow_dev != nullptr && (size_t)il * (size_t)ntok + (size_t)ntok <= mrow_dev_count &&
                (size_t)il * (size_t)ntok + (size_t)ntok <= mrow_host.size() &&
                il < (int)swa_k_halves.size() && swa_k_halves[il] > 0 && swa_v_halves[il] > 0 &&
                (ring9[il] != 0 || awns::km_mask_ok(kmask[il]))) {
                wide_fused_attn_done = try_run_wide_fused_attn(l, il, ip, ntok, nh, nkvh, hd, lq0, kscale, ob, wide_b2_pe_ready);
            }
            if (!wide_fused_attn_done)
#else
            bool apwm18_done = false;
            if (attn_prep_win_m18_on && swa && !mrows && !tiles && !dump.on() && qp0 == 0 && ntok <= SB_MAX) {
                apwm18_done = try_run_attn_prep_win_m18(l, il, ip, pos0, ntok, nh, nkvh, hd, kscale,
                                                        st_in, st_out, st_tok, sst, wpe);
                if (apwm18_done && wpe.pe) pe_rows += ntok;
            }
            if (!apwm18_done)
#endif
            {   // convolutions, clips, positions, cache store, bias table (one launch)
                fz::PrepArgs a{};
                a.ntok = ntok; a.q0 = qp0; a.pos0 = pos0; a.nh = nh_a; a.nkvh = nkvh_a; a.hd = hd; a.nr = h.n_rel; a.ext = h.rel_extent;
                a.full = !swa; a.tau = tau;
                a.Q = Q; a.q_clip = f32(l.q_clip); a.qk_clip = h.qk_clip;
                a.Kr = Kr; a.Vr = Vr; a.dynK = dynK; a.dynV = dynV; a.k_conv = f32(l.k_conv); a.v_conv = f32(l.v_conv);
                a.st_in = st_in; a.st_out = st_out; a.st_tok = st_tok; a.sst = sst;
                a.Kx = prep_kv_ptr(Kx, prep_opt, dump.on()); a.Vx = prep_kv_ptr(Vx, prep_opt, dump.on());
                a.Kc = Kc[il]; a.Vc = Vc[il]; a.vld = kvl[il]; a.km = kmask[il];
                a.eps = h.eps; a.kv_scale = fz::conv_scale(!swa);
                a.R = R; a.Rc = Rc; a.rel_clip = f32(l.rel_clip); a.rel_clip_thr = h.rel_clip; a.rel_bias = f32(l.rel_bias); a.tab = tiles ? nullptr : tab;
#ifndef INK_WIDE_MULTI
                if (tp2_full_app) {
                    if (tp2_rank > 0) {
                        a.q_clip = f32(l.q_clip) + (size_t)tp2_rank * (size_t)nh_a * (size_t)hd;
                        a.rel_clip = f32(l.rel_clip) + (size_t)tp2_rank * (size_t)nh_a * (size_t)h.n_rel;
                        a.k_conv = f32(l.k_conv) + (size_t)tp2_rank * (size_t)kd_a * (size_t)h.n_conv;
                        a.v_conv = f32(l.v_conv) + (size_t)tp2_rank * (size_t)kd_a * (size_t)h.n_conv;
                    }
                    a.r_head_off = tp2_rank * nh_a;
                    a.r_head_stride = nh;
                }
#endif
                if (mrows) a.mr = mrow_dev + (size_t)il * ntok;
                if (a.tab && bias_live) { // every attention path below reads entries p - j < ext of keys j <= p only
                    int pl = pos0 + ntok - 1;
                    if (mrows) { // rows of different sequences: the furthest row
                        pl = 0;
                        for (int t = 0; t < ntok; ++t) pl = std::max(pl, mrow_host[(size_t)il * ntok + t].pos);
                    }
                    a.tab_live = bias_live_dist(h.rel_extent, pl);
                }
                // INK_PREP_DC (2..SB_MAX rows; q0 > 0 only on app 47's prompt tiles, which have no table, guarded anyway);
                // Ring9 rows and the >= 9-row C.TR8.S2 path below keep precedence in ink_run_multi
                const bool pdc = prep_dc_on && ntok >= 2 && ntok <= SB_MAX && a.tab && a.q0 == 0 && a.hd == fz::PREP_WG &&
                                 a.nr == SG && a.ext > 0 && a.ext % fz::PREP_WG == 0;
#ifdef INK_WIDE_MULTI
                bool wide_prep_tr16_done = false;
                if (wide_cfg.wide_attn_prep && mrows && !dump.on() && !keep_states && st_tok == nullptr &&
                    a.Kx == nullptr && a.Vx == nullptr && a.q0 == 0 && a.tab != nullptr &&
                    multi::wide_attn_prep_rows(ntok) &&
                    nh == awp::NH_REQ && nkvh == awp::NKVH_REQ && hd == awp::WG &&
                    h.n_rel == awp::LN && h.rel_extent == awp::EXT_REQ && h.n_conv == awp::CONV_W &&
                    a.tab_live >= 0 && a.tab_live <= awp::EXT_REQ &&
                    std::isfinite(a.qk_clip) && a.qk_clip > 0.0f &&
                    std::isfinite(a.rel_clip_thr) && a.rel_clip_thr > 0.0f &&
                    std::isfinite(a.eps) && a.eps >= 0.0f &&
                    std::isfinite(a.kv_scale) && a.kv_scale > 0.0f &&
                    kvl[il] >= awp::LN && (kvl[il] % awp::LN) == 0 &&
                    conv_slot_floats >= awp::PROD_ST_SLOT_F &&
                    mrow_dev != nullptr && (size_t)il * (size_t)ntok + (size_t)ntok <= mrow_dev_count &&
                    (size_t)il * (size_t)ntok + (size_t)ntok <= mrow_host.size() &&
                    il < (int)awp_k_halves.size() && awp_k_halves[il] > 0 && awp_v_halves[il] > 0 &&
                    q_floats >= (size_t)ntok * (size_t)awp::NH_REQ * (size_t)awp::WG &&
                    xe_y_bytes[1] >= (size_t)ntok * (size_t)awp::KD_REQ * sizeof(float) &&
                    xe_y_bytes[2] >= (size_t)ntok * (size_t)awp::KD_REQ * sizeof(float) &&
                    xe_y_bytes[5] >= (size_t)ntok * (size_t)awp::NH_REQ * (size_t)awp::LN * sizeof(float) &&
                    rc_floats >= (size_t)ntok * (size_t)awp::NH_REQ * (size_t)awp::LN &&
                    tab_floats >= (size_t)ntok * (size_t)awp::NH_REQ * (size_t)awp::EXT_REQ &&
                    awp_q_clip_f[ip] >= (size_t)awp::NH_REQ * awp::WG &&
                    awp_k_conv_f[ip] >= (size_t)awp::KD_REQ * awp::CONV_W &&
                    awp_v_conv_f[ip] >= (size_t)awp::KD_REQ * awp::CONV_W &&
                    awp_rel_clip_f[ip] >= (size_t)awp::NH_REQ * awp::LN &&
                    awp_rel_bias_f[ip] >= (size_t)awp::EXT_REQ * awp::LN) {
                    const bool is_r9 = ring9[il] != 0;
                    const bool is_lin = !is_r9 && kmask[il] == std::numeric_limits<int>::max();
                    const int k_cap_pos = is_r9 ? swa9::RING : (is_lin ? cap : kvl[il]);
                    const int km_awp = is_r9 ? 0 : kmask[il];
                    bool prep_ok = (!is_r9 || (!a.full && kvl[il] == swa9::RING)) &&
                                   (is_r9 || is_lin
                                        ? (k_cap_pos >= 1)
                                        : (awp::km_mask_ok(km_awp) && k_cap_pos >= 128 &&
                                           (uint64_t)k_cap_pos >= (uint64_t)(uint32_t)km_awp + 1ull &&
                                           kvl[il] >= 128 &&
                                           (uint64_t)kvl[il] >= (uint64_t)(uint32_t)km_awp + 1ull)) &&
                                   awp_k_halves[il] >= (size_t)k_cap_pos * (size_t)awp::KD_REQ &&
                                   awp_v_halves[il] >= (size_t)kvl[il] * (size_t)awp::KD_REQ &&
                                   (!a.full || (dynK != nullptr && dynV != nullptr && tau_all != nullptr &&
                                                xe_y_bytes[3] >= (size_t)ntok * (size_t)awp::NKVH_REQ * (size_t)awp::CONV_W * sizeof(float) &&
                                                xe_y_bytes[4] >= (size_t)ntok * (size_t)awp::NKVH_REQ * (size_t)awp::CONV_W * sizeof(float)));
                    const fz::SeqRow *mr_host_il = mrow_host.data() + (size_t)il * (size_t)ntok;
                    const int p_max = is_r9 ? swa9::MAX_ATTN_POS : (std::numeric_limits<int>::max() - 1);
                    for (int t = 0; t < ntok && prep_ok; ++t) {
                        const fz::SeqRow &sr = mr_host_il[t];
                        if (sr.pos < 0 || sr.pos > p_max ||
                            (is_lin && (sr.pos >= k_cap_pos || sr.pos >= kvl[il])) ||
                            !sr.st_in || !sr.st_out || !sr.Kc || !sr.Vc ||
                            (reinterpret_cast<uintptr_t>(sr.Kc) % awp::ALIGN_KV) != 0 ||
                            (reinterpret_cast<uintptr_t>(sr.Vc) % awp::ALIGN_KV) != 0 ||
                            (a.full && (static_cast<size_t>(sr.pos) >= tau_all_floats || sr.tau != tau_all + sr.pos)))
                            prep_ok = false;
                    }
                    if (prep_ok) {
                        awp::Spec sp{};
                        sp.ntok = ntok; sp.nh = nh; sp.nkvh = nkvh; sp.hd = hd;
                        sp.nr = h.n_rel; sp.ext = h.rel_extent; sp.tab_live = a.tab_live;
                        sp.k_cap_pos = k_cap_pos; sp.vld = kvl[il]; sp.km = km_awp;
                        sp.full = a.full; sp.is_ring9 = is_r9;
                        sp.qk_clip = a.qk_clip; sp.rel_clip_thr = a.rel_clip_thr;
                        sp.eps = a.eps; sp.kv_scale = a.kv_scale;
                        sp.Q = a.Q; sp.q_clip = a.q_clip;
                        sp.Kr = a.Kr; sp.Vr = a.Vr;
                        sp.dynK = a.full ? a.dynK : nullptr; sp.dynV = a.full ? a.dynV : nullptr;
                        sp.k_conv = a.k_conv; sp.v_conv = a.v_conv;
                        sp.R = a.R; sp.Rc = a.Rc;
                        sp.rel_clip = a.rel_clip; sp.rel_bias = a.rel_bias; sp.tab = a.tab;
                        sp.mr = mrow_dev + (size_t)il * (size_t)ntok;
                        sp.mr_host = mr_host_il; sp.mr_count = (size_t)ntok;
                        sp.q_floats = q_floats; sp.q_clip_floats = awp_q_clip_f[ip];
                        sp.kr_floats = xe_y_bytes[1] / sizeof(float);
                        sp.vr_floats = xe_y_bytes[2] / sizeof(float);
                        sp.dynk_floats = a.full ? xe_y_bytes[3] / sizeof(float) : 0;
                        sp.dynv_floats = a.full ? xe_y_bytes[4] / sizeof(float) : 0;
                        sp.k_conv_floats = awp_k_conv_f[ip]; sp.v_conv_floats = awp_v_conv_f[ip];
                        sp.r_floats = xe_y_bytes[5] / sizeof(float); sp.rc_floats = rc_floats;
                        sp.rel_clip_floats = awp_rel_clip_f[ip]; sp.rel_bias_floats = awp_rel_bias_f[ip];
                        sp.tab_floats = tab_floats; sp.st_slot_floats = conv_slot_floats;
                        sp.k_slot_halves = awp_k_halves[il]; sp.v_slot_halves = awp_v_halves[il];
                        std::optional<awp::Plan> plan;
                        try { plan.emplace(awp::Plan::make(sp)); } catch (const std::exception &) { plan.reset(); }
                        if (plan.has_value()) {
                            pr("attn_prep", awp::launch_wide_prep_tr16_s2(d.q, *plan));
                            wide_prep_tr16_done = true;
                        }
                    }
                }
                const bool wp = !wide_prep_tr16_done && wide_cfg.wide_prep && a.tab && a.hd == fz::PREP_WG && a.nr == SG &&
                                a.ext % fz::PREP_WG == 0 && multi::wide_prep_rows(ntok);
                if (wide_prep_tr16_done) {
                } else if (mrows && ring9[il]) {
                    const fz::PrepArgs r9a = fz::prep_ring9_args(a, mrow_dev + (size_t)h.n_app * ntok + (size_t)il * ntok);
                    pr("attn_prep", wp ? apo::attn_prep_tiles<8, true>(d.q, r9a, 2, true) : fz::attn_prep(d.q, r9a));
                } else if (wp) {
                    pr("attn_prep", apo::attn_prep_tiles<8, true>(d.q, a, 2, true));
                } else
#else
                bool prep_rt_long_ok = false;
                if (prep_rt_long_on && a.nkvh >= 8 && ntok >= 6 && ntok <= SB_MAX && a.tab != nullptr &&
                    a.q0 == 0 && a.hd == fz::PREP_WG && a.nr == SG && a.ext > 0 && (a.ext % fz::PREP_WG) == 0 &&
                    bias_segs(a.ext, a.tab_live, fz::PREP_WG) >= 5 &&
                    apo::geo_err(apo::geo_of(a)) == nullptr) {
                    try {
                        (void)apo::rt_plan(apo::geo_of(a), 8, 2, false, true);
                        prep_rt_long_ok = true;
                    } catch (const std::exception &) {
                        prep_rt_long_ok = false;
                    }
                }
                if (prep_rt_long_ok) {
                    if (!try_run_attn_prep_nopriv(a, (size_t)conv_n, aponp::Mode::Rt))
                        pr("attn_prep", apo::attn_prep_tiles<8, false>(d.q, a, 2, true));
                } else
#endif
                if (pdc) {
#ifndef INK_WIDE_MULTI
                    if (!try_run_attn_prep_nopriv(a, (size_t)conv_n, aponp::Mode::Dc))
#endif
                        pr("attn_prep", apo::attn_prep_dc(d.q, a, 8));
                } else if (!a.tab && a.nr == SG && fz::prep_sg_sgw() > 0) pr("attn_prep", fz::attn_prep_sg(d.q, a, fz::prep_sg_sgw()));
                else pr("attn_prep", fz::attn_prep(d.q, a));
            }
            dump.put(d, nm("Qcur", il), Q, hd, nh, ntok);
            dump.put(d, nm("Kcur", il), Kx, hd, nkvh, ntok);
            dump.put(d, nm("Vcur", il), Vx, hd, nkvh, ntok);
            dump.put(d, nm("Rcur", il), Rc, h.n_rel, nh, ntok);
            // attention with the relative bias and the sink (spec 4.7, banded form), then the output gate
            const int win = swa ? h.n_swa : 0;
            // writing steps (<= 16 tokens, transposed cache): scores 3 heads per key, softmax sums only (the maximum
            // from the scores' sub-group maxima), P.V normalizes as it reads; the same values as the general kernels
            const bool fast = !tiles && dec_attn && ntok <= 16 && vld > 0 && nh == 3 * nkvh;
            // steps of 2-4 tokens (checks): keys and values read once for all tokens (INK_ATT_SHARE=0 off), only in the
            // layers without a window (every token's keys start at 0; 31K checks: scores 375 -> 166 us, P.V 393 -> 212)
            // (short contexts: too few work-groups, code checks at ~400 keys P.V 7.7 -> 18.4 us; even at 3K; from 4,096)
            const bool share = fast && att_share && ntok >= 2 && ntok <= 4 && pos0 + ntok > att_share_min;
            // in chunks of prow query tokens: the score buffer P holds prow rows of the whole context (each row's
            // values do not depend on the other rows of its step)
            // windowed layers, steps of 1-8 tokens: the four kernels below in one launch (fused.hpp attn_win_fused, the same
            // values; INK_ATT_WINF=0 off). 2 work-groups per KV head split the channels for 1-2 tokens (bench_attn card 3,
            // full window: 1 token 16.0 -> 15.2 us, 4 tokens 22.3 -> 18.1; 400 keys 10.4 -> 7.5, 12.0 -> 8.4)
            const bool winf = !mrows && fast && win > 0 && win <= 1024 && ntok <= SB_MAX && fz::att_win_fused_on();
            const auto wpe_at = [&](int t0) { PeOut o = wpe; o.t0 = t0; return o; };
            // rows of different sequences: every row's attention in one launch with the per-row table (the one-token
            // kernels' values: windowed attn_win_fused<3, 3, 2>, else attn_flash_dec<3, 1> over the most blocks of any row
            // + attn_flash_sum); rows past the parts buffer (very long contexts) one by one as one-token steps
            int mr_nblk = 0;
            if (mrows && win == 0)
                for (int t = 0; t < ntok; ++t) mr_nblk = std::max(mr_nblk, mrow_host[(size_t)il * ntok + t].pos / fz::PVB + 1);
            const bool mr_one = mrows && mr_batch && (win > 0 || (size_t)ntok * mr_nblk <= dec_cap);
            if (mr_one) {
                const fz::SeqRow *mr = mrow_dev + (size_t)il * ntok;
#ifdef INK_WIDE_MULTI
                if (win > 0) {
                    if (!wide_fused_attn_done) {
                    int mr_nk_max = 0;
                    bool mr_short_ok = attn_short_on && !ring9[il] && win <= 1024 && ntok >= 1;
                    if (mr_short_ok) {
                        for (int t = 0; t < ntok; ++t) {
                            const int p = mrow_host[(size_t)il * ntok + t].pos;
                            if (p < 0) { mr_short_ok = false; break; }
                            const int lo = std::max(0, p - win + 1);
                            const int nk = p - lo + 1;
                            if (nk > 512) { mr_short_ok = false; break; }
                            if (nk > mr_nk_max) mr_nk_max = nk;
                        }
                    }
                    auto launch = [&]<int CS>() {
                        if (ring9[il])
                            pr("attn_win", fz::attn_win_fused_ring9<3, 3, CS>(d.q, Q, nullptr, tab, nullptr, kvl[il], sinks, gate, 0, ntok,
                                                                               nh, nkvh, hd, h.rel_extent, win, kscale, att, 0, mr, win_skip_sg));
                        else if (mr_short_ok && mr_nk_max >= 1)
                            pr("attn_win", fz::attn_win_fused_short<512, CS>(d.q, Q, nullptr, tab, nullptr, kvl[il], sinks, gate, 0, ntok, nh,
                                                                             nkvh, hd, h.rel_extent, win, kscale, kmask[il], att, 0, mr, win_skip_sg, {}, mr_nk_max));
                        else
                            pr("attn_win", fz::attn_win_fused<3, 3, CS>(d.q, Q, nullptr, tab, nullptr, kvl[il], sinks, gate, 0, ntok, nh,
                                                                       nkvh, hd, h.rel_extent, win, kscale, kmask[il], att, 0, mr, win_skip_sg));
                    };
                    bool wide_win_done = false;
                    const bool is_r9 = ring9[il] != 0;
                    // Win #61B-1 unfused short fallback: strictly WGT in {128, 256} (never unfused WGT=512)
                    if (wide_attn_short_on && !dump.on() && !wpe.pe &&
                        ntok >= awns::M_MIN && ntok <= awns::M_MAX &&
                        hd == awns::HD && nkvh >= 1 && nkvh <= awns::NKVH_MAX && nh == nkvh * awns::G &&
                        win >= 1 && win <= awns::WIN_MAX && h.rel_extent >= 1 && h.rel_extent <= awns::EXT_MAX &&
                        std::isfinite(kscale) &&
                        (is_r9 ? (kvl[il] == swa9::RING)
                               : (awns::km_mask_ok(kmask[il]) && kvl[il] >= awns::PVB && (kvl[il] % awns::SG_SIZE) == 0)) &&
                        il < (int)swa_k_halves.size() && swa_k_halves[il] > 0 && swa_v_halves[il] > 0 &&
                        mrow_dev != nullptr && (size_t)il * (size_t)ntok + (size_t)ntok <= mrow_dev_count &&
                        (size_t)il * (size_t)ntok + (size_t)ntok <= mrow_host.size()) {
                        wide_win_done = try_run_wide_short_attn(il, ntok, nh, nkvh, hd, win, kscale, mr);
                    }
                    if (!wide_win_done && wide_cfg.swa_cs1 && wide_cfg.wide_attn_win && mrows && !dump.on() && !wpe.pe &&
                        !(mr_short_ok && mr_nk_max >= 1) && multi::wide_attn_win_rows(ntok, is_r9) &&
                        hd == awnw::HD && nkvh >= 1 && nkvh <= awnw::NKVH_MAX && nh == nkvh * awnw::G &&
                        win >= 1 && win <= awnw::WIN_MAX && h.rel_extent >= 1 && h.rel_extent <= awnw::EXT_MAX &&
                        std::isfinite(kscale) &&
                        (is_r9 ? (kvl[il] == swa9::RING)
                               : (awnw::km_mask_ok(kmask[il]) && kvl[il] >= awnw::PVB && (kvl[il] % awnw::SG_SIZE) == 0)) &&
                        conv_slot_floats >= awnw::PROD_ST_SLOT_F &&
                        il < (int)swa_k_halves.size() && swa_k_halves[il] > 0 && swa_v_halves[il] > 0 &&
                        q_floats >= (size_t)ntok * (size_t)nh * (size_t)awnw::HD &&
                        tab_floats >= (size_t)ntok * (size_t)nh * (size_t)h.rel_extent &&
                        sinks_floats >= (size_t)ntok * (size_t)nh &&
                        gate_floats >= (size_t)ntok * (size_t)nh * (size_t)awnw::HD &&
                        att_floats >= (size_t)ntok * (size_t)nh * (size_t)awnw::HD &&
                        mrow_dev != nullptr && (size_t)il * (size_t)ntok + (size_t)ntok <= mrow_dev_count &&
                        (size_t)il * (size_t)ntok + (size_t)ntok <= mrow_host.size()) {
                        const fz::SeqRow *mr_host_il = mrow_host.data() + (size_t)il * (size_t)ntok;
                        const int p_max = awnw::safe_pos_max(is_r9);
                        const int km_w = is_r9 ? 0 : kmask[il];
                        bool win_ok = swa_v_halves[il] >= (size_t)nkvh * (size_t)awnw::HD * (size_t)kvl[il];
                        for (int t = 0; t < ntok && win_ok; ++t) {
                            const fz::SeqRow &sr = mr_host_il[t];
                            if (sr.pos < 0 || sr.pos > p_max || !sr.Kc || !sr.Vc ||
                                (reinterpret_cast<uintptr_t>(sr.Kc) % awnw::ALIGN_HV16) != 0 ||
                                (reinterpret_cast<uintptr_t>(sr.Vc) % awnw::ALIGN_HV16) != 0) {
                                win_ok = false;
                                break;
                            }
                            size_t need_slots = is_r9 ? (size_t)swa9::RING : 0u;
                            if (!is_r9) {
                                const int lo = std::max(0, sr.pos - win + 1);
                                const uint64_t span = (uint64_t)sr.pos - (uint64_t)lo;
                                const uint64_t lo_s = (uint64_t)(lo & km_w);
                                const uint64_t hi_s = (uint64_t)(sr.pos & km_w);
                                const uint64_t ms = (span >= (uint64_t)km_w || lo_s > hi_s) ? (uint64_t)km_w : hi_s;
                                if (ms + 1u > (uint64_t)kvl[il]) { win_ok = false; break; }
                                need_slots = (size_t)(ms + 1u);
                            }
                            if (swa_k_halves[il] < need_slots * (size_t)nkvh * (size_t)awnw::HD) win_ok = false;
                        }
                        if (win_ok) {
                            awnw::Input in{};
                            in.Q = Q; in.tab = tab; in.sink = sinks; in.gate = gate; in.out = att;
                            in.mr = mr; in.mr_host = mr_host_il; in.mr_count = (size_t)ntok;
                            in.vld = kvl[il]; in.ntok = ntok; in.nh = nh; in.nkvh = nkvh; in.hd = hd;
                            in.ext = h.rel_extent; in.win = win; in.scale = kscale;
                            in.km = km_w; in.is_ring9 = is_r9; in.skip = win_skip_sg;
                            in.q_floats = q_floats; in.tab_floats = tab_floats; in.sink_floats = sinks_floats;
                            in.gate_floats = gate_floats; in.out_floats = att_floats;
                            in.k_slot_halves = swa_k_halves[il]; in.v_slot_halves = swa_v_halves[il];
                            in.st_slot_floats = conv_slot_floats;
                            std::optional<awnw::Plan> plan;
                            try { plan.emplace(awnw::Plan::make(in)); } catch (const std::exception &) { plan.reset(); }
                            if (plan.has_value()) {
                                pr("attn_win", awnw::launch_wide_attn_win_norm(d.q, *plan));
                                wide_win_done = true;
                            }
                        }
                    }
                    if (!wide_win_done) {
                        if (wide_cfg.swa_cs1 && ntok >= 9) launch.operator()<1>();
                        else launch.operator()<2>();
                    }
                    } // !wide_fused_attn_done
                } else {
#else
                if (win > 0)
                    pr("attn_win", fz::attn_win_fused<3, 3, 2>(d.q, Q, nullptr, tab, nullptr, kvl[il], sinks, gate, 0, ntok, nh, nkvh, hd,
                                                              h.rel_extent, win, kscale, kmask[il], att, 0, mr, win_skip_sg));
                else {
#endif
#ifdef INK_WIDE_MULTI
                    multi_note_attn(il, ntok);
                    pr("attn_pv_full", wide_flash_dec_same_on
                        ? fz::attn_flash_dec<3, 1, 1>(d.q, Q, nullptr, tab, Rc, f32(l.rel_bias), h.n_rel, nullptr, kvl[il], 0, ntok,
                                                      nh, nkvh, hd, h.rel_extent, kscale, pvpart, pml, mr_nblk, kmask[il], 0, mr)
                        : fz::attn_flash_dec<3, 1, 0>(d.q, Q, nullptr, tab, Rc, f32(l.rel_bias), h.n_rel, nullptr, kvl[il], 0, ntok,
                                                      nh, nkvh, hd, h.rel_extent, kscale, pvpart, pml, mr_nblk, kmask[il], 0, mr));
#else
                    pr("attn_pv_full", fz::attn_flash_dec<3, 1>(d.q, Q, nullptr, tab, Rc, f32(l.rel_bias), h.n_rel, nullptr, kvl[il], 0, ntok,
                                                               nh, nkvh, hd, h.rel_extent, kscale, pvpart, pml, mr_nblk, kmask[il], 0, mr));
#endif
                    pr("attn_pv_sum_full", fz::attn_flash_sum(d.q, pvpart, pml, mr_nblk, 0, ntok, nh, hd, sinks, gate, att, 0, nullptr, 0, 0, mr));
                }
            } else if (mrows) // (INK_MR_BATCH=0, or past the parts buffer) each row's attention as a one-token step of its sequence
                for (int t = 0; t < ntok; ++t) {
#ifdef INK_WIDE_MULTI
                    // A capacity overflow no longer serializes every full-attention row. Launch contiguous groups once,
                    // at t == 0; later iterations of this legacy loop only skip to their end. A row longer than the
                    // entire parts buffer keeps the existing 128-block chunked path below.
                    if (mr_batch && win == 0 && mr_nblk > 0 && (size_t)mr_nblk <= dec_cap) {
                        if (t == 0) {
                            const multi::FlashPlan fp = multi::plan_flash_groups(ntok, mr_nblk, dec_cap);
                            for (int gi = 0; gi < fp.group_count; ++gi) {
                                const multi::FlashGroup gr = multi::flash_group(fp, gi);
                                const int t0 = gr.first, gn = gr.rows;
                                multi_note_attn(il, gn);
                                const fz::SeqRow *mr = mrow_dev + (size_t)il * ntok + t0;
                                const float *Qg = Q + (size_t)t0 * nh * hd, *tg = tab + (size_t)t0 * nh * h.rel_extent;
                                const float *Rg = Rc + (size_t)t0 * nh * h.n_rel, *sg = sinks + (size_t)t0 * nh;
                                const float *gg = gate + (size_t)t0 * nh * hd;
                                float *ag = att + (size_t)t0 * nh * hd;
                                pr("attn_pv_full", wide_flash_dec_same_on
                                    ? fz::attn_flash_dec<3, 1, 1>(d.q, Qg, nullptr, tg, Rg, f32(l.rel_bias), h.n_rel, nullptr,
                                                                  kvl[il], 0, gn, nh, nkvh, hd, h.rel_extent, kscale, pvpart, pml,
                                                                  mr_nblk, kmask[il], 0, mr)
                                    : fz::attn_flash_dec<3, 1, 0>(d.q, Qg, nullptr, tg, Rg, f32(l.rel_bias), h.n_rel, nullptr,
                                                                  kvl[il], 0, gn, nh, nkvh, hd, h.rel_extent, kscale, pvpart, pml,
                                                                  mr_nblk, kmask[il], 0, mr));
                                pr("attn_pv_sum_full", fz::attn_flash_sum(d.q, pvpart, pml, mr_nblk, 0, gn, nh, hd, sg, gg, ag, 0,
                                                                           nullptr, 0, 0, mr));
                            }
                        }
                        continue;
                    }
#endif
#ifdef INK_WIDE_MULTI
                    if (win == 0) multi_note_attn(il, 1);
#endif
                    const fz::SeqRow &sr = mrow_host[(size_t)il * ntok + t];
                    const int p = sr.pos;
                    const float *Qt = Q + (size_t)t * nh * hd, *tt = tab + (size_t)t * nh * h.rel_extent, *sct = sinks + (size_t)t * nh;
                    const float *gt = gate + (size_t)t * nh * hd, *Rt = Rc + (size_t)t * nh * h.n_rel;
                    float *at = att + (size_t)t * nh * hd;
                    if (win > 0) {
#ifdef INK_WIDE_MULTI
                        if (ring9[il])
                            pr("attn_win", fz::attn_win_fused_ring9<3, 3, 2>(d.q, Qt, sr.Kc, tt, sr.Vc, kvl[il], sct, gt, p, 1, nh,
                                                                              nkvh, hd, h.rel_extent, win, kscale, at, 0, nullptr, win_skip_sg));
                        else
#endif
                        pr("attn_win", fz::attn_win_fused<3, 3, 2>(d.q, Qt, sr.Kc, tt, sr.Vc, kvl[il], sct, gt, p, 1, nh, nkvh, hd,
                                                                  h.rel_extent, win, kscale, kmask[il], at, 0, nullptr, win_skip_sg));
                        continue;
                    }
                    const int nblk = p / fz::PVB + 1;
                    if ((size_t)nblk > dec_cap) { // as a one-token step past the parts buffer: whole 128-block groups
                        const int cb = (int)(dec_cap / 128 * 128);
                        if (cb < 128) throw std::runtime_error("engine: the parts buffer holds less than 128 blocks a row");
                        for (int b0 = 0; b0 < nblk; b0 += cb) {
                            const int nbc = std::min(cb, nblk - b0);
                            pr("attn_pv_full", fz::attn_flash_dec<3, 4, 1>(d.q, Qt, sr.Kc, tt, Rt, f32(l.rel_bias), h.n_rel, sr.Vc, kvl[il],
                                                                          p, 1, nh, nkvh, hd, h.rel_extent, kscale, pvpart, pml, nbc,
                                                                          kmask[il], b0));
                            pr("attn_pv_sum_full", fz::attn_flash_sum(d.q, pvpart, pml, nbc, p, 1, nh, hd, sct, gt, at, b0, fst, b0 > 0,
                                                                      b0 + nbc < nblk));
                        }
                        continue;
                    }
                    pr("attn_pv_full", fz::attn_flash_dec<3, 1>(d.q, Qt, sr.Kc, tt, Rt, f32(l.rel_bias), h.n_rel, sr.Vc, kvl[il], p, 1,
                                                               nh, nkvh, hd, h.rel_extent, kscale, pvpart, pml, nblk, kmask[il]));
                    pr("attn_pv_sum_full", fz::attn_flash_sum(d.q, pvpart, pml, nblk, p, 1, nh, hd, sct, gt, at));
                }
#ifndef INK_WIDE_MULTI
            if (winf && !apwm18_done) {
#else
            if (winf) {
#endif
                const bool win_short = attn_win_short_ok(attn_short_on, pos0, ntok, win);
                const bool win_long_geom = !attn_win_short_ok(true, pos0, ntok, win);
                const bool use_awn = [&] {
                    if (win_short || !win_long_geom || !attn_win_norm_on) return false;
#ifdef INK_WIDE_MULTI
                    if (ring9[il]) return false;
#endif
                    if (pos0 < 0 || ntok < 1 || ntok > awn::NTOK_MAX || hd != awn::HD ||
                        nkvh < 1 || nkvh > awn::NKVH_MAX || nh != nkvh * awn::G ||
                        h.rel_extent < 1 || h.rel_extent > awn::EXT_MAX || win < 1 || win > awn::WIN_MAX ||
                        !std::isfinite(kscale) || !awn::km_mask_ok(kmask[il]) || kvl[il] < 16 || (kvl[il] % 16) != 0 ||
                        (int64_t)pos0 + (int64_t)(ntok - 1) > (int64_t)awn::safe_pos_max(awn::WG_LONG) ||
                        !Kc[il] || !Vc[il] ||
                        (reinterpret_cast<uintptr_t>(Kc[il]) % awn::ALIGN_HV16) != 0 ||
                        (reinterpret_cast<uintptr_t>(Vc[il]) % awn::ALIGN_HV16) != 0 ||
                        il >= (int)swa_k_halves.size() || il >= (int)swa_v_halves.size())
                        return false;
                    const int p_last = pos0 + ntok - 1;
                    const int lo_min = std::max(0, pos0 - win + 1);
                    const uint64_t span = (uint64_t)p_last - (uint64_t)lo_min;
                    const uint64_t lo_slot = (uint64_t)(lo_min & kmask[il]);
                    const uint64_t hi_slot = (uint64_t)(p_last & kmask[il]);
                    const uint64_t max_slot =
                        (span >= (uint64_t)kmask[il] || lo_slot > hi_slot) ? (uint64_t)kmask[il] : hi_slot;
                    const uint64_t need_slots = max_slot + 1u;
                    if (need_slots > (uint64_t)kvl[il]) return false;
                    const size_t q_need = (size_t)ntok * (size_t)nh * (size_t)awn::HD;
                    const size_t k_need = (size_t)need_slots * (size_t)nkvh * (size_t)awn::HD;
                    const size_t tab_need = (size_t)ntok * (size_t)nh * (size_t)h.rel_extent;
                    const size_t vt_need = (size_t)nkvh * (size_t)awn::HD * (size_t)kvl[il];
                    const size_t sk_need = (size_t)ntok * (size_t)nh;
                    if (q_floats < q_need || swa_k_halves[il] < k_need || tab_floats < tab_need ||
                        swa_v_halves[il] < vt_need || sinks_floats < sk_need || gate_floats < q_need ||
                        att_floats < q_need)
                        return false;
                    if (wpe.pe != nullptr) {
                        const size_t pe_cap = xdPe_u16 > 3 * xe_slot() ? xdPe_u16 - 3 * xe_slot() : 0;
                        const size_t pe_need = (size_t)3 * (size_t)wpe.cols * (size_t)wpe.mp;
                        if (wpe.t0 != 0 || wpe.m != ntok || !pe_shape_ok(wpe, ntok, nh * awn::HD) || pe_cap < pe_need)
                            return false;
                    }
                    return true;
                }();
                auto run_awn = [&]<int CS>() {
                    awn::Input in{};
                    in.Q = Q; in.K = Kc[il]; in.tab = tab; in.Vt = Vc[il];
                    in.sink = sinks; in.gate = gate; in.out = att; in.pe = wpe;
                    in.vld = kvl[il]; in.pos0 = pos0; in.ntok = ntok; in.nh = nh; in.nkvh = nkvh; in.hd = hd;
                    in.ext = h.rel_extent; in.win = win; in.scale = kscale; in.km = kmask[il];
                    in.skip = win_skip_sg; in.cs = CS; in.arm = awn::Arm::LONG_NORM;
                    in.q_floats = q_floats; in.k_halves = swa_k_halves[il]; in.tab_floats = tab_floats;
                    in.vt_halves = swa_v_halves[il]; in.sink_floats = sinks_floats; in.gate_floats = gate_floats;
                    in.out_floats = att_floats;
                    in.pe_halfwords = wpe.pe ? (xdPe_u16 > 3 * xe_slot() ? xdPe_u16 - 3 * xe_slot() : 0) : 0;
                    const awn::Plan plan = awn::Plan::make(in);
                    pr("attn_win", awn::launch_geom<awn::WG_LONG, CS>(d.q, plan));
                };
                if (ntok <= 2) {
                    if (win_short)
                        pr("attn_win", fz::attn_win_fused_short<512, 2>(d.q, Q, Kc[il], tab, Vc[il], kvl[il], sinks, gate, pos0, ntok, nh, nkvh, hd,
                                                                        h.rel_extent, win, kscale, kmask[il], att, 0, nullptr, win_skip_sg, wpe));
                    else if (use_awn)
                        run_awn.operator()<2>();
                    else
                        pr("attn_win", fz::attn_win_fused<3, 3, 2>(d.q, Q, Kc[il], tab, Vc[il], kvl[il], sinks, gate, pos0, ntok, nh, nkvh, hd,
                                                                   h.rel_extent, win, kscale, kmask[il], att, 0, nullptr, win_skip_sg, wpe));
                } else {
                    if (win_short)
                        pr("attn_win", fz::attn_win_fused_short<512, 1>(d.q, Q, Kc[il], tab, Vc[il], kvl[il], sinks, gate, pos0, ntok, nh, nkvh, hd,
                                                                        h.rel_extent, win, kscale, kmask[il], att, 0, nullptr, win_skip_sg, wpe));
                    else if (use_awn)
                        run_awn.operator()<1>();
                    else
                        pr("attn_win", fz::attn_win_fused<3, 3, 1>(d.q, Q, Kc[il], tab, Vc[il], kvl[il], sinks, gate, pos0, ntok, nh, nkvh, hd,
                                                                   h.rel_extent, win, kscale, kmask[il], att, 0, nullptr, win_skip_sg, wpe));
                }
                if (wpe.pe) pe_rows += ntok;
            }
            // baseline v4, layers without a window: steps of >= flash_min tokens in one launch (bench_attn card 3, 100K keys
            // x 256 rows: 33.5 -> 23.1 ms against scores + softmax + P.V; 128 rows 17.9 -> 14.9 with <4,3,2>). Lean VAR 1052
            // keeps Q rows at constant offsets, exponentials as local block loads and each sub-group's own rows' maxima.
            // lq0 was fixed before the products: attention, wo, MoE, logits and both convolution tails all use that
            // same suffix. !mg[3] is in live_spec, guarding a final application inside a loop core.
            const size_t lqo = (size_t)lq0 * nh_a * hd;
            const float *lQ = Q + lqo, *lRc = Rc + (size_t)lq0 * nh_a * h.n_rel, *lsk = sinks + (size_t)lq0 * nh + sink_off_a, *lgt = gate + lqo;
            float *lat = att + lqo;
            const int app47_nblk = app47_flash_dec_blocks(App47FlashDecArgs{
                .enabled = app47_flash_dec && flash_dec, .tile = fl_tile, .split = split(), .mrows = mrows, .shard_S = shard_S,
                .pos0 = pos0, .ntok = ntok, .lq0 = lq0, .dec_cap = dec_cap,
                .have_parts = pvpart != nullptr && pml != nullptr, .pe_active = wpe.pe != nullptr, .pvb = fz::PVB});
            if (app47_nblk) {
                // The proven eight-row suffix split reuses the existing parts and fold kernels (attn_flash_dec<3, 8, 1> is
                // launch_dec's 8-row instantiation) and their exact bias, cache and output arguments. The planner rejects PE
                // output, so pe_rows stays on the incumbent path.
                pr("attn_pv_full", fz::attn_flash_dec<3, 8, 1>(d.q, lQ, Kc[il], nullptr, lRc, f32(l.rel_bias), h.n_rel, Vc[il], kvl[il],
                                                               pos0 + lq0, ntok - lq0, nh_a, nkvh_a, hd, h.rel_extent, kscale, pvpart, pml,
                                                               app47_nblk, kmask[il]));
                pr("attn_pv_sum_full", fz::attn_flash_sum(d.q, pvpart, pml, app47_nblk, pos0 + lq0, ntok - lq0, nh_a, hd,
                                                          lsk, lgt, lat, 0, nullptr, 0, 0, nullptr, {}, sink_stride_a));
            } else if (fl_tile && flash_lean)
                pr("attn_flash_full", fz::attn_flash_tile<8, 3, 1, 1052>(d.q, lQ, Kc[il], lRc, f32(l.rel_bias), h.n_rel, lsk, Vc[il], kvl[il],
                                                                     pos0 + lq0, ntok - lq0, nh_a, nkvh_a, hd, h.rel_extent, kscale, lgt, lat,
                                                                     kmask[il], sink_stride_a));
            else if (fl_tile)
                pr("attn_flash_full", fz::attn_flash_tile<8, 3, 1, 4>(d.q, lQ, Kc[il], lRc, f32(l.rel_bias), h.n_rel, lsk, Vc[il], kvl[il],
                                                                  pos0 + lq0, ntok - lq0, nh_a, nkvh_a, hd, h.rel_extent, kscale, lgt, lat,
                                                                  kmask[il], sink_stride_a));
            // windowed layers, prompt tiles: scores, softmax and P.V in one launch, the scores in local memory (attn_win_tile,
            // the three kernels' values; INK_WIN_TILE=0: those kernels)
            const bool wtile = !mrows && tiles && win > 0 && !winf && fz::win_tile_mt() > 0;
            if (wtile) {
                const int mt = fz::win_tile_mt(), span = (win + mt + 14 + 15) / 16 * 16;
                auto go = [&]<int MT>() {
                    // the scores in P: as many query blocks per launch as P holds slices for
                    const int nqb = (ntok + MT - 1) / MT;
                    const size_t slice = (size_t)MT * 3 * span * nkvh, pfl = p_floats;
                    const int per = (int)std::max<size_t>(1, pfl / slice);
                    if (pfl < slice) throw std::runtime_error("engine: P too small for attn_win_tile");
                    for (int qb0 = 0; qb0 < nqb; qb0 += per)
                        pr("attn_win_tile", fz::attn_win_tile<MT, 3>(d.q, Q, Kc[il], Rc, f32(l.rel_bias), h.n_rel, sinks, Vc[il],
                                                                           kvl[il], pos0, ntok, nh, nkvh, hd, h.rel_extent, win, kscale,
                                                                           gate, att, kmask[il], span, P, qb0, std::min(per, nqb - qb0)));
                };
                if (mt == 8) go.template operator()<8>();
                else go.template operator()<4>();
            }
            for (int q0 = 0; q0 < (mrows || winf || fl_tile || wtile ? 0 : ntok); q0 += prow) {
                const int nc = std::min(prow, ntok - q0), qp = pos0 + q0;
                const float *Qc = Q + (size_t)q0 * nh_a * hd, *gc = gate + (size_t)q0 * nh_a * hd, *sc = sinks + (size_t)q0 * nh + sink_off_a;
                const float *tc = tab + (size_t)q0 * nh_a * h.rel_extent;
                float *ac = att + (size_t)q0 * nh_a * hd;
                // prompt tiles of layers without a window (INK_TILE_SM=0 off): the scores also give their maxima per 16
                // keys, the softmax keeps exponentials and 1 / total, P.V multiplies as it reads: P is read and written
                // twice instead of five times (the same values as the normalizing softmax)
                const bool tsm = tiles && tile_sm && win == 0;
                // prompt score tiles: 4 sub-groups per work-group for layers without a window, 8 for the windowed ones
                // (bench_attn card 3: full 100K x 64 3,323 -> 3,209 us, 3K x 512 856 -> 818; windowed 464 vs 558 with 4)
                // layers without a window, steps below the fused tile: scores inside attn_flash_dec (the relative-bias
                // table when the step has no tiles, else Rc and rel_bias as attn_flash_tile)
                const bool fdec = fl && flash_dec;
                if (fdec) {
                } else if (tiles && win == 0)
                    pr("attn_scores_full", fz::attn_scores_tile<8, 3, 4>(d.q, Qc, Kc[il], Rc + (size_t)q0 * nh * h.n_rel, f32(l.rel_bias),
                                                                        h.n_rel, qp, nc, nh, nkvh, hd, h.rel_extent, win, kscale, P, ldp,
                                                                        kmask[il], tsm ? wmax : nullptr, nsgmax));
                else if (tiles)
                    pr(swa ? "attn_scores" : "attn_scores_full", fz::attn_scores_tile<8, 3, 8>(d.q, Qc, Kc[il], Rc + (size_t)q0 * nh * h.n_rel,
                                                                                             f32(l.rel_bias), h.n_rel, qp, nc, nh, nkvh, hd,
                                                                                             h.rel_extent, win, kscale, P, ldp, kmask[il],
                                                                                             tsm ? wmax : nullptr, nsgmax));
                else if (share && win == 0 && q0 == 0 && nc == ntok)
                    pr("attn_scores_full", fz::attn_scores_gt<3, 4>(d.q, Qc, Kc[il], tc, qp, nc, nh, nkvh, hd, h.rel_extent, kscale, P, ldp,
                                                                    wmax, nsgmax, kmask[il]));
                else if (fast)
                    pr(swa ? "attn_scores" : "attn_scores_full", fz::attn_scores_g<3>(d.q, Qc, Kc[il], tc, qp, nc, nh, nkvh, hd, h.rel_extent,
                                                                                      win, kscale, P, ldp, wmax, nsgmax, kmask[il]));
                else
                    pr(swa ? "attn_scores" : "attn_scores_full", fz::attn_scores(d.q, Qc, Kc[il], tc, qp, nc, nh, nkvh, hd, h.rel_extent, win,
                                                                                 kscale, P, ldp, kmask[il]));
                const bool pex = tsm && pv_exp;
                if (fl) { // baseline v4: block parts (maximum, sum, P.V) then the blocks folded in order, 16 or pv_rows rows at a time
                    const int pst = fdec ? dec_rows : tiles ? pv_rows : 16;
                    for (int c0 = 0; c0 < nc; c0 += pst) {
                        const int nt = std::min(pst, nc - c0), p0 = qp + c0, nblk = (p0 + nt - 1) / fz::PVB + 1;
                        const float *Pc = P + (size_t)c0 * nh_a * ldp;
                        const float *Qd = Qc + (size_t)c0 * nh_a * hd, *td = tiles ? nullptr : tc + (size_t)c0 * nh_a * h.rel_extent;
                        const float *Rd = Rc + (size_t)(q0 + c0) * nh_a * h.n_rel;
                        // Checks use the exact live-row specialization: padded rows otherwise run the score and P.V loops too.
                        // Each live row keeps attn_flash_dec's arithmetic and block order (VAR 1: exponentials computed once).
                        auto launch_dec = [&]<int NT>(int nbc, int b0) {
                            pr("attn_pv_full", fz::attn_flash_dec<3, NT, 1>(d.q, Qd, Kc[il], td, Rd, f32(l.rel_bias), h.n_rel, Vc[il], kvl[il],
                                                                           p0, nt, nh_a, nkvh_a, hd, h.rel_extent, kscale, pvpart, pml, nbc, kmask[il], b0));
                        };
                        auto launch_dec_rows = [&](int nbc, int b0) {
                            switch (nt) {
                            case 1: launch_dec.operator()<4>(nbc, b0); break;
                            case 2: launch_dec.operator()<2>(nbc, b0); break;
                            case 3: launch_dec.operator()<3>(nbc, b0); break;
                            case 4: launch_dec.operator()<4>(nbc, b0); break;
                            case 5: launch_dec.operator()<5>(nbc, b0); break;
                            case 6: launch_dec.operator()<6>(nbc, b0); break;
                            case 7: launch_dec.operator()<7>(nbc, b0); break;
                            default: launch_dec.operator()<8>(nbc, b0); break; // 8 rows, or two groups of a 9-16-row step
                            }
                        };
                        // (cache sharing, above; a pipelined read's steps, pull false, take the owner's own whole cache with copies, the
                        // same values: shard_attn needs the engines' buffers, which the pipeline is using; moved positions
                        // are not on the owner, so those steps still go to shard_attn, which refuses them)
                        if (fdec && shard_S > 0 && (pull || !shard_copy) && !h.swa[il] && p0 >= shard_S + h.rel_extent) {
                            shard_attn(il, l, Qd, td, Rd, sc + (size_t)c0 * nh, gc + (size_t)c0 * nh * hd, ac + (size_t)c0 * nh * hd,
                                       p0, nt, nblk, kscale);
                            continue;
                        }
                        if (fdec && (size_t)nt * nblk > dec_cap) { // chunks of whole 128-block groups (dec_mem above)
                            const int cb = (int)(dec_cap / nt / 128 * 128);
                            if (cb < 128) throw std::runtime_error("engine: the parts buffer holds less than 128 blocks a row");
                            for (int b0 = 0; b0 < nblk; b0 += cb) {
                                const int nbc = std::min(cb, nblk - b0);
                                const bool last = b0 + nbc >= nblk; // (the final fold writes out: its parts too)
                                launch_dec_rows(nbc, b0);
                                pr("attn_pv_sum_full", fz::attn_flash_sum(d.q, pvpart, pml, nbc, p0, nt, nh_a, hd, sc + (size_t)c0 * nh,
                                                                          gc + (size_t)c0 * nh_a * hd, ac + (size_t)c0 * nh_a * hd, b0, fst, b0 > 0,
                                                                          b0 + nbc < nblk, nullptr, last ? wpe_at(q0 + c0) : PeOut{}, sink_stride_a));
                                if (last && wpe.pe) pe_rows += nt;
                            }
                            continue;
                        }
                        if (fdec && nt == 1)
                            pr("attn_pv_full", fz::attn_flash_dec<3, 1>(d.q, Qd, Kc[il], td, Rd, f32(l.rel_bias), h.n_rel, Vc[il], kvl[il], p0, nt,
                                                                       nh_a, nkvh_a, hd, h.rel_extent, kscale, pvpart, pml, nblk, kmask[il]));
                        else if (fdec) launch_dec_rows(nblk, 0);
                        else if (nt == 1) pr("attn_pv_full", fz::attn_flash_part<3, 1>(d.q, Pc, ldp, Vc[il], kvl[il], p0, nt, nh_a, nkvh_a, hd, pvpart, pml,
                                                                                nblk, kmask[il]));
                        else pr("attn_pv_full", fz::attn_flash_part<3, 4>(d.q, Pc, ldp, Vc[il], kvl[il], p0, nt, nh_a, nkvh_a, hd, pvpart, pml,
                                                                        nblk, kmask[il]));
                        pr("attn_pv_sum_full", fz::attn_flash_sum(d.q, pvpart, pml, nblk, p0, nt, nh_a, hd, sc + (size_t)c0 * nh,
                                                                  gc + (size_t)c0 * nh_a * hd, ac + (size_t)c0 * nh_a * hd, 0, nullptr, 0, 0,
                                                                  nullptr, wpe_at(q0 + c0), sink_stride_a));
                        if (wpe.pe) pe_rows += nt;
                    }
                    continue;
                }
#ifndef INK_WIDE_MULTI
                if (tp2_full_app) throw std::runtime_error("engine: tp2_full_app requires flash attention");
#endif
                if (fast || tsm) pr(swa ? "attn_softmax" : "attn_softmax_full", fz::attn_softmax_sum(d.q, sc, wmax, nsgmax, qp, nc, nh, win, P, ldp, pinv,
                                                                                                   pex ? pmaxb : nullptr));
                else pr(swa ? "attn_softmax" : "attn_softmax_full", fz::attn_softmax_norm(d.q, sc, qp, nc, nh, win, P, ldp));
                // P.V in the block order (fused.hpp attn_pv_bo_part): the tiles for chunks of >= 64 tokens (but past 32K keys
                // only from 128, bench_attn 100K x 64 tokens: tiles 6.4 ms, split by blocks 4.6); else 16 tokens at a time,
                // through the tiles split by key blocks (prompt steps; 100K x 16: 6.6 -> 1.4 ms) or the block kernels
                // (writing steps), then the blocks' sum
                if (tiles && nc >= 64 && (nc >= 128 || win > 0 || qp + nc <= 32768)) {
                    // 4 queries x 3 heads per work-group, 2 channels per lane (bench_attn card 3, the same bits: 31K x 176
                    // 5,530 -> 3,273 us, 3K x 512 1,132 -> 802, windowed 31K x 512 497 -> 355)
                    // pv_exp: the 4 sub-groups share the exponentials (each computes 3 of the 12 rows; bench_attn BENCH_PVEX card 3,
                    // softmax + P.V at 100K x 256 rows 21,239 -> 16,058 us, 31K 6,578 -> 4,883; the same bits)
                    if (pex)
                        pr("attn_pv_full", fz::attn_pv_tile_xs<4, 3, 2>(d.q, P, ldp, Vc[il], kvl[il], qp, nc, nh, nkvh, hd, win, gc, ac, kmask[il],
                                                                        pinv, pmaxb));
                    else
                        pr(swa ? "attn_pv" : "attn_pv_full", fz::attn_pv_tile<4, 3, 2>(d.q, P, ldp, Vc[il], kvl[il], qp, nc, nh, nkvh, hd, win, gc,
                                                                                       ac, kmask[il], tsm ? pinv : nullptr));
                    continue;
                }
                const int pstep = tiles ? pv_rows : 16;
                for (int c0 = 0; c0 < nc; c0 += pstep) {
                    const int nt = std::min(pstep, nc - c0), p0 = qp + c0;
                    const int lo0 = win > 0 ? std::max(0, p0 - win + 1) : 0, nblk = (p0 + nt - 1) / fz::PVB - lo0 / fz::PVB + 1;
                    if (tiles && pex)
                        pr("attn_pv_full", fz::attn_pv_tile_part<4, 3, 4, true>(d.q, P + (size_t)c0 * nh * ldp, ldp, Vc[il], kvl[il], p0, nt, nh,
                                                                                nkvh, hd, win, pvpart, nblk, kmask[il], pinv + (size_t)c0 * nh,
                                                                                pmaxb + (size_t)c0 * nh));
                    else if (tiles)
                        // 4 channels per lane (100K x 16: 1,687 -> 1,474 us, the same bits); pv_rows rows per launch (100K: 48
                        // rows in one launch 4 x 1,474 -> 4,870 us per 64 rows)
                        pr(swa ? "attn_pv" : "attn_pv_full", fz::attn_pv_tile_part<4, 3, 4>(d.q, P + (size_t)c0 * nh * ldp, ldp, Vc[il], kvl[il],
                                                                                          p0, nt, nh, nkvh, hd, win, pvpart, nblk, kmask[il],
                                                                                          tsm ? pinv + (size_t)c0 * nh : nullptr));
                    else if (share && nt >= 2 && win == 0) // windowed: too few blocks per launch (31K checks 15 -> 29 us)
                        pr(swa ? "attn_pv" : "attn_pv_full", fz::attn_pv_bo_part_t<3, 4>(d.q, P + (size_t)c0 * nh * ldp, ldp, Vc[il], kvl[il], p0,
                                                                                       nt, nh, nkvh, hd, win, pvpart, nblk,
                                                                                       pinv + (size_t)c0 * nh, kmask[il]));
                    else
                        pr(swa ? "attn_pv" : "attn_pv_full", fz::attn_pv_bo_part<3>(d.q, P + (size_t)c0 * nh * ldp, ldp, Vc[il], kvl[il], p0,
                                                                                  nt, nh, nkvh, hd, win, pvpart, nblk, fast ? pinv : nullptr,
                                                                                  kmask[il]));
                    pr(swa ? "attn_pv_sum" : "attn_pv_sum_full", fz::attn_pv_bo_sum(d.q, pvpart, nblk, p0, nt, nh, hd, win,
                                                                                    gc + (size_t)c0 * nh * hd, ac + (size_t)c0 * nh * hd));
                }
            }
            // Only rows lq0.. survive app 47. Keep the original ntok for product-family dispatch: pruning changes
            // row counts and pointers, never the arithmetic family selected by the unpruned step.
            const int an = ntok - lq0;
            const size_t ao = (size_t)lq0 * E;
            n_tok = an;
            out_q0 = lq0;
#ifdef INK_WIDE_MULTI
            rs.finish(); // queue the tight-ring commit before wo and before the next application reuses staging
#endif
            // wo, post conv (inkling2.cpp:595-597), then block start or residual (inkling2.cpp:600-605)
            const bool bstart = ip % h.res_block == 0;
            const fz::SeqRow *mr = mrows ? mrow_dev + (size_t)il * ntok : nullptr;
#ifndef INK_WIDE_MULTI
            if (tp2_full_app) {
                const int cols_a = nh_a * hd;
                if (l.wo.kind != K_Q8_0E || (int)l.wo.t->ne[0] != cols_a || (int)l.wo.t->rows() != E)
                    throw std::runtime_error("engine: tp2_full_app: unexpected attn_output layout");
                const float *att_a = att + (size_t)lq0 * cols_a;
                const size_t act_f = act_e_bytes / sizeof(float);
                if (ao > act_f || (size_t)an * (size_t)E > act_f - ao)
                    throw std::runtime_error("engine: tp2_full_app: activation buffer extent too small");
                if (ntok <= SB_MAX) {
                    const size_t y_cap = (size_t)SB_MAX * (size_t)E;
                    if (an == 1) {
                        const size_t att_off = (size_t)lq0 * (size_t)cols_a;
                        const size_t att_rem_b = (att_off <= att_floats ? (att_floats - att_off) : 0u) * sizeof(float);
                        if (!try_run_xdp_wo_m1<false>(l.wo, att_a, att_rem_b, tp2_y_local, y_cap * sizeof(float)) &&
                            !try_run_xdr2_wo_m1<false>(l.wo, att_a, att_rem_b, tp2_y_local, y_cap * sizeof(float))) {
                            xd::EJobs jb{};
                            xd::ejob_add(jb, l.wo.p, E, reinterpret_cast<const uint16_t *>(att_a), tp2_y_local, E, xd::EK_Q8);
                            pr(wlabel(l.wo), xd::dgroupej<1, 128, true, true>(d.q, jb, cols_a, 1));
                        }
                    } else {
                        const bool tp2_wpe_ok = wpe.pe != nullptr && pe_rows == ntok && lq0 == 0 && an == ntok;
                        uint16_t *pe_wo = xdPe + 3 * xe_slot();
                        if (!tp2_wpe_ok) split_e(att_a, cols_a, an, pe_wo);
                        const size_t pe_slot_bytes =
                            xdPe_u16 > 3 * xe_slot() ? std::min(xe_slot(), xdPe_u16 - 3 * xe_slot()) * sizeof(uint16_t) : 0;
                        if (try_run_xdp_wo_m28(l.wo, an, tp2_wpe_ok, pe_wo, pe_slot_bytes, tp2_y_local, y_cap * sizeof(float))) {
                        } else if (xdm28_on && l.wo.w_bytes > 0) {
                            q6c::JobSpec js{};
                            js.w = l.wo.p; js.w_bytes = l.wo.w_bytes; js.kind = xd::EK_Q8; js.rows = E;
                            js.p = pe_wo; js.p_bytes = pe_slot_bytes;
                            js.y = tp2_y_local; js.y_bytes = y_cap * sizeof(float); js.ldy = E;
                            run_xdm28_jobs<false>(wlabel(l.wo), &js, 1, cols_a, an);
                        } else {
                            xd::EJobs jb{};
                            xd::ejob_add(jb, l.wo.p, E, pe_wo, tp2_y_local, E, xd::EK_Q8);
                            run_ej(wlabel(l.wo), jb, cols_a, an);
                        }
                    }
                    const int buf = tp2m::next_exchange_slot(tp2_exch_idx);
                    const size_t n_elems = (size_t)an * (size_t)E;
                    const size_t vec_b = n_elems * sizeof(float);
                    d.q.memcpy(tp2->h_y[tp2_rank][buf].data(), tp2_y_local, vec_b);
                    tp2_sync();
                    tp2->bar.arrive("tp: peer aborted during full-attn wo exchange");
                    if (tp2_world == 2) {
                        d.q.memcpy(tp2_y_peer, tp2->h_y[tp2_rank ^ 1][buf].data(), vec_b);
                        tp2m::AddConvTailSpec ats{};
                        ats.y_a = (tp2_rank == 0) ? tp2_y_local : tp2_y_peer;
                        ats.y_a_cap = y_cap;
                        ats.y_b = (tp2_rank == 0) ? tp2_y_peer : tp2_y_local;
                        ats.y_b_cap = y_cap;
                        ats.st_in = st_in;
                        ats.st_in_cap = conv_slot_floats;
                        ats.st_out = st_out;
                        ats.st_out_cap = conv_slot_floats;
                        ats.cw = f32(l.attn_post_conv);
                        ats.cw_cap = wo_conv_w_floats[ip];
                        ats.fi = bstart ? nullptr : (inpSA + ao);
                        ats.fi_cap = bstart ? 0u : (act_f - ao);
                        ats.ffn_out = attn_out + ao;
                        ats.ffn_out_cap = act_f - ao;
                        ats.out = bstart ? nullptr : (ffn_inp + ao);
                        ats.out_cap = bstart ? 0u : (act_f - ao);
                        if (st_tok && an > 1) {
                            const size_t stk_off = (size_t)il * (size_t)conv_n;
                            ats.st_tok = st_tok;
                            ats.st_tok_cap = cst_floats > stk_off ? (cst_floats - stk_off) : 0u;
                            ats.sst = sst;
                        }
                        ats.off = 2 * kd;
                        ats.E = E;
                        ats.ntok = an;
                        ats.scale = fz::conv_scale(false);
                        const tp2m::AddConvTailPlan atp = tp2m::AddConvTailPlan::make(ats);
                        pr("tp2_attn_tail", tp2m::launch_add_conv_tail(d.q, atp));
                    } else {
                        const float *sum_src = nullptr;
                        if (tp_shared_sum_on && n_elems >= tp2m::SHARED_SUM_MIN) {
                            size_t lo = 0, hi = 0;
                            tp2m::partition_range_16(n_elems, tp2_rank, tp2_world, lo, hi);
                            if (hi > lo) {
                                tp2m::reduce_sum_f32_4(tp2->h_y[0][buf].data() + lo, tp2->h_y[1][buf].data() + lo,
                                                       tp2->h_y[2][buf].data() + lo, tp2->h_y[3][buf].data() + lo,
                                                       tp2->h_sum_shared[buf].data() + lo, hi - lo);
                            }
                            tp2->bar.arrive("tp: peer aborted during full-attn wo shared reduce");
                            sum_src = tp2->h_sum_shared[buf].data();
                        } else {
                            tp2m::reduce_sum_f32_4(tp2->h_y[0][buf].data(), tp2->h_y[1][buf].data(),
                                                   tp2->h_y[2][buf].data(), tp2->h_y[3][buf].data(),
                                                   tp2->h_sum[tp2_rank][buf].data(), n_elems);
                            sum_src = tp2->h_sum[tp2_rank][buf].data();
                        }
                        d.q.memcpy(tp2_y_peer, sum_src, vec_b);
                        tp2m::ConvTailSpec cts{};
                        cts.moe_sum = tp2_y_peer;
                        cts.moe_sum_cap = y_cap;
                        cts.st_in = st_in;
                        cts.st_in_cap = conv_slot_floats;
                        cts.st_out = st_out;
                        cts.st_out_cap = conv_slot_floats;
                        cts.cw = f32(l.attn_post_conv);
                        cts.cw_cap = wo_conv_w_floats[ip];
                        cts.fi = bstart ? nullptr : (inpSA + ao);
                        cts.fi_cap = bstart ? 0u : (act_f - ao);
                        cts.ffn_out = attn_out + ao;
                        cts.ffn_out_cap = act_f - ao;
                        cts.out = bstart ? nullptr : (ffn_inp + ao);
                        cts.out_cap = bstart ? 0u : (act_f - ao);
                        if (st_tok && an > 1) {
                            const size_t stk_off = (size_t)il * (size_t)conv_n;
                            cts.st_tok = st_tok;
                            cts.st_tok_cap = cst_floats > stk_off ? (cst_floats - stk_off) : 0u;
                            cts.sst = sst;
                        }
                        cts.off = 2 * kd;
                        cts.E = E;
                        cts.ntok = an;
                        cts.scale = fz::conv_scale(false);
                        pr("tp2_attn_tail", tp2m::launch_conv_tail(d.q, tp2m::ConvTailPlan::make(cts)));
                    }
                } else {
                    const size_t ob_f = ob_bytes / sizeof(float);
                    if (ao > ob_f || (size_t)an * (size_t)E > ob_f - ao ||
                        ao > tp2_moe_floats || (size_t)an * (size_t)E > tp2_moe_floats - ao)
                        throw std::runtime_error("engine: tp2_full_app: prefill ob/moe buffer extent too small");
                    mm(l.wo, att_a, ob + ao, an, ntok);
                    for (int p0 = 0; p0 < an; p0 += tp2m::PF_CHUNK) {
                        const int pn = std::min(tp2m::PF_CHUNK, an - p0);
                        const int buf = tp2m::next_exchange_slot(tp2_exch_idx);
                        const size_t p_off = (size_t)p0 * (size_t)E;
                        const size_t p_elems = (size_t)pn * (size_t)E;
                        const size_t p_bytes = p_elems * sizeof(float);
                        d.q.memcpy(tp2->h_y_pf[tp2_rank][buf].data(), ob + ao + p_off, p_bytes);
                        tp2_sync();
                        tp2->bar.arrive("tp: peer aborted during full-attn prefill wo exchange");
                        if (tp2_world == 2) {
                            d.q.memcpy(moe + ao + p_off, tp2->h_y_pf[tp2_rank ^ 1][buf].data(), p_bytes);
                        } else {
                            size_t lo = 0, hi = 0;
                            tp2m::partition_range_16(p_elems, tp2_rank, tp2_world, lo, hi);
                            if (hi > lo) {
                                tp2m::reduce_sum_f32_4(tp2->h_y_pf[0][buf].data() + lo, tp2->h_y_pf[1][buf].data() + lo,
                                                       tp2->h_y_pf[2][buf].data() + lo, tp2->h_y_pf[3][buf].data() + lo,
                                                       tp2->h_sum_pf[buf].data() + lo, hi - lo);
                            }
                            tp2->bar.arrive("tp: peer aborted during full-attn prefill wo reduce");
                            d.q.memcpy(ob + ao + p_off, tp2->h_sum_pf[buf].data(), p_bytes);
                        }
                    }
                    if (tp2_world == 2) {
                        tp2m::AddInPlaceSpec ais{};
                        ais.dst = ob + ao;
                        ais.dst_cap = ob_f - ao;
                        ais.peer = moe + ao;
                        ais.peer_cap = tp2_moe_floats - ao;
                        ais.count = (size_t)an * (size_t)E;
                        ais.swap_order = (tp2_rank == 1);
                        const tp2m::AddInPlacePlan aip_p = tp2m::AddInPlacePlan::make(ais);
                        pr("tp2_attn_add", tp2m::launch_add_inplace(d.q, aip_p));
                    }
                    tp2m::ConvTailLargeSpec ctl{};
                    ctl.moe_sum = ob + ao;
                    ctl.moe_sum_cap = ob_f - ao;
                    ctl.st_in = st_in;
                    ctl.st_in_cap = conv_slot_floats;
                    ctl.st_out = st_out;
                    ctl.st_out_cap = conv_slot_floats;
                    ctl.cw = f32(l.attn_post_conv);
                    ctl.cw_cap = wo_conv_w_floats[ip];
                    ctl.fi = bstart ? nullptr : (inpSA + ao);
                    ctl.fi_cap = bstart ? 0u : (act_f - ao);
                    ctl.ffn_out = attn_out + ao;
                    ctl.ffn_out_cap = act_f - ao;
                    ctl.out = bstart ? nullptr : (ffn_inp + ao);
                    ctl.out_cap = bstart ? 0u : (act_f - ao);
                    if (st_tok && an > 1) {
                        const size_t stk_off = (size_t)il * (size_t)conv_n;
                        ctl.st_tok = st_tok;
                        ctl.st_tok_cap = cst_floats > stk_off ? (cst_floats - stk_off) : 0u;
                        ctl.sst = sst;
                    }
                    ctl.off = 2 * kd;
                    ctl.E = E;
                    ctl.ntok = an;
                    ctl.scale = fz::conv_scale(false);
                    const tp2m::ConvTailLargePlan ctl_p = tp2m::ConvTailLargePlan::make(ctl);
                    pr("tp2_attn_tail", tp2m::launch_conv_tail_large(d.q, ctl_p));
                }
            } else {
#endif
            // INK_WO_TAIL (wo_tail_at): one token through xd::wo_q8; 2: with attn_tail's values (states at attn_tail's 2 kd)
            const int wot = wo_tail_at(l.wo, l.attn_post_conv, ntok, an);
            if (ntok == 1 && !(wo_said_mask & (1u << wot))) { // once per distinct actual mode on this engine
                wo_said_mask |= (uint8_t)(1u << wot);
                std::fprintf(stderr, "[wo] card %d: INK_WO_TAIL=%d, one-token attention output: %s\n", d.index, wo_tail,
                             wot == 2   ? "xd::wo_q8 with the convolution tail inside (no attn_tail launch)"
                             : wot == 1 ? (wo_tail == 2 ? "xd::wo_q8, then attn_tail (an INK_NO_FMA build: 2 runs as 1)"
                                                        : "xd::wo_q8, then attn_tail")
                                        : "mm + attn_tail");
            }
            // INK_WO_MR_PE / _TAIL (wo_mr_at): the parts from the attention when it wrote every row's (else the split), the
            // tail inside the product (else attn_tail after it)
            const bool wmr = wot == 0 && wo_mr_at(l.wo, l.attn_post_conv, ntok, an, false);
            const bool wpe_ok = wmr && wpe.pe && pe_rows == ntok;
            const bool wtl = wmr && wo_mr_tail && wo_mr_at(l.wo, l.attn_post_conv, ntok, an, true);
            if (wmr) {
                const int md = (wpe.pe ? 1 : 0) | (wpe_ok ? 2 : 0) | (wtl ? 4 : 0);
                if (!(wo_mr_said & (1u << md))) { // once per distinct actual mode on this engine
                    wo_mr_said |= (uint8_t)(1u << md);
                    std::fprintf(stderr, "[wo] card %d: INK_WO_MR_PE=%d INK_WO_MR_TAIL=%d, %d-token attention output: %s, %s\n", d.index,
                                 (int)wo_mr_pe, (int)wo_mr_tail, ntok,
                                 wpe_ok    ? "PE parts from the attention (no split)"
                                 : wpe.pe ? "PE parts from the attention incomplete: split"
                                           : "split",
                                 wtl ? "dgroupej with the convolution tail inside (no attn_tail launch)" : "dgroupej, then attn_tail");
                }
            }
#if defined(INK_WIDE_MULTI) && !defined(INK_NO_FMA)
            bool w_ej_tail_done = false;
            if (wide_cfg.wide_ej_tail && mrows && !xe_keep && !keep_states && st_tok == nullptr && !dump.on() &&
                wot == 0 && !wpe_ok && !wtl && lq0 == 0 && ao == 0 && wide_dense_at(an, ntok) &&
                E == xwt::ROWS && nh * hd == xwt::COLS && h.n_conv == xwt::CONV_W &&
                xwt_wo_bytes[ip] >= xwt::W_BYTES_Q8 &&
                xwt_conv_w_floats[ip] >= (size_t)xwt::ROWS * xwt::CONV_W &&
                conv_slot_floats >= (size_t)(2 * kd + E) * xwt::CONV_ST &&
                act_e_bytes >= (size_t)ntok * (size_t)xwt::ROWS * sizeof(float) &&
                mrow_dev != nullptr && (size_t)il * (size_t)ntok + (size_t)ntok <= mrow_dev_count &&
                (size_t)il * (size_t)ntok + (size_t)ntok <= mrow_host.size()) {
                const int mp = xwt::mp_for(ntok);
                const size_t pe_off = (size_t)3 * xw_slot();
                const size_t pe_cap = xdPw_u16 > pe_off ? std::min<size_t>(xw_slot(), xdPw_u16 - pe_off) : 0;
                if (pe_cap >= xwt::pe_need_u16(mp)) {
                    const uint16_t *pe_slot3 = xdPw + pe_off;
                    const size_t act_f = act_e_bytes / sizeof(float);
                    const fz::SeqRow *mr_dev_il = mrow_dev + (size_t)il * (size_t)ntok;
                    const fz::SeqRow *mr_host_il = mrow_host.data() + (size_t)il * (size_t)ntok;
                    const xwt::Spec xsp = xwt::make_spec(
                        l.wo.view(), xwt_wo_bytes[ip], pe_slot3, pe_cap,
                        f32(l.attn_post_conv), xwt_conv_w_floats[ip],
                        mr_dev_il, mr_host_il, (size_t)ntok,
                        conv_slot_floats, 2 * kd, fz::conv_scale(false),
                        attn_out, act_f,
                        bstart ? nullptr : inpSA, bstart ? 0 : act_f,
                        bstart ? nullptr : ffn_inp, bstart ? 0 : act_f, ntok);
                    const xwt::Plan xplan = xwt::Plan::make(xsp);
                    if (!wide_b2_pe_ready) {
                        const uint16_t *pe_used = xw_parts(att, xwt::COLS, ntok, mp);
                        if (pe_used != pe_slot3) throw std::runtime_error("engine: wide_ej_tail: unexpected PE slot");
                    }
                    pr(wlabel(l.wo), xwt::launch_wo_tail(d.q, xplan, wide_wo_nt4_on));
                    w_ej_tail_done = true;
                }
            }
            if (!w_ej_tail_done) {
#endif
#ifndef INK_WIDE_MULTI
            bool wtl_done = wtl;
#endif
            if (wot == 2) {
#if !defined(INK_WIDE_MULTI) && !defined(INK_NO_FMA)
                const size_t kd_off = size_t{6} * (size_t)kd;
                const size_t st_f = conv_slot_floats > kd_off ? conv_slot_floats - kd_off : 0;
                const size_t act_f = act_e_bytes / sizeof(float);
                xdr2::TailSpec xts{};
                xts.cv = f32(l.attn_post_conv);
                xts.cv_floats = (ip >= 0 && (size_t)ip < wo_conv_w_floats.size()) ? wo_conv_w_floats[ip] : 0;
                xts.si = st_in + kd_off; xts.si_floats = st_f;
                xts.so = st_out + kd_off; xts.so_floats = st_f;
                xts.res = bstart ? nullptr : inpSA; xts.res_floats = bstart ? 0 : act_f;
                xts.fo = bstart ? nullptr : ffn_inp; xts.fo_floats = bstart ? 0 : act_f;
                xts.sc = fz::conv_scale(false);
                if (!try_run_xdr2_wo_m1<true>(l.wo, att, att_floats * sizeof(float), attn_out, act_e_bytes, &xts))
#endif
                pr(wlabel(l.wo), xd::wo_q8<true>(d.q, l.wo.p, E, att, attn_out, f32(l.attn_post_conv), st_in + size_t{6} * kd,
                                                  st_out + size_t{6} * kd, bstart ? nullptr : inpSA, ffn_inp, fz::conv_scale(false)));
            } else if (wot == 1) {
#ifndef INK_WIDE_MULTI
                if (!try_run_xdr2_wo_m1<false>(l.wo, att, att_floats * sizeof(float), ob, ob_bytes))
#endif
                pr(wlabel(l.wo), xd::wo_q8<false>(d.q, l.wo.p, E, att, ob));
            } else if (wpe_ok || wtl
#ifndef INK_WIDE_MULTI
                       || (wmr && xdense_pipe_on && ntok >= 8 && lq0 == 0 && l.wo.w_bytes > 0)
#endif
            ) {
                xd::EjTail tl{};
                if (wtl)
                    tl = xd::EjTail{f32(l.attn_post_conv), st_in + size_t{6} * kd, st_out + size_t{6} * kd,
                                    st_tok ? st_tok + size_t{6} * kd : nullptr, bstart ? nullptr : inpSA, ffn_inp, sst,
                                    fz::conv_scale(false)};
#ifndef INK_WIDE_MULTI
                if (xdense_pipe_on || xwo_g2_on || xdm28_on) wtl_done = wo_mr_fast(l.wo, ip, il, att, wtl ? attn_out : ob, ntok, wpe_ok, tl);
                else
#endif
                wo_mr(l.wo, att, wtl ? attn_out : ob, ntok, wpe_ok, tl);
            } else if (mm_wo > 0 && ntok >= 2 && ntok <= SB_MAX && multi_ok(l.wo.view()) && (int)l.wo.t->ne[0] == h.n_head * h.head_dim) {
                const int cols = (int)l.wo.t->ne[0], rows = (int)l.wo.t->rows(), lx = (int)xlane_floats(cols);
                float *al = attl, *obt = ob + ao;
                const float *as = att + (size_t)lq0 * cols;
                pr("wo_lane", d.q.parallel_for(sycl::range<2>((size_t)an, (size_t)cols), [=](sycl::id<2> i) {
                    al[i[0] * lx + xlane_at((int)i[1])] = as[i[0] * cols + i[1]];
                }));
                MultiJobs mj;
                multi_add(mj, l.wo.view(), attl, obt, mm_wo, lx, rows);
                pr(wlabel(l.wo), gemv_multi_m(d.q, mj, an, true, 2, true));
#ifdef INK_WIDE_MULTI
            } else if (wide_b2_pe_ready) {
                const int cols = (int)l.wo.t->ne[0], rows = (int)l.wo.t->rows(), shape = multi::wide_dense_shape(ntok);
                xd::EJobs jb;
                xd::ejob_add(jb, l.wo.p, rows, xdPw + (size_t)3 * xw_slot(), ob + ao, rows, ekind(l.wo.kind));
                wide_run(wlabel(l.wo), jb, cols, ntok, shape);
#endif
            } else mm(l.wo, att + (size_t)lq0 * nh * hd, ob + ao, an, ntok);
#if defined(INK_WIDE_MULTI) && !defined(INK_NO_FMA)
            }
#endif
#if defined(INK_WIDE_MULTI) && !defined(INK_NO_FMA)
            if (!w_ej_tail_done)
#endif
#ifndef INK_WIDE_MULTI
            if (wot != 2 && !wtl_done)
#else
            if (wot != 2 && !wtl)
#endif
                pr("attn_tail", fz::attn_tail(d.q, ob + ao, st_in, st_out, 2 * kd, f32(l.attn_post_conv), fz::conv_scale(false),
                                              attn_out + ao, bstart ? nullptr : inpSA + ao, ffn_inp + ao, E, an, st_tok, sst, mr));
#ifndef INK_WIDE_MULTI
            }
#endif
            const float *fi;
            if (bstart) { blocks.push_back(inpSA); fi = attn_out; }
            else {
                dump.put(d, nm("attn_out", il), attn_out + ao, E, an);
                fi = ffn_inp;
            }
            dump.put(d, nm("ffn_inp", il), fi + ao, E, an);
            // MoE (inkling2.cpp:609-634)
#ifdef INK_WIDE_MULTI
#define INK_MOE_GU_XQ (prof.on ? "moe_gate_up_xq" : "moe_gate_up")
#define INK_MOE_DN_XQ (prof.on ? "moe_down_xq" : "moe_down")
#else
#define INK_MOE_GU_XQ "moe_gate_up"
#define INK_MOE_DN_XQ "moe_down"
#endif
            // one token: the norm writes the input only in lane order (fxl), which the router and gate|up read
            float *fxl1 = ntok == 1 && xl_on ? fxl : nullptr;
            fz::YSeg yseg{}; // set when the expert outputs are left as segment sums (INK_XMX, steps of 1-8 tokens)
            float *lo = lbuf[il + 1];
            for (size_t k = 0; k < step_saved.size(); ++k) {
                if (step_saved[k].valid && (step_saved[k].src == lo || (int)k == il + 1)) {
                    step_saved[k].valid = false;
                }
            }
            // INK_DOWN_TAIL (one1 NVFP4 below): exactly the steps whose tail is the plain fz::ffn_tail of one same-sequence
            // row with flat yk (not ffn_tail_s: >= 64 rows; not ffn_tail_reuse: 2-8 rows; no SeqRow, no st_tok, no YSeg);
            // checks (keep_states) keep the separate launches. The XQ layers 20-23 take their own branch.
#ifndef INK_WIDE_MULTI
            const bool tp2_active = (tp2_rank >= 0 && tp2 != nullptr);
            if (tp2_active) {
                if (mrows) throw std::runtime_error("tp2: multi-row batching not supported with INK_TP2");
                if (an < 1 || an > tp2m::PF_MAX_TOK || (size_t)ao > tp2_moe_floats ||
                    (size_t)an * (size_t)E > tp2_moe_floats - (size_t)ao)
                    throw std::runtime_error("tp2: invalid token count or moe buffer extent");
                const bool fmt_ok = (xmx && gu_dec[ip].kind == K_NVFP4P && dn_dec[ip].kind == K_NVFP4P) ||
                                    (xq && gu_dec[ip].kind == K_XQ && dn_dec[ip].kind == K_XQ);
                if (!fmt_ok) throw std::runtime_error("tp2: unsupported expert layout under sliced TP=2 weights");
            }
            const bool tp2_decode = tp2_active && ntok <= SB_MAX;
            const bool tp2_prefill = tp2_active && ntok > SB_MAX;
            bool tp2_tail_done = false;
            const bool dt_try = !tp2_active && down_tail_on && ntok == 1 && an == 1 && !mrows && !keep_states && st_tok == nullptr &&
                                h.n_used == dt::NU && h.n_expert >= 1 && h.n_expert <= dt::NEXP_MAX;
#else
            const bool dt_try = down_tail_on && ntok == 1 && an == 1 && !mrows && !keep_states && st_tok == nullptr &&
                                h.n_used == dt::NU && h.n_expert >= 1 && h.n_expert <= dt::NEXP_MAX;
#endif
            bool dt_done = false; // moe_down_tail wrote ffn_out, lo and st_out: no ffn_tail launch
            bool tp2_comb_done = false; // Win #55B fused M=1 moe_down + tp2_combine already populated tp2_y_local
            const bool xmx_layer = (xmx && gu_dec[ip].kind == K_NVFP4P && dn_dec[ip].kind == K_NVFP4P) ||
                                   (xq && gu_dec[ip].kind == K_XQ && dn_dec[ip].kind == K_XQ);
            // INK_XMX, one token: the norm writes the experts' input parts too (xP, part stride E)
            uint16_t *xp1 = (ntok == 1 && xmx_layer) ? xP : nullptr;
            // 2-8 tokens: the norm writes the input in lane order too (fxls), only for non-XMX small-step expert kernels
            const bool sbm = sb_on && sb_moe && ntok >= 2 && ntok <= SB_MAX;
            float *fyl = fxl1 ? fxl1 : ((sbm && !(fxls_skip_xmx && xmx_layer)) ? fxls : nullptr);
            if (mg[3]) {
                bool ffn_mcd_done = false;
                // Win #61D-1a (INK_MIX_CTL_DOWN=1): fused FFN mix + ctl_down across M=1 (SPLIT_2), M=2..8 (SPLIT_4), Wide W=9..32 (DIRECT_16)
                if (mix_ctl_down_on && !dump.on() && lq0 == 0 && an == ntok && l.ffn_res_query &&
                    mix_tab && mix_fast && !qi_ffn.empty() && qi_ffn[ip] >= 0 &&
                    E == mcd::E && h.gate_rank == mcd::ROWS && fx &&
                    (int)blocks.size() + 1 >= mcd::NS_MIN && (int)blocks.size() + 1 <= mcd::NS_MAX) {
                    ffn_mcd_done = try_run_mcd_ffn(l, ip, ntok, an, E, blocks, fi, mg[3], fxl1, fyl, xp1);
                }
                if (!ffn_mcd_done) {
                mix(blocks, fi, f32(l.ffn_res_query), 1, fx, E, qi_ffn.empty() ? -1 : qi_ffn[ip], -1, lq0);
#ifdef INK_WIDE_MULTI
                bool ffn_ctl_norm_done = false;
                if (ctl_out_norm_on && !dump.on() && !fyl && !xp1 && !fxl1 &&
                    ntok >= 16 && ntok <= ctlnorm::MAX_TOK && an == ntok &&
                    E == ctlnorm::ROWS && h.gate_rank == ctlnorm::COLS &&
                    wide_cfg.ctl_wide_fused && ctl_z && fx && fx_floats >= (size_t)ntok * (size_t)E) {
                    const W &ld = l.loop_down[3], &ga = l.loop_gain[3], &fo = l.loop_forget[3];
                    size_t ld_cap_bytes = 0;
                    if (cdf_down_ok(ld, ld_cap_bytes) &&
                        ga && fo && ga.p && fo.p &&
                        (reinterpret_cast<uintptr_t>(ga.p) % ctlnorm::W_ALIGN) == 0 &&
                        (reinterpret_cast<uintptr_t>(fo.p) % ctlnorm::W_ALIGN) == 0 &&
                        ctl64_pairs.count({ga.p, fo.p}) != 0 &&
                        f32(l.ffn_norm) != nullptr && ffn_norm_floats[ip] >= (size_t)E) {
                        const size_t ab_f = (size_t)ntok * (size_t)E;
                        const size_t z_f = (size_t)T * (size_t)h.gate_rank;
                        std::optional<cdfw::Plan<1>> down_plan;
                        std::optional<ctlnorm::PlanFfn> ffn_plan;
                        try {
                            const cdfw::ModuleInput mi = cdfw::from_wview(ld.view(), fx, ab_f, mg[3], ab_f, ld_cap_bytes,
                                                                          ctl_z, z_f, h.gate_rank);
                            down_plan.emplace(cdfw::Plan<1>::make({mi}, ntok, 1e-6f));
                            ctlnorm::FfnSpec fs{};
                            fs.g = ga.p; fs.g_bytes = ctlnorm::F32_BYTES;
                            fs.f = fo.p; fs.f_bytes = ctlnorm::F32_BYTES;
                            fs.x = ctl_z; fs.ldx = h.gate_rank; fs.x_floats = z_f;
                            fs.cur = fx; fs.cur_floats = fx_floats;
                            fs.msg = mg[3]; fs.msg_floats = ab_f;
                            fs.w = f32(l.ffn_norm); fs.w_floats = ffn_norm_floats[ip];
                            fs.y = fx; fs.ldy = E; fs.y_floats = fx_floats;
                            fs.packed_verified = true;
                            fs.nt = ntok;
                            fs.eps = h.eps;
                            ffn_plan.emplace(ctlnorm::PlanFfn::make(fs));
                        } catch (const std::invalid_argument &) {
                            down_plan.reset();
                            ffn_plan.reset();
                        }
                        if (down_plan.has_value() && ffn_plan.has_value()) {
                            pr("ctl_down_fused1_w", cdfw::launch_tok2<1>(d.q, *down_plan));
                            pr("ctl_out_norm_ffn", ctlnorm::launch_ffn_tok1<3>(d.q, *ffn_plan));
                            ffn_ctl_norm_done = true;
                        }
                    }
                }
                if (!ffn_ctl_norm_done) {
#endif
                static constexpr int m3[1] = {3};
                const float *fx1[1] = {fx}, *mg3[1] = {mg[3]};
                float *cy1[1] = {ctl_y};
                CtlNormReuse reuse_state; // a one-module control loop never reuses an earlier application's Xd
                if (!(ntok > 1 && ctl_batch && control_multi(1, m3, fx1, mg3, cy1, l))) control(fx, mg[3], l, 3, ctl_y, reuse_state);
                dump.put(d, nm("loop_ffn_inp", il), ctl_y, E, an);
                pr("rms_norm", ops::rms_norm(d.q, ctl_y, fxl1 ? nullptr : fx, f32(l.ffn_norm), E, an, h.eps, -1, -1, fyl, xp1));
#ifdef INK_WIDE_MULTI
                }
#endif
                }
            } else {
                fz::NormOut no{};
                no.y[0] = fxl1 ? nullptr : fx; no.w[0] = f32(l.ffn_norm); no.yl[0] = fyl; no.yp[0] = xp1;
                mix_norm(blocks, fi, f32(l.ffn_res_query), 1, no, E, qi_ffn.empty() ? -1 : qi_ffn[ip], -1, lq0);
            }
            const int K = an * h.n_used;
#ifndef INK_WIDE_MULTI
            const bool route_grouped = (!tp2_active || tp2_nff_split) && route_group && route_sg && ntok >= 2 && ntok <= SB_MAX && an >= 2 && an <= SB_MAX &&
                                       h.n_expert > 0 && h.n_expert <= 8 * SG && h.n_used > 0 && h.n_used <= 8 &&
                                       h.n_used <= h.n_expert;
            const bool router_prob_done =
                (!fxl1 && route_grouped && try_run_router_prob_fuse(l, ip, E, an, ntok)) ||
                (ntok == 1 && an == 1 && try_run_router_m1_prob_fuse(l, ip, E, an, ntok, fxl1, tp2_active));
            if (!router_prob_done) {
#else
            const bool route_grouped = route_group && route_sg && ntok >= 2 && ntok <= SB_MAX && an >= 2 && an <= SB_MAX &&
                                       h.n_expert > 0 && h.n_expert <= 8 * SG && h.n_used > 0 && h.n_used <= 8 &&
                                       h.n_used <= h.n_expert;
#endif
            if (fxl1) pr(wlabel(l.gate_inp), gemv_v(d.q, l.gate_inp.view(), fxl1, E, rlog, (int)l.gate_inp.t->rows(), 1, tune(l.gate_inp), true));
#ifndef INK_WIDE_MULTI
            else if (try_run_router_ks5(l.gate_inp, E, an, ntok)) {}
#endif
            else if (router_wide_on && mm_multi == 0 && ntok >= rwp::MIN_WIDE_M && ntok <= 7 && an == ntok &&
                     rwp::router_wide_ok(l.gate_inp.kind, (int)l.gate_inp.t->rows(), E, an, 7))
                pr(wlabel(l.gate_inp), gemv_v(d.q, l.gate_inp.view(), fx, E, rlog, (int)l.gate_inp.t->rows(), an,
                                              rwp::router_wide_tune(an, rwp::DEFAULT_SGW, true).to<Tune>()));
#ifdef INK_WIDE_MULTI
            else if (wide_cfg.wide_router && mrows && an == ntok && ntok >= wrf::M_MIN && ntok <= wrf::M_MAX &&
                     E == wrf::COLS && h.n_expert == wrf::ROWS &&
                     l.gate_inp && l.gate_inp.kind == K_F32H && l.gate_inp.w_bytes >= wrf::W_BYTES_F32H &&
                     fx_floats >= (size_t)ntok * (size_t)wrf::COLS &&
                     rlog_floats >= (size_t)ntok * (size_t)wrf::ROWS) {
                const wrf::Spec wsp = wrf::make_spec(l.gate_inp.view(), l.gate_inp.w_bytes,
                                                     fx, wrf::COLS, fx_floats,
                                                     rlog, wrf::ROWS, rlog_floats, ntok);
                pr(wlabel(l.gate_inp), wrf::launch<wrf::Arm::TOK2_R16>(d.q, wrf::Plan::make(wsp, wrf::Arm::TOK2_R16)));
            }
#endif
            else mm(l.gate_inp, fx, rlog, an, ntok);
#ifdef INK_WIDE_MULTI
            const bool want_wide_nvfp4 = xmx && gu_dec[ip].kind == K_NVFP4P && dn_dec[ip].kind == K_NVFP4P &&
                                         wide_cfg.wide_moe && an == ntok && multi::wide_moe_rows(ntok);
            const bool want_wide_xq = !want_wide_nvfp4 && xq && gu_dec[ip].kind == K_XQ && dn_dec[ip].kind == K_XQ &&
                                      wide_cfg.wide_xq && an == ntok && multi::wide_moe_rows(ntok);
            bool mrpw_done = false;
            if ((want_wide_nvfp4 || want_wide_xq) && route_sg && route_plan_wide_on && !route_stats &&
                mrpw::domain_ok(h.n_expert, h.n_used, an) &&
                d.q.get_context() == d.ctx && d.q.get_device() == d.dev) {
                const xw::Plan &wplan = want_wide_nvfp4 ? wide_moe.p : wide_xq.p;
                const float *bias_p = f32(l.exp_probs_b);
                mrpw::BufBytes sub_caps = mrpw_base_caps;
                sub_caps.bias = (bias_p && ip >= 0 && ip < (int)mrpw_bias_bytes.size()) ? mrpw_bias_bytes[ip] : 0;
                const mrpw::BufBytes actual = mrpw::device_caps(d, rlog, bias_p, eids, wts, grp.slots, wplan);
                const mrpw::BufBytes eff = mrpw::min_caps(actual, sub_caps);
                if (mrpw::launch_check(rlog, bias_p, h.n_expert, h.n_used, an, eids, wts, grp.slots, wplan, eff).what == nullptr) {
                    pr("moe_route_plan", mrpw::moe_route_plan_wide(d, d.q, rlog, bias_p, h.n_expert, h.n_used,
                                                                   h.expert_scale, eids, wts, an, grp.slots, wplan, &sub_caps));
                    mrpw_done = true;
                }
            }
            if (!mrpw_done) {
#endif
#ifndef INK_WIDE_MULTI
            if (tp2_decode && !tp2_nff_split) {
                const float *bp = f32(l.exp_probs_b);
                tp2m::RouteFilterSpec rfs{};
                rfs.logits = rlog; rfs.logits_cap = tp2_rlog_floats;
                rfs.bias = bp; rfs.bias_cap = (bp && ip >= 0 && ip < (int)tp2_bias_floats.size()) ? tp2_bias_floats[ip] : 0;
                rfs.wscale = h.expert_scale;
                rfs.ids = eids; rfs.ids_cap = eids_cap;
                rfs.wts = wts; rfs.wts_cap = wts_cap;
                rfs.ntiles = grp.ntiles; rfs.ntiles_cap = 1;
                rfs.tile_exp = grp.tile_exp; rfs.tile_exp_cap = grp_tiles_cap;
                rfs.tile_s0 = grp.tile_s0; rfs.tile_s0_cap = grp_tiles_cap;
                rfs.tile_n = grp.tile_n; rfs.tile_n_cap = grp_tiles_cap;
                rfs.slots = grp.slots; rfs.slots_cap = grp_slots_cap;
                rfs.sloc = grp.sloc; rfs.sloc_cap = grp_slots_cap;
                rfs.ntok = an;
                rfs.e_lo = tp2_e_lo;
                rfs.e_hi = tp2_e_hi;
                rfs.e_base = tp2_e_lo;
                pr("tp2_route_filter", tp2m::launch_route_filter(d.q, tp2m::RouteFilterPlan::make(rfs)));
            } else
#endif
            if (route_grouped) {
                if (route_grp_opt_on && rgo::arm_shape(h.n_expert, h.n_used) && ip >= 0 && ip < (int)rgo_caps.size() &&
                    rgo_caps[ip].bias >= (size_t)h.n_expert)
                    pr("moe_route_group", rgo::moe_route_group_opt(d.q, rlog, f32(l.exp_probs_b), h.n_expert, h.n_used,
                                                                   h.expert_scale, eids, wts, an, grp, rgo_caps[ip],
                                                                   rgo::Arm::SORT_PLUS_MASK));
                else
                    pr("moe_route_group", moe_route_group(d.q, rlog, f32(l.exp_probs_b), h.n_expert, h.n_used, h.expert_scale,
                                                          eids, wts, an, grp));
            } else
                pr("moe_route", (route_sg ? (route_opt_on ? ro::moe_route_opt : ops::moe_route_sg) : ops::moe_route)(
                                    d.q, rlog, f32(l.exp_probs_b), h.n_expert, h.n_used, h.expert_scale, eids, wts, an));
#ifdef INK_WIDE_MULTI
            }
#else
            }
#endif
            if (route_stats && ntok > 1) { // INK_ROUTE_STATS=1: distinct experts of the step's tokens per layer (stderr)
                std::vector<int32_t> hv(K);
                d.q.wait();
                d.get(hv.data(), eids, K);
                std::sort(hv.begin(), hv.end());
                std::fprintf(stderr, "[route] ntok %d app %d distinct %ld\n", ntok, il, (long)(std::unique(hv.begin(), hv.end()) - hv.begin()));
            }
            {   // gate and up rows of each chosen expert in one sub-group, then SITU (gate rows 0..nff-1, up nff..2nff-1)
                const W &gw = l.gate_up;
#ifndef INK_WIDE_MULTI
                if (tp2_slice_rank >= 0 && !tp2_active)
                    throw std::runtime_error("tp2: cannot step sliced engine before tp2_attach");
                const int nff_loc = tp2_nff_split ? tp2_nff_local : h.n_ff;
#else
                const int nff_loc = h.n_ff;
#endif
                const SituOp so{f32(l.gate_up_s), eids, h.situ_beta, h.situ_linear_beta, hb, nff_loc};
                const WView &gv = gu_dec[ip], &dv = dn_dec[ip];
                const size_t gs = gv.rb * (size_t)gw.t->ne[1];
                if (xmx && gv.kind == K_NVFP4P && dv.kind == K_NVFP4P) { // matrix engines, every step size the same bits
#ifndef INK_WIDE_MULTI
                    const int ne_wt = tp2_active ? tp2_ne_local : h.n_expert;
                    const float *gu_esc = f32(l.gate_up_s);
                    if (tp2_active && gu_esc &&
                        (ip >= (int)mfo_escale_floats.size() || mfo_escale_floats[ip] < (size_t)tp2_e_lo + (size_t)tp2_ne_local))
                        throw std::runtime_error("tp2: gate_up_s scale extent smaller than local expert range");
                    const float *gu_esc_loc = (tp2_active && gu_esc) ? (gu_esc + tp2_e_lo) : gu_esc;
                    const size_t gu_esc_cap = (gu_esc && ip < (int)mfo_escale_floats.size())
                        ? (tp2_active ? (mfo_escale_floats[ip] > (size_t)tp2_e_lo ? mfo_escale_floats[ip] - (size_t)tp2_e_lo : 0)
                                      : mfo_escale_floats[ip])
                        : 0;
                    const xm::ActOp aop{gu_esc_loc, h.situ_beta, h.situ_linear_beta};
#else
                    const int ne_wt = h.n_expert;
                    const size_t gu_esc_cap = (f32(l.gate_up_s) && ip < (int)mfo_escale_floats.size()) ? mfo_escale_floats[ip] : 0;
                    const xm::ActOp aop{f32(l.gate_up_s), h.situ_beta, h.situ_linear_beta};
#endif
                    const int nff = nff_loc, ngu = (E / 16 + xm::SEG - 1) / xm::SEG, ndn = (nff / 16 + xm::SEG - 1) / xm::SEG;
                    const size_t ds = dv.rb * (size_t)l.down.t->ne[1];
#ifdef INK_WIDE_MULTI
                    const bool use_wide = wide_cfg.wide_moe && an == ntok && multi::wide_moe_rows(ntok);
                    if (use_wide) {
                        const int ch = xw::chunk_bound(K, h.n_expert), prs = xw::Wide::prs_of(K);
                        if (!mrpw_done) {
                            pr("moe_group", moe_group(d.q, eids, K, h.n_expert, grp));
                            pr("moe_plan", xw::plan_wide(d.q, eids, K, h.n_expert, grp, wide_moe.p));
                        }
                        pr("moe_tiles", xw::split_once_wide(d.q, wide_moe.p, ntok, h.n_used, fx, E, E, wide_moe.P, wide_moe.pp));
                        if (wide_cfg.wide_fullk &&
                            xw2::fk_gu_shape_ok(1, gv.p, gs, E, nff, wide_moe.p, ch, wide_moe.P, wide_moe.pp, prs, wide_moe.Hp, wide_moe.hpp) &&
                            xw2::fk_dn_shape_ok(1, 2, dv.p, ds, nff, E, wide_moe.p, ch, grp.slots, wide_moe.Hp, wide_moe.hpp, prs, yk, E)) {
                            if (wide_cfg.wide_fullk_v3 && nvd::a_ok(wide_moe.P, wide_moe.pp, E) &&
                                nvd::a_ok(wide_moe.Hp, wide_moe.hpp, nff)) {
                                pr("moe_gate_up", xw3::full_wide_gu<4>(d.q, gv.p, gs, E, nff, wide_moe.p, ch,
                                                                       wide_moe.P, wide_moe.pp, prs, aop, wide_moe.Hp, wide_moe.hpp));
                                pr("moe_down", xw3::full_wide_dn<4>(d.q, dv.p, ds, nff, E, wide_moe.p, ch, grp.slots,
                                                                    wide_moe.Hp, wide_moe.hpp, prs, yk, E));
                            } else {
                                pr("moe_gate_up", xw2::full_wide_gu<1>(d.q, gv.p, gs, E, nff, wide_moe.p, ch,
                                                                       wide_moe.P, wide_moe.pp, prs, aop, wide_moe.Hp, wide_moe.hpp));
                                pr("moe_down", xw2::full_wide_dn<1, 2>(d.q, dv.p, ds, nff, E, wide_moe.p, ch, grp.slots,
                                                                       wide_moe.Hp, wide_moe.hpp, prs, yk, E));
                            }
                        } else {
                            pr("moe_gate_up", xw::small3_wide<0>(d.q, gv.p, gs, E, nff, 2 * nff, nff / 16, wide_moe.p, ch,
                                                                 wide_moe.P, wide_moe.pp, wide_moe.S, prs));
                            pr("moe_fold", xw::fold_act_wide(d.q, wide_moe.p, ch, ngu, prs, wide_moe.S, nff, aop, wide_moe.Hp, wide_moe.hpp));
                            pr("moe_down", xw::small3_wide<1>(d.q, dv.p, ds, nff, nff, E, E / 32, wide_moe.p, ch,
                                                               wide_moe.Hp, wide_moe.hpp, wide_moe.S, prs));
                            pr("moe_fold_out", xw::fold_out_wide(d.q, wide_moe.p, K, ndn, prs, wide_moe.S, E, yk, E));
                        }
                    } else
#endif
                    if (ntok <= SB_MAX) { // a sub-group per (tile, 16 rows, segment); segments added in order by the folds
                        const bool one1 = ntok == 1;
                        MoeGroups gg = grp;
#ifndef INK_WIDE_MULTI
                        if (tp2_decode && !tp2_nff_split) {
                            if (one1) {
                                if (!xp1) pr("moe_tiles", fxl1 ? xm::split_row_l(d.q, fxl1, E, xP) : xm::split_row(d.q, fx, E, xP));
                            } else {
                                pr("moe_tiles", xm::split_gather_c(d.q, grp, K, fx, E, h.n_used, E, xP, xpp));
                            }
                        } else
#endif
                        if (one1) { // tile k = slot k, its input row split once
                            gg = x1;
                            gg.tile_exp = eids;
                            if (!xp1) pr("moe_tiles", fxl1 ? xm::split_row_l(d.q, fxl1, E, xP) : xm::split_row(d.q, fx, E, xP));
                        } else {
                            if (!route_grouped) pr("moe_group", moe_group(d.q, eids, K, h.n_expert, grp));
                            pr("moe_tiles", xm::split_gather_c(d.q, grp, K, fx, E, h.n_used, E, xP, xpp));
                        }
#ifndef INK_WIDE_MULTI
                        const int tl = one1 ? h.n_used : std::min(std::min(K, (int)grp_tiles_cap), nvsp::slm_max_tiles(K, ne_wt)),
                                  mm = one1 ? 1 : SB_MAX;
#else
                        const int tl = one1 ? h.n_used : std::min(K, (int)grp_tiles_cap), mm = one1 ? 1 : SB_MAX;
#endif
                        if (one1) { // a sub-group per (expert, 16 rows) over all inputs (1,152 sub-groups: one wave), L1 prefetch 8 steps ahead
#ifndef INK_WIDE_MULTI
                            if (nvsp_view_gu[ip].ok()) {
                                const size_t gcap_m1 = (tp2_decode && !tp2_nff_split) ? grp_tiles_cap : (size_t)h.n_used;
                                bool k9_done = false;
                                if (nvgu_m1_k9_on && !dump.on() && E == nvgu_m1::COLS_REQ && nff >= 16 && (nff % 16) == 0) {
                                    k9_done = try_run_nvgu_m1_k9(ip, E, nff, tl, gg, gcap_m1, aop, gu_esc_cap, h.n_used);
                                }
                                if (!k9_done) {
                                    nvsp::GateViewArgs ga{};
                                    ga.cert = nvsp_view_gu[ip];
                                    ga.cols = E; ga.nff = nff; ga.tiles = tl;
                                    ga.g = {gg.ntiles, gg.tile_exp, gg.tile_s0, gg.tile_n, gcap_m1};
                                    ga.P = xP; ga.pp = (size_t)E; ga.p_cap = xP_u16; ga.one = true; ga.p_rows = 1;
                                    ga.escale = aop.escale; ga.escale_cap = gu_esc_cap;
                                    ga.beta = aop.beta; ga.lb = aop.lb;
                                    ga.Hp = xHp; ga.hpp = xhpp; ga.hp_cap = xHp_u16; ga.hp_rows = h.n_used;
                                    const nvsp::GatePlan gp = nvsp::GatePlan::make(ga);
                                    pr("moe_gate_up", nvsp::launch_gate_up<nvsp::Arm::SEP_PACK>(d.q, gp));
                                }
                            } else
#endif
                            if (nvfp4_ppair_on && nvd::gate_up_ok(E, nff, xP, (size_t)E))
                                pr("moe_gate_up", nvd::gate_up<1, nvd::BI, 1>(d.q, gv.p, gs, E, nff, gg, tl, xP, (size_t)E, true, aop, xHp, xhpp));
                            else
                                pr("moe_gate_up", xm::full_prod<1, 0, 4, 2, 128, 8, 1>(d.q, gv.p, gs, E, nff, 2 * nff, gg, tl, xP, (size_t)E, true, aop, xHp, xhpp, nullptr, 0));
                            // INK_DOWN_TAIL: 144 work-groups x 8 sub-groups (strip of 16 channels x the 8 slots, the same 1,152
                            // XFull::body<1> sub-groups), 512 B local memory, one local barrier, then ffn_tail's combine,
                            // convolution, stores and state save on the strip: moe_down + ffn_tail bit for bit, no yk
                            if (dt_try && yseg.ys == nullptr && tl == dt::NU
#ifndef INK_WIDE_MULTI
                                && (!nvsp_view_dn[ip].ok() || (nff % 128) == 0)
#endif
                            ) {
                                // the moe_down operands (x1: tile k = slot k = eids[k], Hp row k) and the ffn_tail call's below
                                const dt::DownJob dj{dv.p, ds, nff, E, eids, xHp, xhpp, h.n_expert};
                                const dt::TailJob tj{f32(l.down_s), wts, st_in, st_out, 2 * kd + E, f32(l.ffn_post_conv),
                                                     fz::conv_scale(false), ffn_out + ao, fi + ao, lo + ao};
                                if (dt::fused_ok(1, 0, dj, tj)) {
#ifndef INK_WIDE_MULTI
                                    if (nvsp_view_dn[ip].ok()) {
                                        const size_t act_e_floats = act_e_bytes / sizeof(float);
                                        const size_t rem_e = (size_t)ao <= act_e_floats ? act_e_floats - (size_t)ao : 0;
                                        nvsp::DownTailViewArgs da{};
                                        da.cert = nvsp_view_dn[ip];
                                        da.d = dj;
                                        da.t = tj;
                                        da.hp_cap = xHp_u16;
                                        da.ids_cap = eids_cap;
                                        da.escale_cap = tj.escale ? xq_down_s_floats[ip] : 0;
                                        da.w_cap = wts_cap;
                                        da.st_in_cap = conv_slot_floats;
                                        da.st_out_cap = conv_slot_floats;
                                        da.cw_cap = xq_conv_w_floats[ip];
                                        da.fi_cap = rem_e;
                                        da.ffn_out_cap = rem_e;
                                        da.out_cap = rem_e;
                                        const nvsp::DownTailPlan dp = nvsp::DownTailPlan::make(da);
                                        pr("moe_down_tail", nvsp::launch_down_tail<nvsp::Arm::SEP_PACK>(d.q, dp));
                                    } else
#endif
                                    if (nvfp4_ppair_on && nvd::a_ok(xHp, xhpp, nff))
                                        pr("moe_down_tail", nvd::down_tail<1, nvd::BI, 1>(d.q, dj, tj));
                                    else
                                        pr("moe_down_tail", dt::down_tail<1, 0>(d.q, dj, tj));
                                    dt_done = true;
                                }
                            }
                            if (!dt_done) {
#ifndef INK_WIDE_MULTI
                                if (tp2_decode && tp_down_combine_on && !dump.on() && an == 1 && yseg.ys == nullptr &&
                                    nvsp_view_dn[ip].ok() && h.n_used == tpdc::NU &&
                                    E >= tpdc::E_MIN && E <= tpdc::E_MAX && E % tpdc::STRIP == 0 &&
                                    nff >= tpdc::NFF_MIN && nff <= tpdc::NFF_MAX && nff % 64 == 0) {
                                    const float *down_esc = f32(l.down_s);
                                    tpdc::Nvfp4Spec sp{};
                                    sp.cert = nvsp_view_dn[ip];
                                    sp.E = E; sp.nff = nff; sp.ne_global = h.n_expert;
                                    sp.e_lo = tp2_e_lo; sp.e_hi = tp2_e_lo + tp2_ne_local;
                                    sp.Hp = xHp; sp.hpp = xhpp; sp.hp_cap = xHp_u16; sp.hp_rows = h.n_used;
                                    sp.ids = eids; sp.ids_cap = eids_cap;
                                    sp.sloc = tp2_nff_split ? nullptr : grp.sloc;
                                    sp.sloc_cap = tp2_nff_split ? 0 : grp_slots_cap;
                                    sp.wts = wts; sp.wts_cap = wts_cap;
                                    sp.escale = down_esc; sp.escale_cap = down_esc ? xq_down_s_floats[ip] : 0;
                                    sp.y_out = tp2_y_local; sp.y_out_cap = (size_t)SB_MAX * (size_t)E;
                                    pr("moe_down_tp_comb", tpdc::launch_nvfp4(d.q, tpdc::Nvfp4Plan::make(sp)));
                                    dt_done = true;
                                    tp2_comb_done = true;
                                } else if (nvsp_view_dn[ip].ok()) {
                                    nvsp::DownOnlyViewArgs doa{};
                                    doa.cert = nvsp_view_dn[ip];
                                    doa.cols = nff; doa.rows = E; doa.tiles = tl;
                                    doa.g = {gg.ntiles, gg.tile_exp, gg.tile_s0, gg.tile_n, gg.slots,
                                             (tp2_decode && !tp2_nff_split) ? grp_tiles_cap : (size_t)h.n_used,
                                             (tp2_decode && !tp2_nff_split) ? grp_slots_cap : (size_t)h.n_used};
                                    doa.P = xHp; doa.pp = xhpp; doa.p_cap = xHp_u16; doa.one = false; doa.p_rows = h.n_used;
                                    doa.Y = yk; doa.ldy = E; doa.y_rows = h.n_used; doa.y_cap = yk_floats;
                                    const nvsp::DownOnlyPlan dop = nvsp::DownOnlyPlan::make(doa);
                                    pr("moe_down", nvsp::launch_down_only(d.q, dop));
                                } else
#endif
                                    pr("moe_down", xm::full_prod<1, 1, 4, 2, 128, 8, 1>(d.q, dv.p, ds, nff, nff, E, gg, tl, xHp, xhpp, false, aop, nullptr, 0, yk, E));
                            }
                        } else { // segments in parallel, added in order by the fold and by ffn_tail
                            const int s3_p_rows = SB_MAX * h.n_used + 8;
#ifndef INK_WIDE_MULTI
                            bool gu_slm_done = false;
                            if (xsmall3_slm_on && nvsp_view_gu[ip].ok() && ntok >= 2 && an >= 2 &&
                                E == 2304 && ngu == nvsp::SLM_GU_NSEG && mm == SB_MAX && nff > 0 && nff % 16 == 0 && tl >= 0 && K >= 1 &&
                                std::isfinite(aop.beta) && aop.beta > 0.0f && std::isfinite(aop.lb)) {
                                std::optional<nvsp::Small3SlmGuPlan> gu_slm_plan;
                                try {
                                    nvsp::Small3SlmGuViewArgs ga{};
                                    ga.cert = nvsp_view_gu[ip];
                                    ga.cols = E; ga.nff = nff; ga.tiles = tl;
                                    ga.g = {gg.ntiles, gg.tile_exp, gg.tile_s0, gg.tile_n, grp_tiles_cap};
                                    ga.P = xP; ga.pp = xpp; ga.p_cap = xP_u16; ga.p_rows = s3_p_rows; ga.one = false;
                                    ga.escale = aop.escale; ga.escale_cap = gu_esc_cap; ga.beta = aop.beta; ga.lb = aop.lb;
                                    ga.Hp = xHp; ga.hpp = xhpp; ga.hp_cap = xHp_u16; ga.hp_rows = K;
                                    gu_slm_plan.emplace(nvsp::Small3SlmGuPlan::make(ga));
                                } catch (const std::invalid_argument &) {
                                    gu_slm_plan.reset();
                                }
                                if (gu_slm_plan.has_value()) {
                                    if (nvgu_m24_small_on && !dump.on() && ntok >= 2 && ntok <= 4 && an >= 2 && an <= 4)
                                        launch_nvgu_m24_small(*gu_slm_plan);
                                    else if (slm_gu_1bar_on)
                                        pr("moe_gate_up", slmgu1::launch(d.q, *gu_slm_plan));
                                    else
                                        pr("moe_gate_up", nvsp::launch_small3_slm_gu(d.q, *gu_slm_plan));
                                    gu_slm_done = true;
                                }
                            }
                            if (!gu_slm_done) {
                            if (nvsp_view_gu[ip].ok()) {
                                nvsp::Small3ViewArgs sa{};
                                sa.cert = nvsp_view_gu[ip];
                                sa.mode = 0; sa.cols = E; sa.nff = nff; sa.ncol = 2 * nff; sa.nrb = nff / 16; sa.tiles = tl;
                                sa.g = {gg.ntiles, gg.tile_exp, gg.tile_s0, gg.tile_n, grp_tiles_cap};
                                sa.P = xP; sa.pp = xpp; sa.p_cap = xP_u16; sa.p_rows = s3_p_rows; sa.one = false;
                                sa.S = xS; sa.s_cap = xS_floats;
                                const nvsp::Small3Plan sp = nvsp::Small3Plan::make(sa);
                                pr("moe_gate_up", nvsp::launch_small3<nvsp::Arm::SEP_PACK, 0>(d.q, sp));
                            } else
#endif
                            {
                                const size_t gu_wb = gu_w_bytes[ip];
                                const bool s3s4_gu_ok = s3p_on && s3p_scale4_on &&
                                                        s3s4::shape_ok(E, nff / 16, s3s4::SR_DEF) &&
                                                        tl >= 0 && ne_wt > 0 && nff > 0 && (nff % 16) == 0 &&
                                                        (gs % alignof(uint64_t)) == 0 &&
                                                        (reinterpret_cast<uintptr_t>(gv.p) % alignof(uint64_t)) == 0 &&
                                                        s3s4::a_ok(xP, xpp, E) &&
                                                        gu_wb >= (size_t)ne_wt * gs &&
                                                        grp_tiles_cap >= (size_t)tl && xP_u16 >= (size_t)3 * xpp &&
                                                        xS_floats >= (size_t)tl * (size_t)ngu * (size_t)SB_MAX * (size_t)(2 * nff);
                                if (s3s4_gu_ok) {
                                    s3s4::Input in{};
                                    in.W = gv.p; in.estride = gs; in.cols = E; in.nff = nff; in.ncol = 2 * nff;
                                    in.nrb = nff / 16; in.n_expert = ne_wt; in.tiles = tl;
                                    in.mmax = SB_MAX; in.mode = 0; in.sr = s3s4::SR_DEF; in.abr = s3s4::ABR_DEF;
                                    in.ntiles = gg.ntiles; in.tile_n = gg.tile_n; in.tile_s0 = gg.tile_s0; in.tile_exp = gg.tile_exp;
                                    in.P = xP; in.pp = xpp; in.p_rows = s3_p_rows; in.one = false; in.S = xS;
                                    in.w_bytes = gu_wb; in.ntiles_i32 = 1;
                                    in.tile_n_i32 = grp_tiles_cap; in.tile_s0_i32 = grp_tiles_cap; in.tile_exp_i32 = grp_tiles_cap;
                                    in.p_u16 = xP_u16; in.s_floats = xS_floats;
                                    const s3s4::Plan plan = s3s4::Plan::make(in);
                                    pr("moe_gate_up", s3s4::launch_exact<SB_MAX, 0, s3s4::SR_DEF, s3s4::ABR_DEF>(d.q, plan));
                                } else if (s3p_on && s3p::shape_ok(E, nff / 16, 4, 1) && tl >= 0 && nvd::a_ok(xP, xpp, E))
                                    pr("moe_gate_up", s3p::small3p<SB_MAX, 0, 4, 1, 0x3>(d.q, gv.p, gs, E, nff, 2 * nff, nff / 16, gg, tl, xP, xpp, false, xS));
                                else
                                    pr("moe_gate_up", xm::small3<SB_MAX, 0, 4, 1, 0, 2>(d.q, gv.p, gs, E, nff, 2 * nff, nff / 16, gg, tl, xP, xpp, false, xS));
                            }
                            const bool mfo_ok = [&] {
                                if (!moe_fold_opt_on || K <= 0 || tl <= 0 || ngu <= 0 || mm <= 0 || mm > mfo::MOE_TILE_MAX ||
                                    nff <= 0 || (nff % 2) != 0 || (xhpp % 2u) != 0u || !xS || !xHp ||
                                    !std::isfinite(aop.beta) || aop.beta <= 0.0f || !std::isfinite(aop.lb) ||
                                    grp_tiles_cap < (size_t)tl || grp_slots_cap < (size_t)K ||
                                    (aop.escale && (ne_wt <= 0 || gu_esc_cap < (size_t)ne_wt)))
                                    return false;
                                size_t s_need = 0, t1 = 0, t2 = 0, t3 = 0, hp_plane = 0, hp_need = 0;
                                if (!mfo::detail::checked_mul((size_t)tl, (size_t)ngu, t1) ||
                                    !mfo::detail::checked_mul(t1, (size_t)mm, t2) ||
                                    !mfo::detail::checked_mul(t2, 2u, t3) ||
                                    !mfo::detail::checked_mul(t3, (size_t)nff, s_need) ||
                                    !mfo::detail::checked_mul((size_t)K, (size_t)nff, hp_plane) ||
                                    xhpp < hp_plane ||
                                    !mfo::detail::checked_mul(xhpp, 3u, hp_need))
                                    return false;
                                return xS_floats >= s_need && xHp_u16 >= hp_need;
                            }();
                            if (mfo_ok) {
                                mfo::FoldInput fi_mfo{};
                                fi_mfo.ntiles = gg.ntiles; fi_mfo.tile_exp = gg.tile_exp;
                                fi_mfo.tile_s0 = gg.tile_s0; fi_mfo.tile_n = gg.tile_n;
                                fi_mfo.slots = gg.slots; fi_mfo.sloc = gg.sloc;
                                fi_mfo.S = xS; fi_mfo.escale = aop.escale; fi_mfo.Hp = xHp;
                                fi_mfo.K = K; fi_mfo.tiles = tl; fi_mfo.nseg = ngu; fi_mfo.mmax = mm;
                                fi_mfo.nff = nff; fi_mfo.n_expert = ne_wt; fi_mfo.hpp = xhpp;
                                fi_mfo.beta = aop.beta; fi_mfo.lb = aop.lb;
                                fi_mfo.ntiles_i32 = 1;
                                fi_mfo.tile_exp_i32 = grp_tiles_cap; fi_mfo.tile_s0_i32 = grp_tiles_cap; fi_mfo.tile_n_i32 = grp_tiles_cap;
                                fi_mfo.slots_i32 = grp_slots_cap; fi_mfo.sloc_i32 = grp_slots_cap;
                                fi_mfo.s_floats = xS_floats;
                                fi_mfo.escale_floats = gu_esc_cap;
                                fi_mfo.hp_u16 = xHp_u16;
                                const auto plan = mfo::Plan::make(fi_mfo, mfo::Arm::ROW_C2);
                                pr("moe_fold", mfo::launch_arm<mfo::Arm::ROW_C2>(d.q, plan));
                            } else
                                pr("moe_fold", xm::small_fold_act_c(d.q, gg, tl, ngu, mm, xS, nff, aop, xHp, xhpp));
#ifndef INK_WIDE_MULTI
                            }
                            bool dn_slm_done = false;
                            if (tp2_down_comb_m23_on && tp2_decode && tp2_nff_split && !dump.on() &&
                                nvsp_view_dn[ip].ok() && ntok >= 2 && ntok <= 3 && an == ntok &&
                                h.n_used == tp2dm::NU && tl > 0 && K >= 1 &&
                                nff >= tp2dm::NFF_MIN && nff <= tp2dm::NFF_MAX && (nff % 64) == 0) {
                                const int ns_dm = tp2dm::nseg_of(nff);
                                const bool ns4_dm = tp2dm::needs_ns4(nff);
                                if ((ns_dm == 1 && !ns4_dm) || (ns_dm == 2 && ns4_dm) || (ns_dm == 3 && ns4_dm)) {
                                    const float *down_esc = f32(l.down_s);
                                    std::optional<tp2dm::Plan> dm_plan;
                                    try {
                                        tp2dm::Spec sp{};
                                        sp.cert = nvsp_view_dn[ip];
                                        sp.ntok = an; sp.E = E; sp.nff = nff; sp.ne_global = h.n_expert;
                                        sp.e_lo = tp2_e_lo; sp.e_hi = tp2_e_lo + tp2_ne_local;
                                        sp.tiles = tl; sp.mmax = mm;
                                        sp.ntiles = gg.ntiles; sp.ntiles_cap = gg.ntiles ? 1u : 0u;
                                        sp.tile_s0 = gg.tile_s0; sp.tile_s0_cap = grp_tiles_cap;
                                        sp.sloc = gg.sloc; sp.sloc_cap = grp_slots_cap;
                                        sp.Hp = xHp; sp.hpp = xhpp; sp.hp_cap = xHp_u16; sp.hp_rows = K;
                                        sp.ids = eids; sp.ids_cap = eids_cap;
                                        sp.wts = wts; sp.wts_cap = wts_cap;
                                        sp.escale = down_esc; sp.escale_cap = down_esc ? xq_down_s_floats[ip] : 0u;
                                        sp.y_out = tp2_y_local; sp.y_out_cap = (size_t)SB_MAX * (size_t)E;
                                        dm_plan.emplace(tp2dm::Plan::make(sp, tp2dm::Arm::FULLK_32));
                                    } catch (const std::invalid_argument &) {
                                        dm_plan.reset();
                                    }
                                    if (dm_plan.has_value()) {
                                        if (ns_dm == 1)
                                            pr("moe_down_tp_comb", tp2dm::detail::launch_full32_t<1, false>(d.q, *dm_plan, nullptr));
                                        else if (ns_dm == 2)
                                            pr("moe_down_tp_comb", tp2dm::detail::launch_full32_t<2, true>(d.q, *dm_plan, nullptr));
                                        else
                                            pr("moe_down_tp_comb", tp2dm::detail::launch_full32_t<3, true>(d.q, *dm_plan, nullptr));
                                        dn_slm_done = true;
                                        tp2_comb_done = true;
                                    }
                                }
                            }
                            if (!dn_slm_done && nvdn_strip_tail_on && ntok >= 5 && an >= 5 &&
                                mm == SB_MAX && nvdn_st::shape_ok(nff, E)) {
                                dn_slm_done = try_run_nvdn_strip_tail(ip, nff, E, tl, K, s3_p_rows, gg);
                            }
                            if (!dn_slm_done && xsmall3_slm_on && nvsp_view_dn[ip].ok() && ntok >= 6 && an >= 6 &&
                                nff > 0 && (nff % 64) == 0 && (ndn == 1 || ndn == 2 || ndn == 3 || ndn == nvsp::SLM_DN_NSEG) &&
                                mm == SB_MAX && E > 0 && E % 32 == 0 && tl >= 0 && K >= 1 &&
                                yk != nullptr) {
                                std::optional<nvsp::Small3SlmDnPlan> dn_slm_plan;
                                try {
                                    nvsp::Small3SlmDnViewArgs da{};
                                    da.cert = nvsp_view_dn[ip];
                                    da.cols = nff; da.E = E; da.tiles = tl;
                                    da.g = {gg.ntiles, gg.tile_exp, gg.tile_s0, gg.tile_n, grp_tiles_cap};
                                    da.slots = gg.slots; da.slots_cap = grp_slots_cap;
                                    da.P = xHp; da.pp = xhpp; da.p_cap = xHp_u16; da.p_rows = s3_p_rows; da.one = false;
                                    da.Y = yk; da.ldy = E; da.y_rows = K; da.y_cap = yk_floats;
                                    dn_slm_plan.emplace(nvsp::Small3SlmDnPlan::make(da));
                                } catch (const std::invalid_argument &) {
                                    dn_slm_plan.reset();
                                }
                                if (dn_slm_plan.has_value()) {
                                    pr("moe_down", nvsp::launch_small3_slm_dn(d.q, *dn_slm_plan));
                                    dn_slm_done = true;
                                }
                            }
                            if (!dn_slm_done) {
                            if (nvsp_view_dn[ip].ok()) {
                                nvsp::Small3ViewArgs sa{};
                                sa.cert = nvsp_view_dn[ip];
                                sa.mode = 1; sa.cols = nff; sa.nff = nff; sa.ncol = E; sa.nrb = E / 32; sa.tiles = tl;
                                sa.g = {gg.ntiles, gg.tile_exp, gg.tile_s0, gg.tile_n, grp_tiles_cap};
                                sa.P = xHp; sa.pp = xhpp; sa.p_cap = xHp_u16; sa.p_rows = s3_p_rows; sa.one = false;
                                sa.S = xS; sa.s_cap = xS_floats;
                                const nvsp::Small3Plan sp = nvsp::Small3Plan::make(sa);
                                pr("moe_down", nvsp::launch_small3<nvsp::Arm::SEP_PACK, 1>(d.q, sp));
                            } else
#endif
                            {
                                const size_t dn_wb = dn_w_bytes[ip];
                                const bool s3s4_dn_ok = s3p_on && s3p_scale4_on &&
                                                        s3s4::shape_ok(nff, E / 32, s3s4::SR_DEF) &&
                                                        tl >= 0 && ne_wt > 0 && E > 0 && (E % 32) == 0 &&
                                                        (ds % alignof(uint64_t)) == 0 &&
                                                        (reinterpret_cast<uintptr_t>(dv.p) % alignof(uint64_t)) == 0 &&
                                                        s3s4::a_ok(xHp, xhpp, nff) &&
                                                        dn_wb >= (size_t)ne_wt * ds &&
                                                        grp_tiles_cap >= (size_t)tl && xHp_u16 >= (size_t)3 * xhpp &&
                                                        xS_floats >= (size_t)tl * (size_t)ndn * (size_t)SB_MAX * (size_t)E;
                                if (s3s4_dn_ok) {
                                    s3s4::Input in{};
                                    in.W = dv.p; in.estride = ds; in.cols = nff; in.nff = nff; in.ncol = E;
                                    in.nrb = E / 32; in.n_expert = ne_wt; in.tiles = tl;
                                    in.mmax = SB_MAX; in.mode = 1; in.sr = s3s4::SR_DEF; in.abr = s3s4::ABR_DEF;
                                    in.ntiles = gg.ntiles; in.tile_n = gg.tile_n; in.tile_s0 = gg.tile_s0; in.tile_exp = gg.tile_exp;
                                    in.P = xHp; in.pp = xhpp; in.p_rows = s3_p_rows; in.one = false; in.S = xS;
                                    in.w_bytes = dn_wb; in.ntiles_i32 = 1;
                                    in.tile_n_i32 = grp_tiles_cap; in.tile_s0_i32 = grp_tiles_cap; in.tile_exp_i32 = grp_tiles_cap;
                                    in.p_u16 = xHp_u16; in.s_floats = xS_floats;
                                    const s3s4::Plan plan = s3s4::Plan::make(in);
                                    pr("moe_down", s3s4::launch_exact<SB_MAX, 1, s3s4::SR_DEF, s3s4::ABR_DEF>(d.q, plan));
                                } else if (s3p_on && s3p::shape_ok(nff, E / 32, 4, 1) && tl >= 0 && nvd::a_ok(xHp, xhpp, nff))
                                    pr("moe_down", s3p::small3p<SB_MAX, 1, 4, 1, 0x3>(d.q, dv.p, ds, nff, nff, E, E / 32, gg, tl, xHp, xhpp, false, xS));
                                else
                                    pr("moe_down", xm::small3<SB_MAX, 1, 4, 1, 0, 2>(d.q, dv.p, ds, nff, nff, E, E / 32, gg, tl, xHp, xhpp, false, xS));
                            }
                            yseg = fz::YSeg{xS, gg.sloc, ndn, mm}; // ffn_tail adds the down product's segments
#ifndef INK_WIDE_MULTI
                            }
#endif
                        }
                    } else { // super-tiles of up to 4 tiles of 16 slots x 4 blocks of 16 rows per work-group, passes of xch tokens
                        for (int c0 = 0; c0 < an; c0 += xch) {
                            const int nt = std::min(xch, an - c0), kc = nt * h.n_used;
                            const int tiles = MoeGroups::max_tiles(ne_wt, kc), stb = xm::Super::bound(ne_wt, kc, 4);
#ifndef INK_WIDE_MULTI
                            if (tp2_prefill && !tp2_nff_split) {
                                const size_t ids_off = (size_t)c0 * (size_t)h.n_used;
                                tp2m::PrefillGroupSpec pgs{};
                                pgs.ids = eids + ids_off;
                                pgs.ids_cap = ids_off <= eids_cap ? eids_cap - ids_off : 0;
                                pgs.ecount = grp.ecount; pgs.ecount_cap = (size_t)h.n_expert;
                                pgs.ntiles = grp.ntiles; pgs.ntiles_cap = 1;
                                pgs.tile_exp = grp.tile_exp; pgs.tile_exp_cap = grp_tiles_cap;
                                pgs.tile_s0 = grp.tile_s0; pgs.tile_s0_cap = grp_tiles_cap;
                                pgs.tile_n = grp.tile_n; pgs.tile_n_cap = grp_tiles_cap;
                                pgs.slots = grp.slots; pgs.slots_cap = grp_slots_cap;
                                pgs.K = kc; pgs.e_lo = tp2_e_lo; pgs.e_hi = tp2_e_hi;
                                pr("tp2_pf_group", tp2m::launch_prefill_group(d.q, tp2m::PrefillGroupPlan::make(pgs)));
                                pr("moe_group", xm::super_tiles(d.q, grp, ne_wt, xst));
                                pr("moe_tiles", xm::split_gather8(d.q, grp, tiles, fx + (size_t)c0 * E, E, h.n_used, E, xP));
                            } else
#endif
                            {
                                pr("moe_group", moe_group(d.q, eids + (size_t)c0 * h.n_used, kc, h.n_expert, grp));
                                pr("moe_group", xm::super_tiles(d.q, grp, h.n_expert, xst));
                                if (moe_split_once && nt >= 64)
                                    pr("moe_tiles", xm::split_gather8_once(d.q, grp, tiles, nt, fx + (size_t)c0 * E, E, h.n_used, E, xP));
                                else
                                    pr("moe_tiles", xm::split_gather8(d.q, grp, tiles, fx + (size_t)c0 * E, E, h.n_used, E, xP));
                            }
                            const bool use_prod2pp = prod2_ppair_on && E > 0 && E % 64 == 0 && nff > 0 && nff % 64 == 0 &&
                                                     (nff / 16) % 4 == 0 && (E / 32) % 4 == 0 && xst.sm == 4 && stb >= 0 &&
                                                     gv.p && dv.p && xP && xHp && yk && grp.tile_exp && grp.tile_s0 &&
                                                     grp.tile_n && grp.slots && xst.t0 && xst.n && xst.count;
#ifndef INK_WIDE_MULTI
                            const size_t chunk_tiles_cap = std::min<size_t>((size_t)tiles, grp_tiles_cap);
                            const size_t chunk_slots_cap = std::min<size_t>((size_t)kc, grp_slots_cap);
                            const size_t chunk_y_off = (size_t)c0 * (size_t)h.n_used * (size_t)E;
                            const size_t chunk_y_cap = chunk_y_off <= yk_floats ? yk_floats - chunk_y_off : 0;
                            if (nvsp_view_gu[ip].ok()) {
                                nvsp::Prod2ViewArgs pa{};
                                pa.cert = nvsp_view_gu[ip];
                                pa.sm = 4; pa.sr = 4; pa.kc = 4; pa.mode = 0;
                                pa.cols = E; pa.nff = nff; pa.nrb = nff / 16; pa.stb = stb;
                                pa.g = {grp.tile_exp, grp.tile_s0, grp.tile_n, grp.slots, chunk_tiles_cap, chunk_slots_cap};
                                pa.st = {xst.t0, xst.n, xst.count, xst.sm, xst_cap};
                                pa.P = xP; pa.p_cap = xnp_u16;
                                pa.escale = aop.escale; pa.escale_cap = gu_esc_cap;
                                pa.beta = aop.beta; pa.lb = aop.lb;
                                pa.Hp = xHp; pa.hp_cap = xnh_u16;
                                if (nvsp_raw8_gu[ip]) {
                                    const nvsp::Prod2Raw8Plan rp = nvsp::Prod2Raw8Plan::make(
                                        nvsp::Prod2Raw8ViewArgs{pa, nvsp_raw8_gu[ip], nvsp_raw8_gu_u32[ip], nullptr, 0});
                                    pr("moe_gate_up", nvsp::launch_prod2_raw8_only<4, 4, 4, 0>(d.q, rp));
                                } else {
                                    if (!nvsp_scratch || nvsp_scratch_u32 < nvsp::sc_scratch_need_u32(pa.cert.geo()))
                                        throw std::runtime_error("nvsp: scratch-backed gate_up tensor missing valid nvsp_scratch");
                                    const int32_t *ec_p = (grp.ecount && grp_ecount_cap >= (size_t)pa.cert.geo().ne) ? grp.ecount : nullptr;
                                    const size_t ec_c = ec_p ? grp_ecount_cap : 0;
                                    const nvsp::Prod2Raw8Plan rp = nvsp::Prod2Raw8Plan::make(
                                        nvsp::Prod2Raw8ViewArgs{pa, nvsp_scratch, nvsp_scratch_u32, ec_p, ec_c});
                                    pr("moe_gate_up", nvsp::launch_prod2_via_scratch<4, 4, 4, 0>(d.q, rp));
                                }
                            } else
#endif
                            if (use_prod2pp)
                                pr("moe_gate_up", pp2::prod2pp<4, 4, 4, 0, pp2::PROD>(d.q, gv.p, gs, E, nff, nff / 16, grp, xst, stb, xP, aop, xHp, nullptr, 0));
                            else
                                pr("moe_gate_up", xm::prod2<4, 4, 4, 0>(d.q, gv.p, gs, E, nff, nff / 16, grp, xst, stb, xP, aop, xHp, nullptr, 0));
#ifndef INK_WIDE_MULTI
                            if (nvsp_view_dn[ip].ok()) {
                                nvsp::Prod2ViewArgs pa{};
                                pa.cert = nvsp_view_dn[ip];
                                pa.sm = 4; pa.sr = 4; pa.kc = 4; pa.mode = 1;
                                pa.cols = nff; pa.nff = nff; pa.nrb = E / 32; pa.stb = stb;
                                pa.g = {grp.tile_exp, grp.tile_s0, grp.tile_n, grp.slots, chunk_tiles_cap, chunk_slots_cap};
                                pa.st = {xst.t0, xst.n, xst.count, xst.sm, xst_cap};
                                pa.P = xHp; pa.p_cap = xnh_u16;
                                pa.Y = yk + chunk_y_off; pa.ldy = E; pa.y_rows = kc; pa.y_cap = chunk_y_cap;
                                if (nvsp_raw8_dn[ip]) {
                                    const nvsp::Prod2Raw8Plan rp = nvsp::Prod2Raw8Plan::make(
                                        nvsp::Prod2Raw8ViewArgs{pa, nvsp_raw8_dn[ip], nvsp_raw8_dn_u32[ip], nullptr, 0});
                                    pr("moe_down", nvsp::launch_prod2_raw8_only<4, 4, 4, 1>(d.q, rp));
                                } else {
                                    if (!nvsp_scratch || nvsp_scratch_u32 < nvsp::sc_scratch_need_u32(pa.cert.geo()))
                                        throw std::runtime_error("nvsp: scratch-backed down tensor missing valid nvsp_scratch");
                                    const int32_t *ec_p = (grp.ecount && grp_ecount_cap >= (size_t)pa.cert.geo().ne) ? grp.ecount : nullptr;
                                    const size_t ec_c = ec_p ? grp_ecount_cap : 0;
                                    const nvsp::Prod2Raw8Plan rp = nvsp::Prod2Raw8Plan::make(
                                        nvsp::Prod2Raw8ViewArgs{pa, nvsp_scratch, nvsp_scratch_u32, ec_p, ec_c});
                                    pr("moe_down", nvsp::launch_prod2_via_scratch<4, 4, 4, 1>(d.q, rp));
                                }
                            } else
#endif
                            if (use_prod2pp)
                                pr("moe_down", pp2::prod2pp<4, 4, 4, 1, pp2::PROD>(d.q, dv.p, ds, nff, nff, E / 32, grp, xst, stb, xHp, aop, nullptr,
                                                                                    yk + (size_t)c0 * h.n_used * E, E));
                            else
                                pr("moe_down", xm::prod2<4, 4, 4, 1>(d.q, dv.p, ds, nff, nff, E / 32, grp, xst, stb, xHp, aop, nullptr,
                                                                     yk + (size_t)c0 * h.n_used * E, E));
                        }
                    }
                } else if (xq && gv.kind == K_XQ && dv.kind == K_XQ) { // layers 20-23 on the matrix engines (xmx_q.hpp), every step size the same bits
#ifndef INK_WIDE_MULTI
                    const int ne_wt = tp2_active ? tp2_ne_local : h.n_expert;
                    const float *gu_esc = f32(l.gate_up_s);
                    if (tp2_active && gu_esc &&
                        (ip >= (int)mfo_escale_floats.size() || mfo_escale_floats[ip] < (size_t)tp2_e_lo + (size_t)tp2_ne_local))
                        throw std::runtime_error("tp2: gate_up_s scale extent smaller than local expert range");
                    const float *gu_esc_loc = (tp2_active && gu_esc) ? (gu_esc + tp2_e_lo) : gu_esc;
                    const size_t gu_esc_cap = (gu_esc && ip < (int)mfo_escale_floats.size())
                        ? (tp2_active ? (mfo_escale_floats[ip] > (size_t)tp2_e_lo ? mfo_escale_floats[ip] - (size_t)tp2_e_lo : 0)
                                      : mfo_escale_floats[ip])
                        : 0;
                    const xm::ActOp aop{gu_esc_loc, h.situ_beta, h.situ_linear_beta};
#else
                    const int ne_wt = h.n_expert;
                    const xm::ActOp aop{f32(l.gate_up_s), h.situ_beta, h.situ_linear_beta};
#endif
                    const int nff = nff_loc, fg = xq::fmt_of(gw.t->type), fd = xq::fmt_of(l.down.t->type), nb = E / 32;
                    const size_t ds = dv.rb * (size_t)l.down.t->ne[1];
                    const bool kq = fg == xq::F_Q4_K || fg == xq::F_Q5_K;
#ifdef INK_WIDE_MULTI
                    const bool use_wide_q = wide_cfg.wide_xq && an == ntok && multi::wide_moe_rows(ntok);
                    if (use_wide_q) {
                        const int ch = xw::chunk_bound(K, h.n_expert), prs = xw::padded_bound(K);
                        if (!mrpw_done) {
                            pr("moe_group", moe_group(d.q, eids, K, h.n_expert, grp));
                            pr("moe_plan", xw::plan_wide(d.q, eids, K, h.n_expert, grp, wide_xq.p));
                        }
                        pr("moe_tiles", xw::split_once_wide(d.q, wide_xq.p, ntok, h.n_used, fx, E, E, wide_xq.P, wide_xq.pp));
                        if (kq) pr("moe_xsum", xq::xsum(d.q, fx, E, nullptr, 0, ntok, E, xqX));
                        if (!try_run_wide_xq_direct(INK_MOE_GU_XQ, INK_MOE_DN_XQ, fg, fd, gv.p, gs, dv.p, ds, E, nff, grp, ch, prs, aop)) {
                            pr(INK_MOE_GU_XQ, xqw::small_q_wide<0>(d.q, fg, gv.p, gs, E, nff, 2 * nff, grp, wide_xq.p, ch, prs,
                                                                   wide_xq.P, wide_xq.pp, xqX, h.n_used, aop, wide_xq.Hp, wide_xq.hpp, nullptr, 0));
                            pr(INK_MOE_DN_XQ, xqw::small_q_wide<1>(d.q, fd, dv.p, ds, nff, nff, E, grp, wide_xq.p, ch, prs,
                                                                   wide_xq.Hp, wide_xq.hpp, nullptr, h.n_used, aop, nullptr, 0, yk, E));
                        }
                    } else
#endif
                    if (ntok <= SB_MAX) { // a sub-group per (tile, 16 rows) over all inputs
                        const bool one1 = ntok == 1;
                        MoeGroups gg = grp;
#ifndef INK_WIDE_MULTI
                        if (tp2_decode && !tp2_nff_split) {
                            if (one1) {
                                if (!xp1) pr("moe_tiles", fxl1 ? xm::split_row_l(d.q, fxl1, E, xP) : xm::split_row(d.q, fx, E, xP));
                                if (kq) pr("moe_xsum", xq::xsum(d.q, nullptr, 0, xP, (size_t)E, 1, E, xqX));
                            } else {
                                pr("moe_tiles", xm::split_gather_c(d.q, grp, K, fx, E, h.n_used, E, xP, xpp));
                                if (kq) pr("moe_xsum", xq::xsum(d.q, fx, E, nullptr, 0, an, E, xqX));
                            }
                        } else
#endif
                        if (one1) { // tile k = slot k, its input row split once (by the norm: xp1)
                            gg = x1;
                            gg.tile_exp = eids;
                            if (!xp1) pr("moe_tiles", fxl1 ? xm::split_row_l(d.q, fxl1, E, xP) : xm::split_row(d.q, fx, E, xP));
                            if (kq) pr("moe_xsum", xq::xsum(d.q, nullptr, 0, xP, (size_t)E, 1, E, xqX));
                        } else {
                            if (!route_grouped) pr("moe_group", moe_group(d.q, eids, K, h.n_expert, grp));
                            pr("moe_tiles", xm::split_gather_c(d.q, grp, K, fx, E, h.n_used, E, xP, xpp));
                            if (kq) pr("moe_xsum", xq::xsum(d.q, fx, E, nullptr, 0, an, E, xqX));
                        }
                        if (one1) {
                            const bool gu_qd = xq_direct_on && (fg == xq::F_Q5_K || fg == xq::F_Q4_K || fg == xq::F_IQ4_XS) &&
                                               E > 0 && E % 256 == 0 && nff > 0 && nff % 16 == 0 && xqd::a4_ok(xP, (size_t)E, E);
                            const bool dn_qd = xq_direct_on && (fd == xq::F_Q5_0 || fd == xq::F_IQ4_NL) &&
                                               nff > 0 && nff % 64 == 0 && E > 0 && E % 64 == 0 && xqd::a4_ok(xHp, xhpp, nff);
                            if (gu_qd)
                                pr(INK_MOE_GU_XQ, xqd::full1<0, 5>(d.q, fg, gv.p, gs, E, nff, 2 * nff, gg, h.n_used, xP, (size_t)E, true, xqX, h.n_used, aop, xHp, xhpp, nullptr, 0));
                            else
                                pr(INK_MOE_GU_XQ, xq::full<1, 0>(d.q, fg, gv.p, gs, E, nff, 2 * nff, gg, h.n_used, xP, (size_t)E, true, xqX, h.n_used, aop, xHp, xhpp, nullptr, 0));
#ifndef INK_WIDE_MULTI
                            const bool xqdt_try = !tp2_active && xq_down_tail_on && ntok == 1 && an == 1 && ao == 0 && !mrows && !keep_states &&
                                                  st_tok == nullptr && yseg.ys == nullptr &&
                                                  (fd == xqdt::F_Q5_0 || fd == xqdt::F_IQ4_NL) &&
                                                  h.n_used == xqdt::NU && h.n_conv == xqdt::CONV_W &&
                                                  h.n_expert >= 1 && h.n_expert <= xqdt::NEXP_MAX;
#else
                            const bool xqdt_try = xq_down_tail_on && ntok == 1 && an == 1 && ao == 0 && !mrows && !keep_states &&
                                                  st_tok == nullptr && yseg.ys == nullptr &&
                                                  (fd == xqdt::F_Q5_0 || fd == xqdt::F_IQ4_NL) &&
                                                  h.n_used == xqdt::NU && h.n_conv == xqdt::CONV_W &&
                                                  h.n_expert >= 1 && h.n_expert <= xqdt::NEXP_MAX;
#endif
                            if (xqdt_try) {
                                xqdt::PlanInput pi{};
                                pi.fmt = fd; pi.ntok = ntok; pi.n_used = h.n_used; pi.n_expert = h.n_expert;
                                pi.E = E; pi.nff = nff; pi.conv_w = h.n_conv; pi.off = 2 * kd + E;
                                pi.W = dv.p; pi.estride = ds; pi.w_bytes = dn_w_bytes[ip];
                                pi.ids = eids; pi.ids_elems = (size_t)h.n_used * (size_t)T;
                                pi.Hp = xHp; pi.hpp = xhpp; pi.hp_elems = xHp_u16;
                                pi.escale = f32(l.down_s); pi.escale_elems = pi.escale ? xq_down_s_floats[ip] : 0;
                                pi.wts = wts; pi.wts_elems = (size_t)h.n_used * (size_t)T;
                                pi.st_in = st_in; pi.st_in_elems = (size_t)conv_n;
                                pi.st_out = st_out; pi.st_out_elems = (size_t)conv_n;
                                pi.cw = f32(l.ffn_post_conv); pi.cw_elems = xq_conv_w_floats[ip];
                                pi.scale = fz::conv_scale(false);
                                pi.ffn_out = ffn_out + ao; pi.ffn_out_elems = (size_t)T * (size_t)E - ao;
                                pi.fi = fi + ao; pi.fi_elems = (size_t)T * (size_t)E - ao;
                                pi.out = lo + ao; pi.out_elems = (size_t)T * (size_t)E - ao;
                                pi.mr = mr; pi.st_tok = st_tok; pi.sst = sst;
                                if (xqdt::Plan::validate(pi)) {
                                    const auto plan = xqdt::Plan::make(pi);
                                    pr("moe_down_tail_xq", xqdt::launch(d.q, plan));
                                    dt_done = true;
                                }
                            }
                            if (!dt_done) {
#ifndef INK_WIDE_MULTI
                                if (tp2_decode && tp_down_combine_on && !dump.on() && an == 1 && yseg.ys == nullptr &&
                                    (fd == xqdt::F_Q5_0 || fd == xqdt::F_IQ4_NL) && h.n_used == tpdc::NU &&
                                    E >= tpdc::E_MIN && E <= tpdc::E_MAX && E % tpdc::STRIP == 0 &&
                                    nff >= tpdc::NFF_MIN && nff <= tpdc::NFF_MAX && nff % 64 == 0 && dn_w_bytes[ip] > 0) {
                                    const float *down_esc = f32(l.down_s);
                                    tpdc::XqSpec sp{};
                                    sp.fmt = fd; sp.W = dv.p; sp.estride = ds; sp.w_bytes = dn_w_bytes[ip];
                                    sp.E = E; sp.nff = nff; sp.ne_global = h.n_expert;
                                    sp.e_lo = tp2_e_lo; sp.e_hi = tp2_e_lo + tp2_ne_local;
                                    sp.Hp = xHp; sp.hpp = xhpp; sp.hp_cap = xHp_u16; sp.hp_rows = h.n_used;
                                    sp.ids = eids; sp.ids_cap = eids_cap;
                                    sp.sloc = tp2_nff_split ? nullptr : grp.sloc;
                                    sp.sloc_cap = tp2_nff_split ? 0 : grp_slots_cap;
                                    sp.wts = wts; sp.wts_cap = wts_cap;
                                    sp.escale = down_esc; sp.escale_cap = down_esc ? xq_down_s_floats[ip] : 0;
                                    sp.y_out = tp2_y_local; sp.y_out_cap = (size_t)SB_MAX * (size_t)E;
                                    pr("moe_down_tp_comb_xq", tpdc::launch_xq(d.q, tpdc::XqPlan::make(sp)));
                                    dt_done = true;
                                    tp2_comb_done = true;
                                } else
#endif
                                if (dn_qd)
                                    pr(INK_MOE_DN_XQ, xqd::full1<1, 5>(d.q, fd, dv.p, ds, nff, nff, E, gg, h.n_used, xHp, xhpp, false, nullptr, h.n_used, aop, nullptr, 0, yk, E));
                                else
                                    pr(INK_MOE_DN_XQ, xq::full<1, 1>(d.q, fd, dv.p, ds, nff, nff, E, gg, h.n_used, xHp, xhpp, false, nullptr, h.n_used, aop, nullptr, 0, yk, E));
                            }
                        } else {
#ifndef INK_WIDE_MULTI
                            const int xq_p_rows = SB_MAX * h.n_used + 8;
                            const int xq_tl = std::min(std::min(K, (int)grp_tiles_cap), xqs::slm_max_tiles(K, ne_wt));
                            if (mrows || !try_run_xsmall_q_slm_gu(INK_MOE_GU_XQ, ip, fg, gv.p, gs, ne_wt, E, nff, h.n_used, xq_tl, K, xq_p_rows, an,
                                                                  kq, gg, xpp, xhpp, aop, gu_esc_cap))
#endif
                            pr(INK_MOE_GU_XQ, xq::full<SB_MAX, 0>(d.q, fg, gv.p, gs, E, nff, 2 * nff, gg, K, xP, xpp, false, xqX, h.n_used, aop, xHp, xhpp, nullptr, 0));
#ifndef INK_WIDE_MULTI
                            if (mrows || !try_run_xsmall_q_slm_dn(INK_MOE_DN_XQ, ip, fd, dv.p, ds, ne_wt, nff, E, xq_tl, K, xq_p_rows, an,
                                                                  gg, xhpp))
#endif
                            pr(INK_MOE_DN_XQ, xq::full<SB_MAX, 1>(d.q, fd, dv.p, ds, nff, nff, E, gg, K, xHp, xhpp, false, nullptr, h.n_used, aop, nullptr, 0, yk, E));
                        }
                    } else { // xmx_moe's super-tiles and passes, the XQ prompt kernel
                        for (int c0 = 0; c0 < an; c0 += xch) {
                            const int nt = std::min(xch, an - c0), kc = nt * h.n_used;
                            const int tiles = MoeGroups::max_tiles(ne_wt, kc), stb = xm::Super::bound(ne_wt, kc, 4);
#ifndef INK_WIDE_MULTI
                            if (tp2_prefill && !tp2_nff_split) {
                                const size_t ids_off = (size_t)c0 * (size_t)h.n_used;
                                tp2m::PrefillGroupSpec pgs{};
                                pgs.ids = eids + ids_off;
                                pgs.ids_cap = ids_off <= eids_cap ? eids_cap - ids_off : 0;
                                pgs.ecount = grp.ecount; pgs.ecount_cap = (size_t)h.n_expert;
                                pgs.ntiles = grp.ntiles; pgs.ntiles_cap = 1;
                                pgs.tile_exp = grp.tile_exp; pgs.tile_exp_cap = grp_tiles_cap;
                                pgs.tile_s0 = grp.tile_s0; pgs.tile_s0_cap = grp_tiles_cap;
                                pgs.tile_n = grp.tile_n; pgs.tile_n_cap = grp_tiles_cap;
                                pgs.slots = grp.slots; pgs.slots_cap = grp_slots_cap;
                                pgs.K = kc; pgs.e_lo = tp2_e_lo; pgs.e_hi = tp2_e_hi;
                                pr("tp2_pf_group", tp2m::launch_prefill_group(d.q, tp2m::PrefillGroupPlan::make(pgs)));
                                pr("moe_group", xm::super_tiles(d.q, grp, ne_wt, xst));
                                pr("moe_tiles", xm::split_gather8(d.q, grp, tiles, fx + (size_t)c0 * E, E, h.n_used, E, xP));
                            } else
#endif
                            {
                                pr("moe_group", moe_group(d.q, eids + (size_t)c0 * h.n_used, kc, h.n_expert, grp));
                                pr("moe_group", xm::super_tiles(d.q, grp, h.n_expert, xst));
                                if (moe_split_once && nt >= 64)
                                    pr("moe_tiles", xm::split_gather8_once(d.q, grp, tiles, nt, fx + (size_t)c0 * E, E, h.n_used, E, xP));
                                else
                                    pr("moe_tiles", xm::split_gather8(d.q, grp, tiles, fx + (size_t)c0 * E, E, h.n_used, E, xP));
                            }
                            if (kq) {
                                pr("moe_xsum", xq::xsum(d.q, fx + (size_t)c0 * E, E, nullptr, 0, nt, E, xqX));
                                pr("moe_xsum", xq::xgather(d.q, grp, tiles, xqX, h.n_used, nb, xqXG));
                            }
                            pr(INK_MOE_GU_XQ, xq::prod<0>(d.q, fg, gv.p, gs, E, nff, nff / 16, grp, xst, stb, xP, xqXG, aop, xHp, nullptr, 0));
                            pr(INK_MOE_DN_XQ, xq::prod<1>(d.q, fd, dv.p, ds, nff, nff, E / 32, grp, xst, stb, xHp, nullptr, aop, nullptr,
                                                       yk + (size_t)c0 * h.n_used * E, E));
                        }
                    }
                } else if (ntok == 1 && xl_on) { // SITU writes the down product's inputs in lane order (gemv2.hpp xlane_at)
                    SituOp sl = so;
                    sl.ldo = (int)xlane_floats(h.n_ff);
                    pr("moe_gate_up", gemv_pair(d.q, gv, gv.p + (size_t)h.n_ff * gv.rb, gs, h.n_ff, eids, K, fxl, (int)xlane_floats(E),
                                                h.n_used, sl, gu_sgw, true));
                    pr("moe_down", gemv_routed_v(d.q, dv, eids, K, hb, sl.ldo, 1, yk, E, Tune{1, dn_sgw}, true));
                } else if (ntok == 1) {
                    pr("moe_gate_up", gemv_pair(d.q, gv, gv.p + (size_t)h.n_ff * gv.rb, gs, h.n_ff, eids, K, fx, E, h.n_used, so, gu_sgw));
                    pr("moe_down", gemv_routed_v(d.q, dv, eids, K, hb, h.n_ff, 1, yk, E, tune_routed(dv)));
                } else if (sbm) { // 2-8 tokens (5-8: passes of 4 slots): each chosen expert decoded once for its slots, inputs in lane order
                    const int amax = std::min(h.n_expert, K);
                    SituOp sl = so;
                    sl.ldo = (int)xlane_floats(h.n_ff);
                    if (!route_grouped) pr("moe_group", moe_group(d.q, eids, K, h.n_expert, grp));
                    if (gv.kind == K_NVFP4P && sb_np > 0) // several rows per sub-group, 8 values decoded at a time
                        pr("moe_gate_up", grouped_pair_t(d.q, gv, gv.p + (size_t)h.n_ff * gv.rb, gs, h.n_ff, grp, amax, fxls,
                                                         (int)xlane_floats(E), h.n_used, sl, an, sb_np, gu_sgw));
                    else
                        pr("moe_gate_up", grouped_pair_s(d.q, gv, gv.p + (size_t)h.n_ff * gv.rb, gs, h.n_ff, grp, amax, fxls,
                                                         (int)xlane_floats(E), h.n_used, sl, an, gu_sgw));
                    if (dv.kind == K_NVFP4P && sb_dr > 0)
                        pr("moe_down", grouped_rows_t(d.q, dv, grp, amax, hb, sl.ldo, yk, E, an, sb_dr, dn_sgw));
                    else
                        pr("moe_down", grouped_rows_s(d.q, dv, grp, amax, hb, sl.ldo, yk, E, an, dn_sgw));
                } else if (ntok >= tile_min && Xt) {
                    // many tokens: tiles of 16 slots of one expert, one slot per lane, weights decoded once per tile
                    // (tok_tiles.hpp, any expert format; bench_moe 512 tokens: NVFP4 gate|up 18.7 -> 8.8 ms, down
                    // 10.4 -> 4.3; layers 20-23 on their decode copies (the only copy when ink_run skips the file
                    // layout) gate|up 25-42 -> 8.2-8.9, down 17-19 -> 3.9-4.1)
                    const int tiles = MoeGroups::max_tiles(h.n_expert, K);
                    if (!route_grouped) pr("moe_group", moe_group(d.q, eids, K, h.n_expert, grp));
                    if (tile_gather_sgw() > 0 && E % 128 == 0 && E % 4 == 0)
                        pr("moe_tiles", tile_gather_l(d.q, grp, tiles, fx, E, h.n_used, E, Xt, tile_gather_sgw()));
                    else pr("moe_tiles", tile_gather(d.q, grp, tiles, fx, E, h.n_used, E, Xt));
                    // NVFP4 (INK_TILE_V2, default on; the same values): 32 sub-groups per work-group (tile_sgw2), so the
                    // lookup tables are filled once per 32 sub-groups; gate|up 4 rows and down 4 rows (through the tables
                    // too) per sub-group, two tiles one after another (bench_moe 1,024 tokens, card 3: gate|up 11,730 ->
                    // 7,594 us, down 6,448 -> 3,989; 512 tokens 6,369 -> 4,194 and 3,526 -> 2,195)
                    if (tile_v2 && gv.kind == K_NVFP4P && tile_lut)
                        pr(mlabel("moe_gate_up", gv), slot_pair_g2(d.q, gv, gv.p + (size_t)h.n_ff * gv.rb, gs, h.n_ff, grp, tiles, Xt, so, Ht, 2, false, false));
                    else if (tile_x2().ng > 0 && exp_x2_kind(gv))
                        pr(mlabel("moe_gate_up", gv), slot_pair_x2(d.q, gv, gv.p + (size_t)h.n_ff * gv.rb, gs, h.n_ff, grp, tiles, Xt, so, Ht,
                                                                   tile_x2().ng, tile_x2().pair != 0, tile_x2().sgw));
                    else
                        pr(mlabel("moe_gate_up", gv), slot_pair_g(d.q, gv, gv.p + (size_t)h.n_ff * gv.rb, gs, h.n_ff, grp, tiles, Xt, so, Ht, 2));
                    if (tile_v2 && dv.kind == K_NVFP4P)
                        pr(mlabel("moe_down", dv), slot_rows_g2(d.q, dv, grp, tiles, Ht, yk, E, 4, false, false, tile_lut));
                    else if (tile_x2().r > 0 && exp_x2_kind(dv))
                        pr(mlabel("moe_down", dv), slot_rows_x2(d.q, dv, grp, tiles, Ht, yk, E, tile_x2().r, tile_x2().pair != 0, tile_x2().sgw));
                    else pr(mlabel("moe_down", dv), slot_rows_g(d.q, dv, grp, tiles, Ht, yk, E, 2));
                } else { // several tokens: each chosen expert decoded once per 8 slots
                    const int amax = std::min(h.n_expert, K);
                    if (!route_grouped) pr("moe_group", moe_group(d.q, eids, K, h.n_expert, grp));
                    pr("moe_gate_up", grouped_pair(d.q, gv, gv.p + (size_t)h.n_ff * gv.rb, gs, h.n_ff, grp, amax, fx, E, h.n_used, so, 2));
                    pr("moe_down", grouped_rows(d.q, dv, grp, amax, hb, h.n_ff, yk, E, 2));
                }
            }
#undef INK_MOE_GU_XQ
#undef INK_MOE_DN_XQ
#ifndef INK_WIDE_MULTI
            if (tp2_decode) {
                const size_t y_cap = (size_t)SB_MAX * (size_t)E;
                const size_t vec_f = (size_t)an * (size_t)E;
                const size_t vec_b = vec_f * sizeof(float);
                if (!tp2_comb_done) {
                    const bool seg = yseg.ys != nullptr;
                    const float *down_esc = f32(l.down_s);
                    tp2m::CombineSpec cs{};
                    cs.segmented = seg;
                    cs.y_src = seg ? yseg.ys : yk;
                    cs.y_src_cap = seg ? xS_floats : yk_floats;
                    const bool use_x1_sloc = tp2_nff_split && (ntok == 1);
                    cs.sloc = use_x1_sloc ? x1.sloc : grp.sloc;
                    cs.sloc_cap = use_x1_sloc ? (size_t)h.n_used : grp_slots_cap;
                    cs.ids = eids; cs.ids_cap = eids_cap;
                    cs.wts = wts; cs.wts_cap = wts_cap;
                    cs.escale = down_esc; cs.escale_cap = down_esc ? xq_down_s_floats[ip] : 0;
                    cs.y_out = tp2_y_local; cs.y_out_cap = y_cap;
                    cs.ntok = an; cs.E = E;
                    if (seg) {
                        cs.tiles = std::min(K, (int)grp_tiles_cap);
                        cs.nseg = yseg.nseg;
                        cs.mmax = yseg.mmax;
                    }
                    if (!try_run_tp2_combine_all8(cs)) {
                        pr("tp2_combine", tp2m::launch_local_combine(d.q, tp2m::CombinePlan::make(cs)));
                    }
                }

                const int buf = tp2m::next_exchange_slot(tp2_exch_idx);
                const size_t n_elems = (size_t)an * (size_t)E;
                d.q.memcpy(tp2->h_y[tp2_rank][buf].data(), tp2_y_local, vec_b);
                tp2_sync();
                tp2->bar.arrive("tp: peer aborted during MoE exchange");

                const size_t act_f = act_e_bytes / sizeof(float);
                const size_t rem_e = (size_t)ao <= act_f ? act_f - (size_t)ao : 0;
                if (tp2_world == 2) {
                    d.q.memcpy(tp2_y_peer, tp2->h_y[tp2_rank ^ 1][buf].data(), vec_b);
                    tp2m::AddConvTailSpec ats{};
                    ats.y_a = (tp2_rank == 0) ? tp2_y_local : tp2_y_peer;
                    ats.y_b = (tp2_rank == 0) ? tp2_y_peer : tp2_y_local;
                    ats.y_a_cap = y_cap; ats.y_b_cap = y_cap;
                    ats.st_in = st_in; ats.st_in_cap = conv_slot_floats;
                    ats.st_out = st_out; ats.st_out_cap = conv_slot_floats;
                    ats.cw = f32(l.ffn_post_conv); ats.cw_cap = xq_conv_w_floats[ip];
                    ats.fi = fi + ao; ats.fi_cap = rem_e;
                    ats.ffn_out = ffn_out + ao; ats.ffn_out_cap = rem_e;
                    ats.out = lo + ao; ats.out_cap = rem_e;
                    ats.st_tok = (st_tok && an > 1) ? st_tok : nullptr;
                    ats.st_tok_cap = ats.st_tok ? (cst_floats > (size_t)il * conv_n ? cst_floats - (size_t)il * conv_n : 0) : 0;
                    ats.sst = ats.st_tok ? sst : 0;
                    ats.off = 2 * kd + E; ats.E = E; ats.ntok = an;
                    ats.scale = fz::conv_scale(false);
                    pr("tp2_add_conv_tail", tp2m::launch_add_conv_tail(d.q, tp2m::AddConvTailPlan::make(ats)));
                } else {
                    const float *sum_src = nullptr;
                    if (tp_shared_sum_on && n_elems >= tp2m::SHARED_SUM_MIN) {
                        size_t lo_i = 0, hi_i = 0;
                        tp2m::partition_range_16(n_elems, tp2_rank, tp2_world, lo_i, hi_i);
                        if (hi_i > lo_i) {
                            tp2m::reduce_sum_f32_4(tp2->h_y[0][buf].data() + lo_i, tp2->h_y[1][buf].data() + lo_i,
                                                   tp2->h_y[2][buf].data() + lo_i, tp2->h_y[3][buf].data() + lo_i,
                                                   tp2->h_sum_shared[buf].data() + lo_i, hi_i - lo_i);
                        }
                        tp2->bar.arrive("tp: peer aborted during MoE shared reduce");
                        sum_src = tp2->h_sum_shared[buf].data();
                    } else {
                        tp2m::reduce_sum_f32_4(tp2->h_y[0][buf].data(), tp2->h_y[1][buf].data(),
                                               tp2->h_y[2][buf].data(), tp2->h_y[3][buf].data(),
                                               tp2->h_sum[tp2_rank][buf].data(), n_elems);
                        sum_src = tp2->h_sum[tp2_rank][buf].data();
                    }
                    d.q.memcpy(tp2_y_peer, sum_src, vec_b);
                    tp2m::ConvTailSpec cts{};
                    cts.moe_sum = tp2_y_peer; cts.moe_sum_cap = y_cap;
                    cts.st_in = st_in; cts.st_in_cap = conv_slot_floats;
                    cts.st_out = st_out; cts.st_out_cap = conv_slot_floats;
                    cts.cw = f32(l.ffn_post_conv); cts.cw_cap = xq_conv_w_floats[ip];
                    cts.fi = fi + ao; cts.fi_cap = rem_e;
                    cts.ffn_out = ffn_out + ao; cts.ffn_out_cap = rem_e;
                    cts.out = lo + ao; cts.out_cap = rem_e;
                    cts.st_tok = (st_tok && an > 1) ? st_tok : nullptr;
                    cts.st_tok_cap = cts.st_tok ? (cst_floats > (size_t)il * conv_n ? cst_floats - (size_t)il * conv_n : 0) : 0;
                    cts.sst = cts.st_tok ? sst : 0;
                    cts.off = 2 * kd + E; cts.E = E; cts.ntok = an;
                    cts.scale = fz::conv_scale(false);
                    pr("tp2_conv_tail", tp2m::launch_conv_tail(d.q, tp2m::ConvTailPlan::make(cts)));
                }
                tp2_tail_done = true;
            } else if (tp2_prefill) {
                // Opt-in INK_TP2/INK_TP4 prefill contract: identical reduction tree to decode -> 0-ULP prefill == decode parity
                const float *down_esc = f32(l.down_s);
                const size_t act_f = act_e_bytes / sizeof(float);
                const size_t rem_e = (size_t)ao <= act_f ? act_f - (size_t)ao : 0;
                const size_t rem_moe = (size_t)ao <= tp2_moe_floats ? tp2_moe_floats - (size_t)ao : 0;
                tp2m::PrefillCombineSpec pcs{};
                pcs.y_src = yk; pcs.y_src_cap = yk_floats;
                pcs.ids = eids; pcs.ids_cap = eids_cap;
                pcs.wts = wts; pcs.wts_cap = wts_cap;
                pcs.escale = down_esc; pcs.escale_cap = down_esc ? xq_down_s_floats[ip] : 0;
                pcs.y_out = moe + ao; pcs.y_out_cap = rem_moe;
                pcs.ntok = an; pcs.E = E;
                pcs.e_lo = tp2_e_lo; pcs.e_hi = tp2_e_hi;
                pr("tp2_pf_combine", tp2m::launch_prefill_combine(d.q, tp2m::PrefillCombinePlan::make(pcs)));

                for (int p0 = 0; p0 < an; p0 += tp2m::PF_CHUNK) {
                    const int pn = std::min(tp2m::PF_CHUNK, an - p0);
                    const size_t p_off = (size_t)p0 * (size_t)E;
                    const size_t p_elems = (size_t)pn * (size_t)E;
                    const size_t p_bytes = p_elems * sizeof(float);
                    const int buf = tp2m::next_exchange_slot(tp2_exch_idx);
                    d.q.memcpy(tp2->h_y_pf[tp2_rank][buf].data(), moe + ao + p_off, p_bytes);
                    tp2_sync();
                    tp2->bar.arrive("tp: peer aborted during prefill MoE exchange");
                    if (tp2_world == 2) {
                        d.q.memcpy(ffn_out + ao + p_off, tp2->h_y_pf[tp2_rank ^ 1][buf].data(), p_bytes);
                    } else {
                        size_t lo = 0, hi = 0;
                        tp2m::partition_range_16(p_elems, tp2_rank, tp2_world, lo, hi);
                        if (hi > lo) {
                            tp2m::reduce_sum_f32_4(tp2->h_y_pf[0][buf].data() + lo, tp2->h_y_pf[1][buf].data() + lo,
                                                   tp2->h_y_pf[2][buf].data() + lo, tp2->h_y_pf[3][buf].data() + lo,
                                                   tp2->h_sum_pf[buf].data() + lo, hi - lo);
                        }
                        tp2->bar.arrive("tp: peer aborted during prefill MoE reduce");
                        d.q.memcpy(moe + ao + p_off, tp2->h_sum_pf[buf].data(), p_bytes);
                    }
                }

                if (tp2_world == 2) {
                    tp2m::AddInPlaceSpec ais{};
                    ais.dst = moe + ao; ais.dst_cap = rem_moe;
                    ais.peer = ffn_out + ao; ais.peer_cap = rem_e;
                    ais.count = (size_t)an * (size_t)E;
                    ais.swap_order = (tp2_rank == 1);
                    pr("tp2_pf_add", tp2m::launch_add_inplace(d.q, tp2m::AddInPlacePlan::make(ais)));
                }

                tp2m::ConvTailLargeSpec cts{};
                cts.moe_sum = moe + ao; cts.moe_sum_cap = rem_moe;
                cts.st_in = st_in; cts.st_in_cap = conv_slot_floats;
                cts.st_out = st_out; cts.st_out_cap = conv_slot_floats;
                cts.cw = f32(l.ffn_post_conv); cts.cw_cap = xq_conv_w_floats[ip];
                cts.fi = fi + ao; cts.fi_cap = rem_e;
                cts.ffn_out = ffn_out + ao; cts.ffn_out_cap = rem_e;
                cts.out = lo + ao; cts.out_cap = rem_e;
                cts.st_tok = (st_tok && an > 1) ? st_tok : nullptr;
                cts.st_tok_cap = cts.st_tok ? (cst_floats > (size_t)il * conv_n ? cst_floats - (size_t)il * conv_n : 0) : 0;
                cts.sst = cts.st_tok ? sst : 0;
                cts.off = 2 * kd + E; cts.E = E; cts.ntok = an;
                cts.scale = fz::conv_scale(false);
                pr("tp2_pf_conv_tail", tp2m::launch_conv_tail_large(d.q, tp2m::ConvTailLargePlan::make(cts)));
                tp2_tail_done = true;
            }
#endif
            // Short same-sequence checks only. Flat L20-23 y and the five-segment NVFP4 YSeg use the same reuse kernel;
            // other counts/layouts and every multi-sequence row keep their original tail. dump.on() also forces lq0 = 0,
            // so an == ntok here and the unchanged dump.put calls below observe the reused path's words.
            const bool reuse_ffn = ffn_reuse && !mrows && ntok >= 2 && ntok <= SB_MAX && an == ntok && E > 0 &&
                                   h.n_used > 0 && h.n_used <= 8 &&
                                   (!yseg.ys || (yseg.sloc && yseg.nseg == 5 && yseg.mmax >= an));
#ifndef INK_WIDE_MULTI
            if (tp2_tail_done) {
                // tp2_conv_tail already stored ffn_out, lo, st_out, and optional st_tok
            } else
#endif
            if (dt_done) {
                // moe_down_tail already stored the plain ffn_tail's words; it is taken only where that tail would run
                if (ntok != 1 || mr || yseg.ys || reuse_ffn) throw std::logic_error("engine: moe_down_tail outside the plain one-token ffn_tail");
            } else if (!mrows && ntok >= 64 && fz::ffn_tail_tt() > 0)
                pr("ffn_tail", fz::ffn_tail_s(d.q, yk, f32(l.down_s), eids, wts, h.n_used, st_in, st_out, 2 * kd + E,
                                              f32(l.ffn_post_conv), fz::conv_scale(false), ffn_out + ao, fi + ao, lo + ao, E, an, fz::ffn_tail_tt(),
                                              st_tok, sst));
            else if (reuse_ffn) {
                const float *down_esc = f32(l.down_s);
                const size_t act_f = act_e_bytes / sizeof(float);
                const size_t st_need = (size_t)(2 * kd + 2 * E) * (size_t)ftrp::CONV_ST;
                const size_t st_tok_cap =
                    st_tok ? (cst_floats > (size_t)il * conv_n ? cst_floats - (size_t)il * conv_n : 0) : 0;
                bool ffn_tail_fast_done = false;
#ifndef INK_WIDE_MULTI
                if (ffn_tail_fast_on && !tp2_decode && ntok >= 4 && ntok <= ftfw::REUSE_NTOK_MAX &&
                    an == ntok && ao == 0 && h.n_used == ftfw::NU && h.n_conv == ftfw::CONV_W && K >= 1 &&
                    (!yseg.ys || (yseg.sloc != nullptr && yseg.nseg == ftfw::NSEG))) {
                    std::optional<ftfw::ReusePlan> rplan;
                    try {
                        ftfw::ReuseInput ri{};
                        ri.ys = yseg.ys; ri.sloc = yseg.ys ? yseg.sloc : nullptr;
                        ri.y = yseg.ys ? nullptr : yk;
                        ri.escale = down_esc; ri.ids = down_esc ? eids : nullptr; ri.wts = wts;
                        ri.st_in = st_in; ri.st_out = st_out; ri.cw = f32(l.ffn_post_conv);
                        ri.fi = fi; ri.ffn_out = ffn_out; ri.out = lo; ri.st_tok = st_tok;
                        ri.ntok = ntok; ri.E = E; ri.nu = h.n_used;
                        ri.nseg = yseg.ys ? yseg.nseg : 0;
                        ri.tiles = yseg.ys ? K : 0; ri.mmax = yseg.ys ? yseg.mmax : 0;
                        ri.n_expert = h.n_expert; ri.off = 2 * kd + E;
                        ri.sst = st_tok ? sst : 0; ri.scale = fz::conv_scale(false);
                        ri.ys_floats = yseg.ys ? xS_floats : 0;
                        ri.sloc_i32 = yseg.ys ? grp_slots_cap : 0;
                        ri.y_floats = yseg.ys ? 0 : yk_floats;
                        ri.ids_i32 = down_esc ? eids_cap : 0;
                        ri.escale_floats = down_esc ? xq_down_s_floats[ip] : 0;
                        ri.wts_floats = wts_cap;
                        ri.st_in_floats = conv_slot_floats; ri.st_out_floats = conv_slot_floats;
                        ri.cw_floats = xq_conv_w_floats[ip];
                        ri.fi_floats = act_f; ri.ffn_out_floats = act_f; ri.out_floats = act_f;
                        ri.st_tok_floats = st_tok_cap;
                        rplan.emplace(ftfw::ReusePlan::make(ri));
                    } catch (const std::invalid_argument &) {
                        rplan.reset();
                    }
                    if (rplan.has_value()) {
                        pr("ffn_tail", ftfw::launch_reuse_fast(d.q, *rplan));
                        ffn_tail_fast_done = true;
                    }
                }
#endif
                const bool use_ftrp =
                    !ffn_tail_fast_done &&
                    ffn_tail_par_on && ntok >= ftrp::NTOK_MIN && ntok <= 5 && an == ntok && ao == 0 &&
                    h.n_used == ftrp::NU && h.n_conv == ftrp::CONV_W && K >= 1 &&
                    yseg.ys != nullptr && yseg.sloc != nullptr && yseg.nseg == ftrp::NSEG &&
                    yseg.mmax >= ntok && yseg.mmax <= ftrp::MOE_TILE_MAX &&
                    xS_floats >= (size_t)K * (size_t)ftrp::NSEG * (size_t)yseg.mmax * (size_t)E &&
                    grp_slots_cap >= (size_t)K && wts_cap >= (size_t)K &&
                    (!down_esc || (eids_cap >= (size_t)K && h.n_expert >= 1 && xq_down_s_floats[ip] >= (size_t)h.n_expert)) &&
                    conv_slot_floats >= st_need && xq_conv_w_floats[ip] >= (size_t)E * (size_t)ftrp::CONV_W &&
                    act_f >= (size_t)ntok * (size_t)E &&
                    (!st_tok || (sst >= st_need && st_tok_cap >= (size_t)(ntok - 2) * sst + st_need));
                if (ffn_tail_fast_done) {
                } else if (use_ftrp) {
                    ftrp::TailInput ti{};
                    ti.ys = yseg.ys; ti.sloc = yseg.sloc; ti.escale = down_esc;
                    ti.ids = down_esc ? eids : nullptr; ti.wts = wts;
                    ti.st_in = st_in; ti.st_out = st_out; ti.cw = f32(l.ffn_post_conv);
                    ti.fi = fi; ti.ffn_out = ffn_out; ti.out = lo; ti.st_tok = st_tok;
                    ti.ntok = ntok; ti.E = E; ti.nu = h.n_used; ti.nseg = yseg.nseg;
                    ti.tiles = K; ti.mmax = yseg.mmax; ti.n_expert = h.n_expert;
                    ti.off = 2 * kd + E; ti.sst = st_tok ? sst : 0; ti.scale = fz::conv_scale(false);
                    ti.ys_floats = xS_floats; ti.sloc_i32 = grp_slots_cap;
                    ti.ids_i32 = down_esc ? eids_cap : 0; ti.escale_floats = down_esc ? xq_down_s_floats[ip] : 0;
                    ti.wts_floats = wts_cap; ti.st_in_floats = conv_slot_floats; ti.st_out_floats = conv_slot_floats;
                    ti.cw_floats = xq_conv_w_floats[ip]; ti.fi_floats = act_f;
                    ti.ffn_out_floats = act_f; ti.out_floats = act_f; ti.st_tok_floats = st_tok_cap;
                    const ftrp::Plan plan = ftrp::Plan::make(ti, ftrp::Arm::WG4_2BAR);
                    pr("ffn_tail", ftrp::launch_arm<ftrp::Arm::WG4_2BAR>(d.q, plan));
                } else
                    pr("ffn_tail", fz::ffn_tail_reuse(d.q, yk, down_esc, eids, wts, h.n_used, st_in, st_out, 2 * kd + E,
                                                      f32(l.ffn_post_conv), fz::conv_scale(false), ffn_out + ao, fi + ao, lo + ao, E, an,
                                                      st_tok, sst, yseg));
            }
            else {
#ifdef INK_WIDE_MULTI
                bool ftfw_wide_done = false;
                if (ffn_tail_fast_on && mrows && mr && !yseg.ys && !st_tok &&
                    ntok >= 9 && ntok <= ftfw::WIDE_NTOK_MAX && an == ntok && ao == 0 &&
                    h.n_used == ftfw::NU && h.n_conv == ftfw::CONV_W) {
                    const float *down_esc = f32(l.down_s);
                    const size_t act_f = act_e_bytes / sizeof(float);
                    const size_t mr_off = (size_t)il * (size_t)ntok;
                    const size_t mr_rem = mr_off <= mrow_dev_count ? mrow_dev_count - mr_off : 0;
                    std::optional<ftfw::WidePlan> wplan;
                    try {
                        ftfw::WideInput wi{};
                        wi.y = yk; wi.escale = down_esc; wi.ids = down_esc ? eids : nullptr; wi.wts = wts;
                        wi.mr = mr; wi.cw = f32(l.ffn_post_conv); wi.fi = fi; wi.ffn_out = ffn_out; wi.out = lo;
                        wi.ntok = ntok; wi.E = E; wi.nu = h.n_used; wi.n_expert = h.n_expert;
                        wi.off = 2 * kd + E; wi.scale = fz::conv_scale(false);
                        wi.y_floats = yk_floats;
                        wi.ids_i32 = down_esc ? eids_cap : 0;
                        wi.escale_floats = down_esc ? xq_down_s_floats[ip] : 0;
                        wi.wts_floats = wts_cap;
                        wi.mr_rows = mr_rem;
                        wi.mr_host = (mr_off + (size_t)ntok <= mrow_host.size()) ? (mrow_host.data() + mr_off) : nullptr;
                        wi.st_slot_floats = conv_slot_floats;
                        wi.cw_floats = xq_conv_w_floats[ip];
                        wi.fi_floats = act_f; wi.ffn_out_floats = act_f; wi.out_floats = act_f;
                        wplan.emplace(ftfw::WidePlan::make(wi));
                    } catch (const std::invalid_argument &) {
                        wplan.reset();
                    }
                    if (wplan.has_value()) {
                        pr("ffn_tail", ftfw::launch_wide_noslm<8>(d.q, *wplan));
                        ftfw_wide_done = true;
                    }
                }
                if (!ftfw_wide_done)
#endif
                pr("ffn_tail", fz::ffn_tail(d.q, yk, f32(l.down_s), eids, wts, h.n_used, st_in, st_out, 2 * kd + E,
                                            f32(l.ffn_post_conv), fz::conv_scale(false), ffn_out + ao, fi + ao, lo + ao, E, an, st_tok, sst, mr, yseg));
            }
            dump.put(d, nm("ffn_out", il), ffn_out + ao, E, an);
            dump.put(d, nm("l_out", il), lo + ao, E, an);
            cur = lo;
        }
        if (a1 < h.n_app) { // a split's first engine: no output (its rows go on by carry_out)
            n_logit_rows = 0;
#ifdef INK_WIDE_MULTI
            if (mrows) return; // the row wrapper advances only its participating slots, once
#endif
            n_past += ntok;
            cpar ^= 1;
            return;
        }
        // output (inkling2.cpp:643-669); steps of 1-4 tokens: lane-order rows for the output kernels (bench_gemv card 3:
        // one row 676 -> 655 us, 3 rows multi_m 777 us, the interleaved blocks took ~1290 in the engine at 4)
        const bool ol = out_lane && ntok <= SB_MAX && multi_ok(m.output.view());
        const bool out_last = out_q0 > 0;
        n_tok = out_last ? 1 : ntok;
        {
            fz::NormOut no{};
            no.y[0] = fin + (out_last ? (size_t)(ntok - 1) * E : 0); no.w[0] = f32(m.output_norm);
            if (ol) no.yl[0] = finl + (out_last ? (size_t)(ntok - 1) * xlane_floats(E) : 0);
            mix_norm(blocks, cur, f32(m.output_res_query), 1, no, E, qi_out, -1, out_last ? ntok - 1 : 0);
        }
        n_tok = ntok;
        dump.put(d, "result_norm", fin + (out_last ? (size_t)(ntok - 1) * E : 0), E, out_last ? 1 : ntok);
        const int nl = all_logits ? ntok : 1;
        const float *xl = all_logits ? fin : fin + (size_t)(ntok - 1) * E;
#ifndef INK_WIDE_MULTI
        if (tp2_rank >= 0 && nl > tp2_lg_rows)
            throw std::runtime_error("tp2: nl exceeds allocated lg_rows");
        const bool tp2_split_out = tp2_rank >= 0 && tp2 && ol && nl <= SB_MAX && !mrows;
        if (tp2_split_out) {
            const bool tp2_want_full = host_logits || samp.T > 0.0f || dump.want("result_output") || tp2_peer_dump_out || tp2_full_logits;
            const int lx = (int)xlane_floats(E);
            const float *x1 = finl + (all_logits ? 0 : (size_t)(ntok - 1) * lx);
            const int chunk_v = tp2->chunk_vocab;
            const int ldy_out = (tp2_want_full && tp2_rank == 0) ? h.vocab_padded : chunk_v;
            if (nl == 1) pr(wlabel(m.output), gemv_v(d.q, tp2_out_v, x1, lx, lg, ldy_out, 1, Tune{1, 1}, true));
            else {
                const size_t x_off = all_logits ? 0u : (size_t)(ntok - 1) * (size_t)lx;
                const size_t x_rem = x_off <= nonwide_finl_floats ? (nonwide_finl_floats - x_off) : 0u;
                const size_t w_cap = std::min<size_t>(m.output.w_bytes, (size_t)chunk_v * tp2_out_v.rb);
                if (!try_run_out_q6(tp2_out_v, w_cap, x1, x_rem, lx, lg, nonwide_lg_floats, ldy_out, nl)) {
                    MultiJobs mj;
                    const bool big = mm_big == 1 || (mm_big == 2 && nl > 4);
                    multi_add(mj, tp2_out_v, x1, lg, big ? mm_out_r : 1, lx, ldy_out);
                    pr(wlabel(m.output), gemv_multi_m(d.q, mj, nl, true, 1, big));
                }
            }
            if (tp2_want_full && tp2_rank == 0) {
                for (int t = 0; t < nl; ++t)
                    pr("softcap", ops::softcap(d.q, lg + (size_t)t * h.vocab_padded, (size_t)chunk_v, h.softcap));
            } else {
                pr("softcap", ops::softcap(d.q, lg, (size_t)nl * (size_t)chunk_v, h.softcap));
            }
            if (!tp2_want_full) {
                pr("argmax", ops::argmax_rows2(d.q, lg, (size_t)chunk_v, tp2_out_valid, nl, cids, amx_v, amx_i, tp2_amx_val));
                d.q.memcpy(tp2->h_amx_v[tp2_rank], tp2_amx_val, sizeof(float) * (size_t)nl);
                d.q.memcpy(tp2->h_amx_i[tp2_rank], cids, sizeof(int32_t) * (size_t)nl);
                tp2_sync();
                tp2_greedy_ready = true;
            } else {
                if (tp2_rank > 0) {
                    d.q.memcpy(tp2->h_lg_peer[tp2_rank].data(), lg, sizeof(float) * (size_t)nl * (size_t)chunk_v);
                    tp2_sync();
                }
                tp2->bar.arrive("tp: peer aborted during output stitch");
                if (tp2_rank == 0) {
                    for (int r = 1; r < tp2_world; ++r) {
                        for (int t = 0; t < nl; ++t)
                            d.q.memcpy(lg + (size_t)t * h.vocab_padded + (size_t)r * (size_t)chunk_v,
                                       tp2->h_lg_peer[r].data() + (size_t)t * (size_t)chunk_v,
                                       sizeof(float) * (size_t)chunk_v);
                    }
                    tp2_sync();
                }
                tp2->bar.arrive("tp: peer aborted during output stitch release");
            }
        } else if (tp2_rank > 0) {
            // Peer ranks hold only 1/tp_world of output.weight; rank 0 computes full output logits on non-split steps.
            tp2_sync();
        } else
#endif
        {
        if (ol) {
            const int lx = (int)xlane_floats(E);
            const float *x1 = finl + (all_logits ? 0 : (size_t)(ntok - 1) * lx);
            if (nl == 1) pr(wlabel(m.output), gemv_v(d.q, m.output.view(), x1, lx, lg, h.vocab_padded, 1, Tune{1, 1}, true));
            else {
#ifndef INK_WIDE_MULTI
                const size_t x_off = all_logits ? 0u : (size_t)(ntok - 1) * (size_t)lx;
                const size_t x_rem = x_off <= nonwide_finl_floats ? (nonwide_finl_floats - x_off) : 0u;
                if (!try_run_out_q6(m.output.view(), m.output.w_bytes, x1, x_rem, lx, lg, nonwide_lg_floats, h.vocab_padded, nl)) {
#endif
                MultiJobs mj;
                const bool big = mm_big == 1 || (mm_big == 2 && nl > 4);
                multi_add(mj, m.output.view(), x1, lg, big ? mm_out_r : 1, lx, h.vocab_padded);
                pr(wlabel(m.output), gemv_multi_m(d.q, mj, nl, true, 1, big));
#ifndef INK_WIDE_MULTI
                }
#endif
            }
#ifdef INK_WIDE_MULTI
        } else if (wide_cfg.wide_out && Xd && multi::wide_out_rows(nl) && m.output.view().kind == K_Q6_KP &&
                   q6u.find(m.output.t) == q6u.end() && (int)m.output.t->ne[0] <= XD_COLS && m.output.t->rows() >= 64) {
            const int ocols = (int)m.output.t->ne[0], orows = (int)m.output.t->rows();
            const DTune dt = multi::wide_out_paired(nl) ? DTune{2, 1, true} : DTune{2, 1, false};
            if (!(xd_keep && xl == xd_src && nl == xd_n && ocols == xd_cols)) {
                pr("dense_gather", dense_gather(d.q, xl, ocols, nl, ocols, Xd));
                xd_src = xd_keep ? xl : nullptr; xd_n = nl; xd_cols = ocols;
            }
            if (wide_cfg.wide_q6_out && nl >= wq6o::M_MIN && nl <= wq6o::M_MAX &&
                m.output.t && m.output.t->type == G_Q6_K && m.output.t->n_dims == 2 && m.output.t->ne.size() == 4 &&
                m.output.t->ne[2] == 1 && m.output.t->ne[3] == 1 &&
                ocols >= wq6o::COLS_MIN && ocols <= wq6o::COLS_MAX && (ocols % 256) == 0 &&
                orows >= 1 && orows <= wq6o::ROWS_MAX &&
                m.output.rb >= wq6o::q6kp_min_rb(ocols) && (m.output.rb % wq6o::ALIGN_W) == 0 &&
                (reinterpret_cast<uintptr_t>(m.output.p) % wq6o::ALIGN_W) == 0 &&
                (reinterpret_cast<uintptr_t>(Xd) % wq6o::ALIGN_XD) == 0 &&
                m.output.w_bytes >= (size_t)orows * m.output.rb &&
                xd_alloc_floats >= wq6o::xd_tile_floats(ocols) &&
                lg_alloc_floats >= (size_t)nl * (size_t)orows) {
                const wq6o::Spec sp = wq6o::make_spec(m.output.view(), m.output.w_bytes, nullptr, 0, 0,
                                                      Xd, xd_alloc_floats, lg, orows, lg_alloc_floats, nl);
                pr(wlabel(m.output), wq6o::launch_tile_r4_256(d.q, wq6o::Plan::make(sp)));
            } else {
                pr(wlabel(m.output), dense_t(d.q, m.output.view(), nl, Xd, lg, orows, dt));
            }
        } else
            mm(m.output, xl, lg, nl);
#else
        } else
            mm(m.output, xl, lg, nl);
#endif
        {
            int32_t *wsam_dst = nullptr;
            if (wide_softcap_argmax_on && nl >= 8 && h.softcap > 0.0f && lg && amx_v && amx_i) {
                if (mrows && ids) wsam_dst = ids;
#ifndef INK_WIDE_MULTI
                else if (!mrows && tp2_rank < 0 && keep_states && !host_logits && samp.T == 0.0f && cids) wsam_dst = cids;
#else
                else if (!mrows && keep_states && !host_logits && samp.T == 0.0f && cids) wsam_dst = cids;
#endif
            }
            std::optional<wsam::Plan> wsam_plan;
            if (wsam_dst) {
                wsam::Spec wsp{};
                wsp.logits = lg;
                wsp.out_ids = wsam_dst;
                wsp.pv = amx_v;
                wsp.pi = amx_i;
                wsp.vocab = h.vocab;
                wsp.ld = h.vocab_padded;
                wsp.nrows = nl;
                wsp.cap = h.softcap;
                wsp.logits_floats = d.owned_rem(lg) / sizeof(float);
                wsp.out_ids_elems = d.owned_rem(wsam_dst) / sizeof(int32_t);
                wsp.pv_floats = d.owned_rem(amx_v) / sizeof(float);
                wsp.pi_elems = d.owned_rem(amx_i) / sizeof(int32_t);
                try {
                    wsam_plan.emplace(wsam::Plan::make(wsp));
                } catch (const std::invalid_argument &) {
                    wsam_plan.reset();
                }
            }
            if (wsam_plan) {
                pr("softcap_argmax", wsam::launch_softcap_argmax(d.q, *wsam_plan));
                wsam_ids_ready_n = nl;
                wsam_ids_out = wsam_dst;
                wsam_ids_lg = lg;
                wsam_ids_ld = (size_t)h.vocab_padded;
            } else {
                pr("softcap", ops::softcap(d.q, lg, (size_t)nl * h.vocab_padded, h.softcap));
            }
        }
#ifndef INK_WIDE_MULTI
        if (tp2_rank >= 0) tp2_sync();
#endif
        }
        if (feat) d.q.memcpy(feat + (size_t)3 * T * E, fin, sizeof(float) * (size_t)ntok * E);
        if (on_drafter_step) on_drafter_step(pos0, ntok);
        if (on_step) on_step(pos0, ntok);
        n_logit_rows = nl;
        if (mrows) return; // (step_rows moves each sequence on)
#ifndef INK_WIDE_MULTI
        if (tp2_rank > 0) {
            n_past += ntok;
            cpar ^= 1;
            return;
        }
#endif
        if (!host_logits && !dump.want("result_output")) {
            n_past += ntok;
            cpar ^= 1;
            return;
        }
        logits.resize((size_t)nl * h.vocab);
#ifndef INK_WIDE_MULTI
        if (tp2_rank >= 0) tp2_sync();
        else d.q.wait();
#else
        d.q.wait();
#endif
        for (int t = 0; t < nl; ++t)
            d.q.memcpy(logits.data() + (size_t)t * h.vocab, lg + (size_t)t * h.vocab_padded, sizeof(float) * h.vocab);
#ifndef INK_WIDE_MULTI
        if (tp2_rank >= 0) tp2_sync();
        else d.q.wait();
#else
        d.q.wait();
#endif
        if (dump.want("result_output")) {
            // logits are in host memory already
            std::ofstream o(dump.dir + "/result_output.f32", std::ios::binary);
            o.write((const char *)logits.data(), logits.size() * 4);
            std::fprintf(dump.index, "result_output\tf32\t%d\t%d\t1\t1\n", h.vocab, nl);
            std::fflush(dump.index);
        }
        n_past += ntok;
        cpar ^= 1;
    }

    // feed tokens (any number) in steps of T; returns the logits of the last token (or of every token of the last
    // step when all_logits)
    // a prompt in steps of T tokens and the rest; when the rest would be under 512 tokens, in steps of one size (a
    // multiple of 16) instead: 4,150 tokens with T 4,096 as 2,080 + 2,070, not 4,096 + 54 (a short step leaves the
    // expert tiles mostly empty). The step size does not change any value. Card 2, 2026-11-25: 4,150 tokens 937.6-941.4
    // -> 955.5-958.3 tok/s; 5,000 (rest 904) and 31,270 (rest 2,598) level either way, so only a short rest is spread.
    // INK_FEED_EVEN=0: steps of T and the rest always
    const std::vector<float> &feed(const std::vector<int32_t> &tok) {
#ifndef INK_WIDE_MULTI
        if (tp2_slice_rank >= 0 && (tp2_rank < 0 || !tp2))
            throw std::runtime_error("Engine: half-weight TP2 engine cannot run before tp2_attach()");
#endif
        if (T < 1) throw std::runtime_error("engine: step size T must be positive");
#ifdef INK_WIDE_MULTI
        if (prev && seqs.size() > 1) sync_seq();
#endif
        static const bool even = !std::getenv("INK_FEED_EVEN") || std::atoi(std::getenv("INK_FEED_EVEN"));
        const size_t N = tok.size();
        size_t s = (size_t)T;
        auto even_steps = [&] {
            const size_t ns = (N + s - 1) / s;
            if (even && ns > 1 && N - (ns - 1) * s < 512) s = std::min<size_t>(s, ((N + ns - 1) / ns + 15) / 16 * 16);
        };
        even_steps();
        // a split over cards (each engine of the chain on its own card; INK_PIPE=0: one after the other): a pipeline, each
        // engine before this one on a host thread, up to two steps ahead of the next (two host buffers per link)
        static const bool pipe = !std::getenv("INK_PIPE") || std::atoi(std::getenv("INK_PIPE"));
        std::vector<Engine *> ch;
        for (Engine *e = this; e; e = e->prev) ch.insert(ch.begin(), e);
#ifdef INK_WIDE_MULTI
        for (Engine *e : ch) if (e->n_past < 0)
            throw std::runtime_error("engine: sequence is invalid after a failed split batch; bind and reset it");
#endif
        for (Engine *e : ch)
            if (!e->mrows && N > (size_t)std::max(0, e->cap - e->n_past)) throw std::runtime_error("engine: context full");
        bool distinct = ch.size() > 1;
        for (size_t i = 0; i < ch.size() && distinct; ++i)
            for (size_t j = i + 1; j < ch.size(); ++j) distinct &= &ch[i]->d != &ch[j]->d;
        // Validate INK_PIPE_CHUNK strictly whenever set (digits only, 0 = auto, positive = token cap <= INT_MAX).
        int pipe_chunk = 0;
        if (const char *pc = std::getenv("INK_PIPE_CHUNK")) {
            const std::string ps(pc);
            if (ps.empty() || ps.size() > 10 || ps.find_first_not_of("0123456789") != std::string::npos)
                throw std::runtime_error("INK_PIPE_CHUNK='" + ps + "': expected 0 (auto) or a positive integer");
            const long long v = std::stoll(ps);
            if (v > INT_MAX) throw std::runtime_error("INK_PIPE_CHUNK='" + ps + "': out of range");
            pipe_chunk = (int)v;
        }
        // T is an allocation limit, but N <= T must not serialize a physical split. For equal stages and a chunk cost
        // o + r*n, pipeline time (N/s + S - 1) * (o + r*s) is minimized at sqrt(N * (o/r) / (S - 1)). Empirical 2/4/6-card
        // curves at 3K, 31K, and 100K peak near o/r = 160 with a 512-token floor (clamped to T for the buffers).
        // This is a scheduling heuristic, not an arithmetic mode. INK_UBATCH remains an explicit override.
        // INK_PIPE_CHUNK=<n> overrides just the split schedule (0 = auto) without changing allocations;
        // INK_FEED_EVEN still applies. all_logits feeds keep their exact row count.
        if (distinct && pull && pipe && !all_logits) {
            if (pipe_chunk > 0) {
                s = std::min<size_t>((size_t)T, (size_t)pipe_chunk);
                even_steps();
            } else if (!std::getenv("INK_UBATCH")) {
                const double model = std::sqrt((double)N * 160.0 / (double)(ch.size() - 1));
                const size_t rounded = (size_t)std::ceil(model / 16.0) * 16;
                const size_t floor = std::min<size_t>((size_t)T, 512);
                s = std::min<size_t>((size_t)T, std::max<size_t>(floor, rounded));
                even_steps();
            }
        }
        bool skip_dead = live_env_flag("INK_DSPARK_SKIP_DEAD", true);
        bool pipe_dead = live_env_flag("INK_PIPE_DEAD_CARRY", true);
        bool may_skip = skip_dead && feat && on_drafter_step && drafter_ring > 0;
        for (Engine *x : ch) {
            may_skip &= !x->all_logits && !x->on_step && !x->keep_states && !x->mrows && !x->route_stats && !x->dump.on();
            if (x != this) may_skip &= !x->feat && !x->on_drafter_step && !x->drafter_ring;
        }
        // A chunk [p, p + n) is dead only when at least the largest physical ring's tokens follow it in this feed.
        // Every dead chunk ends at or before N - Rmax, so the final Rmax positions are all injected. Each earlier
        // position's final writer in any smaller ring lies in that live suffix and rewrites the same physical slot.
        // The schedule is unchanged. On a dead chunk the final engine omits feature copies and DSpark injection, and a
        // pipeline link may omit its drafter-only rows (INK_PIPE_DEAD_CARRY=0 keeps the full carry).
        int skipped_chunks = 0;
        size_t skipped_toks = 0;
        auto feed_step = [&](Engine *x, const int32_t *t, int n, bool dead) {
            if (x != this || !dead) {
                x->step(t, n);
                return;
            }
            ++skipped_chunks;
            skipped_toks += (size_t)n;
            float *ft = feat;
            auto ds = std::exchange(on_drafter_step, nullptr);
            feat = nullptr; // also lets app47_live_q0 prune app-47: no drafter row or observer needs the dead queries
            try { step(t, n); } catch (...) { feat = ft; on_drafter_step = std::move(ds); throw; }
            feat = ft;
            on_drafter_step = std::move(ds);
        };
        if (distinct && pull && pipe && N > s) {
            const size_t ne = ch.size(), nl = ne - 1;
            std::vector<std::pair<size_t, int>> st;
            for (size_t p = 0; p < N; p += s) st.push_back({p, (int)std::min<size_t>(s, N - p)});
            // One deterministic decision per chunk, before workers: both ends of link k select the same carry set.
            std::vector<bool> dead_chunk(st.size());
            for (size_t j = 0; j < st.size(); ++j)
                dead_chunk[j] = may_skip && dead_prompt_chunk(N, st[j].first, (size_t)st[j].second, drafter_ring);
            std::vector<std::vector<int>> cs(nl), csd(nl);   // live and drafter-free rows on each link
            std::vector<std::array<std::vector<float>, 2>> hb(nl);
            for (size_t k = 0; k < nl; ++k) {
                cs[k] = ch[k + 1]->carry_set(true);
                csd[k] = ch[k + 1]->carry_set(false);
                for (auto &b : hb[k]) b.resize(carry_floats((int)s, cs[k].size()));
            }
            std::mutex mu;
            std::condition_variable cv;
            std::vector<size_t> made(nl, 0), taken(nl, 0);
            std::exception_ptr err;
            auto wait_for = [&](auto pred) {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return pred() || err; });
                return !err;
            };
            auto mark = [&](size_t &c, size_t v) {
                std::lock_guard<std::mutex> lk(mu);
                c = v;
                cv.notify_all();
            };
            auto fail = [&] {
                std::lock_guard<std::mutex> lk(mu);
                if (!err) err = std::current_exception();
                cv.notify_all();
            };
#ifdef INK_WIDE_MULTI
            std::vector<char> saved_pull;
            saved_pull.reserve(ch.size());
            for (Engine *e : ch) saved_pull.push_back(e->pull);
            // All read-only validation and host carry allocation is complete; only execution failures can unwind armed.
            BoundRecovery pipeline_recovery{*this};
            pipeline_recovery.armed = prev && seqs.size() > 1;
#endif
            for (Engine *e : ch) { e->pull = false; e->keep_states = keep_states; }
            // engine k: take step j's rows from link k - 1, run it, leave its rows in link k
            auto run = [&](size_t k) {
                try {
                    for (size_t j = 0; j < st.size(); ++j) {
                        const int n = st[j].second;
                        if (k > 0) {
                            if (!wait_for([&] { return made[k - 1] > j; })) return;
                            const auto &ci = pipe_dead && dead_chunk[j] ? csd[k - 1] : cs[k - 1];
                            ch[k]->carry_copy(hb[k - 1][j % 2].data(), n, false, ci);
                            mark(taken[k - 1], j + 1);
                        }
                        feed_step(ch[k], tok.data() + st[j].first, n, dead_chunk[j]);
                        if (k < nl) {
                            if (!wait_for([&] { return j < taken[k] + 2; })) return;
                            const auto &co = pipe_dead && dead_chunk[j] ? csd[k] : cs[k];
                            ch[k]->carry_copy(hb[k][j % 2].data(), n, true, co);
                            mark(made[k], j + 1);
                        }
                    }
                } catch (...) { fail(); }
            };
            std::vector<std::thread> th;
#ifdef INK_WIDE_MULTI
            try {
                for (size_t k = 0; k < nl; ++k) th.emplace_back(run, k);
            } catch (...) {
                fail(); // wake every already-launched worker; join below before host carry buffers leave scope
            }
#else
            for (size_t k = 0; k < nl; ++k) th.emplace_back(run, k);
#endif
            run(nl);
            for (auto &t : th) t.join();
#ifdef INK_WIDE_MULTI
            for (size_t k = 0; k < ch.size(); ++k) ch[k]->pull = saved_pull[k];
#else
            for (Engine *e : ch) e->pull = true;
#endif
            if (err) std::rethrow_exception(err);
            if (skipped_chunks && (prof.on || std::getenv("INK_DSPARK_SKIP_LOG")))
                std::fprintf(stderr, "[dspark] skipped %d dead prefix chunks (%zu tokens, ring %d)\n", skipped_chunks, skipped_toks, drafter_ring);
            return logits;
        }
        for (size_t p = 0; p < N; p += s) {
            const int n = (int)std::min<size_t>(s, N - p);
            feed_step(this, tok.data() + p, n, may_skip && dead_prompt_chunk(N, p, (size_t)n, drafter_ring));
        }
        if (skipped_chunks && (prof.on || std::getenv("INK_DSPARK_SKIP_LOG")))
            std::fprintf(stderr, "[dspark] skipped %d dead prefix chunks (%zu tokens, ring %d)\n", skipped_chunks, skipped_toks, drafter_ring);
        return logits;
    }
    // greedy choice on the card from the last step's last logits row (the first index of the largest value, as
    // argmax_last()); it becomes ids[0] for step(nullptr, 1) and is returned to the host
    // sampling instead (serving: ops::sample_rows) while samp.T > 0; the token at position p takes the uniform number
    // ops::sample_u(samp_seed, p), so a text depends on the seed and the conversation only (not on guessing)
    ops::SampleArgs samp;
    uint64_t samp_seed = 0;
    int next_token() {
        wsam_reset_ready();
#ifndef INK_WIDE_MULTI
        if (tp2_rank == 0 && tp2 && tp2_greedy_ready) {
            if (samp.T > 0.0f) throw std::runtime_error("tp2: samp.T > 0 after greedy-only step");
            const int32_t v = tp2->merged_ids[n_logit_rows - 1];
            d.q.memcpy(ids, &tp2->merged_ids[n_logit_rows - 1], sizeof(int32_t));
            tp2_sync();
            last_tok = v;
            return v;
        }
#endif
        const float *row = lg + (size_t)(n_logit_rows - 1) * m.hp.vocab_padded;
        if (samp.T > 0.0f) {
            ops::SampleArgs a = samp;
            a.u[0] = ops::sample_u(samp_seed, n_past); // (the chosen token goes at position n_past)
            pr("sample", ops::sample_rows(d.q, row, m.hp.vocab_padded, m.hp.vocab, 1, a, ids));
        } else
            pr("argmax", ops::argmax_rows2(d.q, row, m.hp.vocab_padded, m.hp.vocab, 1, ids, amx_v, amx_i));
        int32_t v;
#ifndef INK_WIDE_MULTI
        if (tp2_rank >= 0) {
            d.q.memcpy(&v, ids, sizeof(int32_t));
            tp2_sync();
        } else
#endif
        d.get(&v, ids, 1);
        last_tok = v;
        return v;
    }
    void step_next() { step(nullptr, 1); }
    // a split (tools/ink_pipe.cpp): the rows and the saved mix scores (mix_tab) of carry_slots(a) for the last step's
    // ntok tokens, a = where the first engine ends and the second starts. carry_out (the first) copies them into host
    // memory, carry_in (the second) from it, carry_floats long; both wait
    // the slots the second engine takes: carry_slots for the target, plus the drafter's feature rows of earlier visits
    // (ink_run puts feat_vis in extra_rows on every engine). carry_set(false) retains only the target's required rows.
    std::vector<int> extra_rows;
    // bytes from (sp, on xs's card) to (dp, on xd's card): one copy on one card, else through host memory in pieces
    // (INK_SHARD_HOST=1: through host memory on one card too, as between two cards: a test of the hand-over cost)
    static void xcopy(Engine &xd, void *dp, Engine &xs, const void *sp, size_t bytes) {
        static const bool host = std::getenv("INK_SHARD_HOST") && std::atoi(std::getenv("INK_SHARD_HOST"));
        if (&xd.d == &xs.d && !host) { xd.d.q.memcpy(dp, sp, bytes); return; }
        const size_t piece = (size_t)64 << 20;
        auto &hb = xs.shard_h;
        hb.resize(std::min(bytes, piece) / sizeof(float) + 1);
        for (size_t o = 0; o < bytes; o += piece) {
            const size_t n = std::min(piece, bytes - o);
            xs.d.q.memcpy(hb.data(), (const char *)sp + o, n).wait();
            xd.d.q.memcpy((char *)dp + o, hb.data(), n).wait();
        }
    }
    // rows x cols halves from (src, row stride sld) to (dst, stride dld) on one card
    static sycl::event copy_rows(sycl::queue &q, sycl::half *dst, size_t dld, const sycl::half *src, size_t sld, int rows, int cols) {
        return q.parallel_for(sycl::range<2>((size_t)rows, (size_t)cols), [=](sycl::item<2> it) {
            dst[it[0] * dld + it[1]] = src[it[0] * sld + it[1]];
        });
    }
    int kdim() const { return m.hp.n_head_kv * m.hp.head_dim; }
    std::vector<int> full_apps() const {
        std::vector<int> v;
        for (int a = a0; a < a1; ++a) if (!m.hp.swa[a]) v.push_back(a);
        return v;
    }
    static constexpr int SHARD_PIECE = 32768; // positions a piece of a cache move (value rows of 64 KB through P)
    int rows_per_piece(int np) const {
        if (p_floats * sizeof(float) < (size_t)np * sizeof(sycl::half)) throw std::runtime_error("engine: P holds less than one value row");
        return (int)std::min<size_t>(kdim(), p_floats * sizeof(float) / ((size_t)np * sizeof(sycl::half)));
    }
    // np positions of a cache (keys from Kb, [pos][kd]; values transposed from Vb, rows of stride vld) to host memory and
    // back: pieces of SHARD_PIECE positions, each its keys [n][kd] then its values [kd][n] (through P in whole rows)
    void range_to_host(const sycl::half *Kb, const sycl::half *Vb, size_t vld, int np, std::vector<sycl::half> &hb) {
        const int kd = kdim();
        hb.resize((size_t)np * kd * 2);
        size_t o = 0;
        for (int q0 = 0; q0 < np; q0 += SHARD_PIECE) {
            const int n = std::min(SHARD_PIECE, np - q0), per = rows_per_piece(n);
            d.q.memcpy(hb.data() + o, Kb + (size_t)q0 * kd, (size_t)n * kd * sizeof(sycl::half)).wait();
            o += (size_t)n * kd;
            for (int c0 = 0; c0 < kd; c0 += per) {
                const int nr = std::min(per, kd - c0);
                copy_rows(d.q, (sycl::half *)P, n, Vb + (size_t)c0 * vld + q0, vld, nr, n);
                d.q.memcpy(hb.data() + o, P, (size_t)nr * n * sizeof(sycl::half)).wait();
                o += (size_t)nr * n;
            }
        }
    }
    void range_from_host(sycl::half *Kb, sycl::half *Vb, size_t vld, int np, const std::vector<sycl::half> &hb) {
        const int kd = kdim();
        size_t o = 0;
        try {
            for (int q0 = 0; q0 < np; q0 += SHARD_PIECE) {
                const int n = std::min(SHARD_PIECE, np - q0), per = rows_per_piece(n);
                d.q.memcpy(Kb + (size_t)q0 * kd, hb.data() + o, (size_t)n * kd * sizeof(sycl::half));
                o += (size_t)n * kd;
                for (int c0 = 0; c0 < kd; c0 += per) {
                    const int nr = std::min(per, kd - c0);
                    d.q.memcpy(P, hb.data() + o, (size_t)nr * n * sizeof(sycl::half));
                    copy_rows(d.q, Vb + (size_t)c0 * vld + q0, vld, (const sycl::half *)P, n, nr, n);
                    o += (size_t)nr * n;
                }
            }
            d.q.wait();
        } catch (...) {
            // (the pieces queued so far read hb, which the caller frees while this unwinds: they end first)
            try { d.q.wait(); } catch (...) {}
            throw;
        }
    }
    // np positions from one engine's cache (value stride vs) to another's (vd), SHARD_PIECE positions at a time
    static void pass_range2(Engine &xd, sycl::half *Kd, sycl::half *Vd, size_t vd, Engine &xs, const sycl::half *Ks, const sycl::half *Vs,
                            size_t vs, int np) {
        const int kd = xs.kdim();
        std::vector<sycl::half> hb;
        for (int q0 = 0; q0 < np; q0 += SHARD_PIECE) {
            const int n = std::min(SHARD_PIECE, np - q0);
            xs.range_to_host(Ks + (size_t)q0 * kd, Vs + q0, vs, n, hb);
            xd.range_from_host(Kd + (size_t)q0 * kd, Vd + q0, vd, n, hb);
        }
    }
    // np positions from one engine's cache to another's, SHARD_PIECE positions at a time through host memory
    static void pass_range(Engine &xd, sycl::half *Kd, sycl::half *Vd, Engine &xs, const sycl::half *Ks, const sycl::half *Vs, size_t vld, int np) {
        const int kd = xs.kdim();
        std::vector<sycl::half> hb;
        for (int q0 = 0; q0 < np; q0 += SHARD_PIECE) {
            const int n = std::min(SHARD_PIECE, np - q0);
            xs.range_to_host(Ks + (size_t)q0 * kd, Vs + q0, vld, n, hb);
            xd.range_from_host(Kd + (size_t)q0 * kd, Vd + q0, vld, n, hb);
        }
    }
    // positions at offsets [from, from + np) of application a's buffers moved to [to, to + np), in pieces of at most the
    // shift (no piece overlaps itself) taken in the order that reads every piece before it is written over
    void move_positions(int a, int from, int to, int np) {
        const int kd = kdim(), C = std::abs(from - to);
        const size_t vld = kvl[a];
        if (np <= 0 || C == 0) return;
        auto piece = [&](int q) {
            const int n = std::min(C, np - q);
            d.q.memcpy(Kbuf[a] + (size_t)(to + q) * kd, Kbuf[a] + (size_t)(from + q) * kd, (size_t)n * kd * sizeof(sycl::half));
            copy_rows(d.q, Vbuf[a] + to + q, vld, Vbuf[a] + from + q, vld, kd, n);
        };
        if (to < from) for (int q = 0; q < np; q += C) piece(q);
        else for (int q = (np - 1) / C * C; q >= 0; q -= C) piece(q);
        d.q.wait();
    }
    // INK_SHARD=<S> (a chain of two engines, after a prompt of at least S + rel_extent positions; called on the last one):
    // each engine moves positions S .. n - 1 of its full-context applications down by S in the same buffers (Kc / Vc then
    // point S positions before them; nothing reads below S) and keeps the other engine's positions 0 .. S - 1 in the
    // freed end of the paired buffer (the last S positions of the keys and of each value row; applications paired in
    // order). No card memory is added; S positions of one application at a time cross through host memory.
    void shard_start(int S) {
        const HParams &h = m.hp;
        if (!prev || prev->prev || prev->next != this) throw std::runtime_error("INK_SHARD: a chain of two engines");
        if (shard_S) throw std::runtime_error("INK_SHARD: already shared");
        if (S <= 0 || S % (128 * fz::PVB) || S + h.rel_extent > n_past) throw std::runtime_error("INK_SHARD: a multiple of 16384 below the context");
        Engine &A = *prev, &B = *this;
        const std::vector<int> fa = A.full_apps(), fb = B.full_apps();
        if (fa.size() != fb.size() || fa.empty()) throw std::runtime_error("INK_SHARD: the same number of full-context applications on each engine");
        const int kd = kdim(), n = n_past, nh = h.n_head, hd = h.head_dim;
        const size_t vld = kvl[fb[0]];
        for (Engine *x : {&A, &B}) {
            if (x->cap != cap || x->n_past != n || x->kvl[fa[0]] != vld) throw std::runtime_error("INK_SHARD: engines of different sizes");
            for (auto *p : x->shard_cK) x->d.release(p); // (copy buffers of an earlier INK_SHARD_COPY: the room is needed)
            for (auto *p : x->shard_cV) x->d.release(p);
            x->shard_cK.clear(); x->shard_cV.clear(); x->shard_cpos = 0;
            x->Kbuf = x->Kc; x->Vbuf = x->Vc;
            x->shard_Kp.assign(h.n_app, nullptr); x->shard_Vp.assign(h.n_app, nullptr);
            if (!x->fst) x->fst = x->d.alloc<float>((size_t)x->dec_rows * nh * (hd + 2));
            if (!x->shard_q) { x->shard_q = x->d.alloc<float>((size_t)x->dec_rows * nh * hd); x->shard_sink = x->d.alloc<float>((size_t)x->dec_rows * nh); }
            x->shard_vld = vld;
        }
        std::vector<sycl::half> H;
        std::vector<int> aoff = {0, S}, boff = {0, S};
        std::vector<Engine *> aring = {&B}, bring = {&A};
        for (size_t i = 0; i < fa.size(); ++i) {
            const int a = fa[i], b = fb[i];
            sycl::half *Ae = A.Kbuf[a] + (size_t)(cap - S) * kd, *Ave = A.Vbuf[a] + (vld - S); // the buffers' freed ends
            sycl::half *Be = B.Kbuf[b] + (size_t)(cap - S) * kd, *Bve = B.Vbuf[b] + (vld - S);
            B.range_to_host(B.Kbuf[b], B.Vbuf[b], vld, S, H);         // b's 0 .. S - 1 kept in host memory
            B.move_positions(b, S, 0, n - S);                         // b's S .. n - 1 down
            pass_range(B, Be, Bve, A, A.Kbuf[a], A.Vbuf[a], vld, S);  // a's 0 .. S - 1 to the end of b's buffers
            A.move_positions(a, S, 0, n - S);                         // a's S .. n - 1 down
            A.range_from_host(Ae, Ave, vld, S, H);                    // b's 0 .. S - 1 to the end of a's buffers
            A.Kc[a] = A.Kbuf[a] - (size_t)S * kd; A.Vc[a] = A.Vbuf[a] - S;
            B.Kc[b] = B.Kbuf[b] - (size_t)S * kd; B.Vc[b] = B.Vbuf[b] - S;
            B.shard_Kp[a] = Be; B.shard_Vp[a] = Bve;
            A.shard_Kp[b] = Ae; A.shard_Vp[b] = Ave;
        }
        A.shard_off.swap(aoff); B.shard_off.swap(boff);
        A.shard_ring.swap(aring); B.shard_ring.swap(bring);
        A.shard_S = B.shard_S = S;
        A.shard_copy = B.shard_copy = false;
        A.shard_n0 = B.shard_n0 = n;
    }
    // the chain of engines this one ends
    std::vector<Engine *> chain_engines() {
        std::vector<Engine *> ch;
        for (Engine *x = this; x; x = x->prev) ch.insert(ch.begin(), x);
        return ch;
    }
    // the bytes this engine's shared-step buffers (fst, shard_q, shard_sink) still need: shard_copy_start allocates
    // the ones it does not hold yet
    size_t shard_step_bytes_missing() const {
        const size_t nh = m.hp.n_head, hd = m.hp.head_dim, rows = (size_t)dec_rows;
        size_t b = 0;
        if (!fst) b += rows * nh * (hd + 2) * sizeof(float);
        if (!shard_q) b += rows * nh * hd * sizeof(float) + rows * nh * sizeof(float);
        return b;
    }
    // the card that has no room for copies of cpos positions (the partners' slices together: every engine holds one copy
    // of positions 0 .. cpos - 1, whatever the slice lengths; their buffers replacing the ones held now, plus the
    // shared-step buffers not allocated yet), or -1. reuse (shard_copy_start): held buffers of exactly cpos positions
    // are kept as they are; reuse false: every size counted as new buffers (the monotone budget shard_room_groups
    // bisects; src/shard_plan.hpp shard_room_need)
    int shard_copy_room(int64_t cpos, bool reuse = true) {
        std::vector<Engine *> ch = chain_engines();
        if (cpos < 0 || cpos > cap) throw std::runtime_error("INK_SHARD_COPY: copies of " + std::to_string(cpos) + " positions, context " + std::to_string(cap));
        const int kd = kdim();
        size_t f = 0;
        for (Engine *x : ch) f = std::max(f, x->full_apps().size());
        const size_t spare = (size_t)(std::getenv("INK_SHARD_ROOM_MB") ? std::atol(std::getenv("INK_SHARD_ROOM_MB")) : 256) << 20;
        std::map<const void *, long long> add; // (engines sharing a card: all of theirs; the cards that allocate or free)
        static_assert(sizeof(sycl::half) == SHARD_HALF, "a half is two bytes");
        for (Engine *x : ch) {
            const ShardRoomNeed r = shard_room_need(cpos, f, kd, x->shard_cpos, x->shard_cK.size(), (int64_t)x->shard_cvld,
                                                    x->shard_step_bytes_missing(), reuse);
            if (r.check) add[&x->d] += r.add;
        }
        for (Engine *x : ch)
            if (add.count(&x->d) && (long long)(x->d.allocated + x->d.hold + spare) + add[&x->d] > (long long)x->d.limit()) return x->d.index;
        return -1;
    }
    // the whole 16,384-position groups of copies the cards have room for (called on the last engine; src/shard_plan.hpp
    // shard_room_search): 1 .. g_replace as new buffers, a binary search over shard_copy_room(.., false) (which only grows
    // with the positions), and g_exact, the copies every engine holds now when they fit as they are and are larger (the
    // reuse check is not monotone: a smaller size than the held one needs new buffers, which a card past its reserve
    // refuses, so a bisection over it could miss the held size or take a smaller one that does not fit). Remembered
    // until what it depends on changes (every chain card's allocated / held / limit bytes, INK_SHARD_ROOM_MB, the
    // chain's copy and step buffers), so a chain without room is not searched again on every serving step
    std::vector<long long> shard_room_key;
    ShardRoom shard_room_c;
    bool shard_room_ok = false;
    ShardRoom shard_room_groups() {
        std::vector<Engine *> ch = chain_engines();
        const char *rm = std::getenv("INK_SHARD_ROOM_MB");
        std::vector<long long> key = {rm ? std::atol(rm) : 256, (long long)cap};
        for (Engine *x : ch)
            key.insert(key.end(), {(long long)x->d.index, (long long)x->d.allocated, (long long)x->d.hold, (long long)x->d.limit(),
                                   (long long)x->full_apps().size(), (long long)x->shard_cpos, (long long)x->shard_cK.size(),
                                   (long long)x->shard_cvld, (long long)(x->fst != nullptr), (long long)(x->shard_q != nullptr)});
        if (shard_room_ok && key == shard_room_key) return shard_room_c;
        size_t f = 0;
        for (Engine *x : ch) f = std::max(f, x->full_apps().size());
        const int hc = ch[0]->shard_cpos;
        int64_t held = hc > 0 && hc % SHARD_Q == 0 ? hc / SHARD_Q : -1; // (whole groups, the same buffers on every engine)
        for (Engine *x : ch)
            if (x->shard_cpos != hc || x->shard_cK.size() != f) held = -1;
        const ShardRoom r = shard_room_search((int64_t)cap / SHARD_Q, [&](int64_t g) { return shard_copy_room(g * SHARD_Q, false) < 0; }, held,
                                              [&] { return shard_copy_room(held * SHARD_Q, true) < 0; });
        shard_room_key = key; shard_room_c = r; shard_room_ok = true;
        return r;
    }
    // INK_SHARD_COPY (a chain of any number of engines, called on the last one): partner lengths len (ring order, whole
    // 16,384-position groups, at most engines - 1 of them; src/shard_plan.hpp), off their cumulative offsets: engine k's
    // positions off[r] .. off[r + 1] - 1 of each full-context application copied to engine (k + 1 + r) mod n, into that
    // engine's copy buffer for the same application index at the same offset (the buffer offset is the position); nothing
    // moves. The lengths are checked in 64 bits against the context less the relative extent before any offset or
    // buffer is formed (shard_check_lengths). Throws when the copies do not fit (INK_SHARD_ROOM_MB, default 256, left free
    // on every card); an allocation or copy that throws releases what this call allocated and leaves nothing shared.
    // mode: the layout's name for the logs (shard_layout)
    void shard_copy_start(int s) { // (uniform slices of s, as before 2026-11-28)
        shard_copy_start(std::vector<int>((size_t)std::max(0, (int)chain_engines().size() - 1), s), "uniform");
    }
    std::string shard_how; // (copies: the mode shard_copy_start was given)
    void shard_copy_start(const std::vector<int> &len, const std::string &mode = "given") {
        const HParams &h = m.hp;
        if (next) throw std::runtime_error("INK_SHARD_COPY: called on the last engine");
        std::vector<Engine *> ch = chain_engines();
        const int N = (int)ch.size(), P = (int)len.size();
        static_assert(128 * fz::PVB == SHARD_Q, "a fold group is 16,384 positions");
        if (N < 2) throw std::runtime_error("INK_SHARD_COPY: a chain of engines");
        if (shard_S) throw std::runtime_error("INK_SHARD_COPY: already shared");
        const std::vector<int> off = shard_check_lengths(len, N, n_past, h.rel_extent);
        // (engines may hold different numbers of full-context applications, e.g. 2 / 3 / 3 of 8 on three: each one's copy
        // buffers are for the most any engine holds, the slices of an engine's i-th application in buffer i)
        size_t f = 0;
        for (Engine *x : ch) {
            if (x->cap != cap || x->n_past != n_past) throw std::runtime_error("INK_SHARD_COPY: engines of different sizes");
            f = std::max(f, x->full_apps().size());
        }
        if (!f) throw std::runtime_error("INK_SHARD_COPY: no full-context application");
        const int kd = kdim(), nh = h.n_head, hd = h.head_dim, cpos = off[P];
        const size_t cvld = ((size_t)cpos + 15) / 16 * 16;
        if (const int c = shard_copy_room(cpos); c >= 0) throw std::runtime_error("INK_SHARD_COPY: the copies do not fit on card " + std::to_string(c));
        // (every engine's queue drained first: no earlier step still reads a copy buffer replaced below. A throw here
        // changes nothing)
        for (Engine *x : ch) x->d.q.wait();
        // the new state of every engine, built in locals (every allocation of this call is in the try block) and
        // published by a final pass that cannot throw (swaps and scalars): an exception at any point, std::bad_alloc
        // included, leaves no engine with shard_S, offsets, ring or flags of a half-made layout
        std::vector<char> own_fst(N, 0), own_q(N, 0); // (the step buffers this call allocated: released again if it throws)
        std::vector<std::vector<int>> offs;
        std::vector<std::string> hows;
        std::vector<std::vector<Engine *>> rings;
        std::vector<std::vector<sycl::half *>> Kp, Vp;
        try {
            offs.assign((size_t)N, off);
            hows.assign((size_t)N, mode);
            rings.assign((size_t)N, std::vector<Engine *>());
            Kp.assign((size_t)N, std::vector<sycl::half *>((size_t)h.n_app, nullptr));
            Vp = Kp;
            for (int k = 0; k < N; ++k) {
                Engine *x = ch[k];
                if (x->shard_cpos != cpos || x->shard_cK.size() != f) {
                    for (auto *p : x->shard_cK) if (p) x->d.release(p);
                    for (auto *p : x->shard_cV) if (p) x->d.release(p);
                    x->shard_cpos = 0; x->shard_cvld = 0;
                    x->shard_cK.assign(f, nullptr); x->shard_cV.assign(f, nullptr);
                    for (size_t i = 0; i < f; ++i) {
                        x->shard_cK[i] = x->d.alloc<sycl::half>((size_t)cpos * kd);
                        x->shard_cV[i] = x->d.alloc<sycl::half>((size_t)kd * cvld);
                    }
                    x->shard_cpos = cpos; x->shard_cvld = cvld;
                }
                if (!x->fst) { x->fst = x->d.alloc<float>((size_t)x->dec_rows * nh * (hd + 2)); own_fst[k] = 1; }
                if (!x->shard_q) {
                    x->shard_q = x->d.alloc<float>((size_t)x->dec_rows * nh * hd); own_q[k] = 1;
                    x->shard_sink = x->d.alloc<float>((size_t)x->dec_rows * nh);
                }
            }
            for (int k = 0; k < N; ++k) {
                Engine &x = *ch[k];
                const std::vector<int> fx = x.full_apps();
                rings[k].reserve((size_t)P);
                for (int r = 0; r < P; ++r) {
                    const int yk = (k + 1 + r) % N;
                    Engine &y = *ch[yk];
                    rings[k].push_back(&y);
                    for (size_t i = 0; i < fx.size(); ++i) {
                        const int a = fx[i];
                        pass_range2(y, y.shard_cK[i] + (size_t)off[r] * kd, y.shard_cV[i] + (size_t)off[r], y.shard_cvld, x,
                                    x.Kc[a] + (size_t)off[r] * kd, x.Vc[a] + (size_t)off[r], x.kvl[a], len[r]);
                        Kp[yk][a] = y.shard_cK[i]; Vp[yk][a] = y.shard_cV[i];
                    }
                }
            }
            for (Engine *x : ch) x->d.q.wait(); // (every piece landed: range_from_host waits too, this is the guarantee)
        } catch (...) {
            // (nothing is published, shard_S is 0 everywhere. A copy that threw may have left pieces queued on any card:
            // every queue is drained before a buffer goes. A queue that fails to drain has lost its device, its memory
            // with it. Then the copy buffers, partial or not, go, and so do the step buffers allocated above, so a
            // fallback or the next try sees the cards as before; clear() cannot throw)
            for (Engine *x : ch) try { x->d.q.wait(); } catch (...) {}
            for (int k = 0; k < N; ++k) {
                Engine *x = ch[k];
                for (auto *p : x->shard_cK) if (p) x->d.release(p);
                for (auto *p : x->shard_cV) if (p) x->d.release(p);
                x->shard_cK.clear(); x->shard_cV.clear(); x->shard_cpos = 0; x->shard_cvld = 0;
                x->shard_Kp.clear(); x->shard_Vp.clear(); // (stale views of buffers that may be gone)
                x->shard_ring.clear(); x->shard_off.clear();
                if (own_fst[k]) { x->d.release(x->fst); x->fst = nullptr; }
                if (own_q[k]) {
                    x->d.release(x->shard_q); x->shard_q = nullptr;
                    if (x->shard_sink) { x->d.release(x->shard_sink); x->shard_sink = nullptr; }
                }
            }
            throw;
        }
        // publication: nothing below allocates or throws (std::vector / std::string swaps are noexcept)
        for (int k = 0; k < N; ++k) {
            Engine *x = ch[k];
            x->shard_off.swap(offs[k]); x->shard_how.swap(hows[k]); x->shard_ring.swap(rings[k]);
            x->shard_Kp.swap(Kp[k]); x->shard_Vp.swap(Vp[k]);
            x->shard_vld = cvld; x->shard_S = cpos; x->shard_copy = true; x->shard_n0 = n_past;
        }
    }
    // the partner lengths for copies at this context (called on the last engine; src/shard_plan.hpp shard_env /
    // shard_plan): INK_SHARD_BAL=1 (default) whole 16,384-position groups balanced over all the engines, the owner
    // included (the extra groups on the first partners, 2: on the last ones), as many as fit on the cards
    // (shard_room_groups); INK_SHARD_PARTNERS=<k>: over the owner and its first k partners only (each partner adds a
    // hand-off to every shared step), 0: nothing shared; INK_SHARD_BAL=0: slices of s, as before 2026-11-28 (s <= 0:
    // none). screen: INK_SHARD_SPLIT=<l0,l1,...> the given lengths instead (serving: ignored). Malformed switches throw.
    // Empty len: nothing to copy (mode says why)
    ShardPlan shard_copy_plan(int s, bool screen) {
        const int N = (int)chain_engines().size();
        const ShardEnv env = shard_env(N, screen);
        const bool balanced = !env.split_set && env.partners != 0 && env.bal != 0;
        if (!balanced) return shard_plan(env, n_past, N, m.hp.rel_extent, s);
        const ShardRoom rm = shard_room_groups();
        return shard_plan(env, n_past, N, m.hp.rel_extent, s, rm.g_replace, rm.g_exact);
    }
    // the shared layout for the logs ("l0+l1+... + owner o (mode)", the mode the layout was made with)
    std::string shard_layout() const {
        std::vector<int> l;
        for (size_t r = 0; r + 1 < shard_off.size(); ++r) l.push_back(shard_off[r + 1] - shard_off[r]);
        return shard_layout_str(l, n_past, shard_copy ? shard_how : std::string("moved"));
    }
    // the reverse (before a step sharing cannot take, a save, a reset of the views): the caches as before shard_start
    void shard_end() {
        if (!shard_S) return;
        if (shard_copy) { // (nothing moved: the copies are only forgotten)
            for (Engine *x : chain_engines()) x->shard_S = 0;
            return;
        }
        Engine &A = *prev, &B = *this;
        const std::vector<int> fa = A.full_apps(), fb = B.full_apps();
        const int kd = kdim(), n = n_past, S = shard_S;
        const size_t vld = shard_vld;
        std::vector<sycl::half> H;
        for (size_t i = 0; i < fa.size(); ++i) {
            const int a = fa[i], b = fb[i];
            sycl::half *Ae = A.Kbuf[a] + (size_t)(cap - S) * kd, *Ave = A.Vbuf[a] + (vld - S);
            sycl::half *Be = B.Kbuf[b] + (size_t)(cap - S) * kd, *Bve = B.Vbuf[b] + (vld - S);
            A.range_to_host(Ae, Ave, vld, S, H);                      // b's 0 .. S - 1 from the end of a's buffers
            A.move_positions(a, 0, S, n - S);                         // a's S .. n - 1 back up
            pass_range(A, A.Kbuf[a], A.Vbuf[a], B, Be, Bve, vld, S);  // a's 0 .. S - 1 back
            B.move_positions(b, 0, S, n - S);
            B.range_from_host(B.Kbuf[b], B.Vbuf[b], vld, S, H);
            A.Kc[a] = A.Kbuf[a]; A.Vc[a] = A.Vbuf[a];
            B.Kc[b] = B.Kbuf[b]; B.Vc[b] = B.Vbuf[b];
        }
        A.shard_S = B.shard_S = 0;
    }
    // (reset: a new conversation writes every position again; only the buffers' places come back)
    void shard_drop() {
        if (shard_copy) { for (Engine *x : chain_engines()) x->shard_S = 0; return; }
        for (Engine *x : {prev, this}) {
            if (!x || !x->shard_S) continue;
            for (int a : x->full_apps()) { x->Kc[a] = x->Kbuf[a]; x->Vc[a] = x->Vbuf[a]; }
            x->shard_S = 0;
        }
    }
    // a writing step's attention of full-context application il for nt rows at p0.. (p0 >= shard_S + rel_extent): the other
    // engine folds blocks 0 .. SB - 1 into the state, this one SB .. from it (the chunked path's values)
    void shard_attn(int il, const Layer &l, const float *Qd, const float *td, const float *Rd, const float *sc, const float *gc, float *ac,
                    int p0, int nt, int nblk, float kscale) {
        const HParams &h = m.hp;
        const int nh = h.n_head, nkvh = h.n_head_kv, hd = h.head_dim, SB = shard_S / fz::PVB;
        const int nr = (int)shard_ring.size();
        if (shard_off.size() != (size_t)nr + 1 || shard_off[nr] != shard_S) throw std::runtime_error("engine: shard offsets and ring differ");
        auto sblk = [&](int r) { return shard_off[r] / fz::PVB; }; // partner r: blocks sblk(r) .. sblk(r + 1) - 1
        // (a pipelined read runs the engines at once: their buffers are then in use; its steps take the prompt tiles)
        if (!pull) throw std::runtime_error("engine: a shared step inside a pipelined read");
        const size_t stb = (size_t)nt * nh * (hd + 2) * sizeof(float);
        // (tab: any buffer; no key of another engine is within the bias distances of these rows, so none is read)
        auto dec = [&](Engine &x, const float *q, const sycl::half *K, const float *tb, const float *rc, const float *rb, const sycl::half *Vt,
                       int vld, int km, int nbc, int b0) {
            auto launch = [&]<int NT>() {
                x.pr("attn_pv_full", fz::attn_flash_dec<3, NT, 1>(x.d.q, q, K, tb, rc, rb, h.n_rel, Vt, vld, p0, nt, nh, nkvh, hd,
                                                                  h.rel_extent, kscale, x.pvpart, x.pml, nbc, km, b0));
            };
            switch (nt) {
            case 1: launch.operator()<4>(); break;
            case 2: launch.operator()<2>(); break;
            case 3: launch.operator()<3>(); break;
            case 4: launch.operator()<4>(); break;
            case 5: launch.operator()<5>(); break;
            case 6: launch.operator()<6>(); break;
            case 7: launch.operator()<7>(); break;
            default: launch.operator()<8>(); break;
            }
        };
        auto pieces = [&](Engine &x) {
            const int c = (int)(x.dec_cap / nt / 128 * 128);
            if (c < 128) throw std::runtime_error("engine: the parts buffer holds less than 128 blocks a row");
            return c;
        };
        auto ydec = [&](Engine &y, int nbc, int b0) {
            dec(y, y.shard_q, y.shard_Kp[il], y.shard_q, nullptr, nullptr, y.shard_Vp[il], (int)y.shard_vld, 0x7fffffff, nbc, b0);
        };
        // the queries, sinks and first piece of each partner's slice (partner r: blocks sblk(r) .. sblk(r + 1) - 1), all at once
        for (int r = 0; r < nr; ++r) {
            Engine &y = *shard_ring[r];
            if (nt > dec_rows || nt > y.dec_rows) throw std::runtime_error("engine: shard rows past the state buffer");
            xcopy(y, y.shard_q, *this, Qd, (size_t)nt * nh * hd * sizeof(float));
            xcopy(y, y.shard_sink, *this, sc, (size_t)nt * nh * sizeof(float));
            ydec(y, std::min(pieces(y), sblk(r + 1) - sblk(r)), sblk(r));
        }
        // this engine's first piece too (its own parts buffer)
        const int cb = pieces(*this), nb1 = std::min(cb, nblk - SB);
        dec(*this, Qd, Kc[il], td, Rd, f32(l.rel_bias), Vc[il], kvl[il], kmask[il], nb1, SB);
        // the fold in block order: partner 0's slice from the sinks, each next one from the state before it, then this engine's
        for (int r = 0; r < nr; ++r) {
            Engine &y = *shard_ring[r];
            if (r > 0) xcopy(y, y.fst, *shard_ring[r - 1], shard_ring[r - 1]->fst, stb);
            const int cy = pieces(y), lo = sblk(r), hi = sblk(r + 1);
            for (int b0 = lo; b0 < hi; b0 += cy) {
                const int nbc = std::min(cy, hi - b0);
                if (b0 > lo) ydec(y, nbc, b0);
                y.pr("attn_pv_sum_full", fz::attn_flash_sum(y.d.q, y.pvpart, y.pml, nbc, p0, nt, nh, hd, y.shard_sink, nullptr, nullptr, b0, y.fst,
                                                            b0 > 0, 1));
            }
        }
        xcopy(*this, fst, *shard_ring[nr - 1], shard_ring[nr - 1]->fst, stb);
        for (int b0 = SB; b0 < nblk; b0 += cb) {
            const int nbc = std::min(cb, nblk - b0);
            if (b0 > SB) dec(*this, Qd, Kc[il], td, Rd, f32(l.rel_bias), Vc[il], kvl[il], kmask[il], nbc, b0);
            pr("attn_pv_sum_full", fz::attn_flash_sum(d.q, pvpart, pml, nbc, p0, nt, nh, hd, sc, gc, ac, b0, fst, 1, b0 + nbc < nblk));
        }
    }

    std::vector<int> carry_set(bool with_drafter = true) const {
        return pipeline_carry_rows(carry_slots(m.hp, a0), extra_rows, feat_vis, feat != nullptr, with_drafter, a0);
    }
    size_t carry_floats(int ntok, size_t nslots) const { return nslots * (size_t)ntok * (m.hp.n_embd + (mix_tab ? 1 + mix_nqa : 0)); }
    size_t carry_floats(int ntok) const { return carry_floats(ntok, carry_slots(m.hp, a1 < m.hp.n_app ? a1 : a0).size()); }
#ifdef INK_WIDE_MULTI
    // Pipeline-only packed copy: all device storage is admitted up front, no lazy allocation or queue wait is hidden here.
    // The returned event is the last mix-score copy on the in-order queue; waiting it fences every preceding local launch.
    void validate_carry_pipe(int ntok, bool out, const std::vector<int> &slots) const {
        if (out ? a1 == m.hp.n_app : a0 == 0) throw std::runtime_error("engine: carry without a split");
        if (ntok < 1 || ntok > 16 || !mix_tab || !tab_inv || !tab_sc)
            throw std::runtime_error("engine: invalid split-pipeline carry");
        (void)multi::validate_cut24_carry(slots, m.hp.n_embd, mix_nqa, ntok);
        for (int s : slots) if (!lbuf[s]) throw std::runtime_error("engine: split-pipeline carry storage is missing");
    }
    sycl::event carry_copy_pipe(float *host, int ntok, bool out, const std::vector<int> &slots) {
        if (!host) throw std::runtime_error("engine: missing split-pipeline host carry");
        validate_carry_pipe(ntok, out, slots);
        const size_t E = m.hp.n_embd, n = (size_t)ntok, nq = (size_t)mix_nqa;
        float *hp = host;
        sycl::event last;
        auto cp = [&](float *dev, size_t cnt) {
            last = out ? d.q.memcpy(hp, dev, sizeof(float) * cnt) : d.q.memcpy(dev, hp, sizeof(float) * cnt);
            hp += cnt;
        };
        for (int s : slots) {
            cp(lbuf[s], n * E);
            cp(tab_inv + (size_t)s * T, n);
            cp(tab_sc + (size_t)s * T * nq, n * nq);
        }
        return last;
    }
#endif
    void carry_copy(float *host, int ntok, bool out, const std::vector<int> &slots) {
        if (out ? a1 == m.hp.n_app : a0 == 0) throw std::runtime_error("engine: carry without a split");
        const size_t E = m.hp.n_embd, n = (size_t)ntok, nq = (size_t)mix_nqa;
        float *hp = host;
        auto cp = [&](float *dev, size_t cnt) {
            if (out) d.q.memcpy(hp, dev, sizeof(float) * cnt);
            else d.q.memcpy(dev, hp, sizeof(float) * cnt);
            hp += cnt;
        };
#ifdef INK_WIDE_MULTI
        try {
#endif
        for (int s : slots) {
            if (!lbuf[s]) {
                if (out) throw std::runtime_error("engine: carry of rows " + std::to_string(s) + " this engine does not keep");
                lbuf[s] = d.alloc<float>((size_t)m.hp.n_embd * T); // (the drafter's feature rows: allocated on first use)
            }
            cp(lbuf[s], n * E);
            if (mix_tab) { cp(tab_inv + (size_t)s * T, n); cp(tab_sc + (size_t)s * T * nq, n * nq); }
        }
        d.q.wait();
#ifdef INK_WIDE_MULTI
        } catch (...) {
            // A partial copy may still reference host. Drain it before chost/hb unwinds, preserving the original error.
            try { d.q.wait(); } catch (...) {}
            throw;
        }
#endif
    }
    void carry_out(float *host, int ntok) { carry_copy(host, ntok, true, carry_slots(m.hp, a1)); }
    void carry_in(const float *host, int ntok) { carry_copy(const_cast<float *>(host), ntok, false, carry_slots(m.hp, a0)); }
    // the first engine's part of a step, its rows into this one's (prev; pull)
    void pull_rows(const int32_t *tok, int ntok) {
        prev->keep_states = keep_states;
#ifdef INK_WIDE_MULTI
        const auto cs = carry_set();
        const size_t nf = carry_floats(ntok, cs.size());
        if (chost.size() < nf) chost.resize(nf); // allocate carry storage before the head can commit its positions
#endif
        prev->step(tok, ntok);
        if (keep_states) prev->chk_n = ntok;
#ifndef INK_WIDE_MULTI
        const auto cs = carry_set();
        const size_t nf = carry_floats(ntok, cs.size());
        if (chost.size() < nf) chost.resize(nf);
#endif
        prev->carry_copy(chost.data(), ntok, true, cs);
        carry_copy(chost.data(), ntok, false, cs);
    }
    // checking guesses: one step of tok[0..n) (the last chosen token, then n - 1 guesses; n <= SB_MAX) that scores
    // every row and keeps every token's convolution states. Returns the greedy choice after each token (row i: the
    // token that follows tok[i]); steps of 1-8 tokens give each row the one-token values, so the choices are the
    // one-token text's. Then accept(a).
    std::vector<int32_t> check(const int32_t *tok, int n) {
        if (n < 1 || n > SB_MAX || n > T) throw std::runtime_error("check: 1 to " + std::to_string(SB_MAX) + " tokens");
        const bool al = all_logits, hl = host_logits;
        all_logits = true; host_logits = false; keep_states = true;
        const int p0 = n_past; // tok[0] goes at p0; row i chooses the token at p0 + 1 + i
        try {
            step(tok, n);
        } catch (...) {
            wsam_reset_ready();
            all_logits = al; host_logits = hl; keep_states = false;
            throw;
        }
        all_logits = al; host_logits = hl; keep_states = false;
#ifndef INK_WIDE_MULTI
        if (tp2_rank == 0 && tp2 && tp2_greedy_ready) {
            wsam_reset_ready();
            if (samp.T > 0.0f) throw std::runtime_error("tp: samp.T > 0 after greedy-only check");
            std::vector<int32_t> r(tp2->merged_ids, tp2->merged_ids + n);
            d.q.memcpy(cids, tp2->merged_ids, sizeof(int32_t) * (size_t)n);
            tp2_sync();
            chk_n = n;
            for (int ri = 1; ri < tp2_world; ++ri)
                if (tp2_peers[ri]) tp2_peers[ri]->chk_n = n;
            return r;
        }
#endif
        const bool wsam_hit = (samp.T <= 0.0f) && wsam_ids_ready_n == n && wsam_ids_out == cids &&
                              wsam_ids_lg == lg && wsam_ids_ld == (size_t)m.hp.vocab_padded;
        wsam_reset_ready();
        if (samp.T > 0.0f) {
            ops::SampleArgs a = samp;
            for (int i = 0; i < n; ++i) a.u[i] = ops::sample_u(samp_seed, p0 + 1 + i);
            pr("sample", ops::sample_rows(d.q, lg, m.hp.vocab_padded, m.hp.vocab, n, a, cids));
        } else if (!wsam_hit)
            pr("argmax", ops::argmax_rows2(d.q, lg, m.hp.vocab_padded, m.hp.vocab, n, cids, amx_v, amx_i));
        std::vector<int32_t> r(n);
#ifndef INK_WIDE_MULTI
        if (tp2_rank >= 0) {
            d.q.memcpy(r.data(), cids, sizeof(int32_t) * (size_t)n);
            tp2_sync();
        } else
#endif
        d.get(r.data(), cids, n);
        chk_n = n;
#ifndef INK_WIDE_MULTI
        if (tp2_rank == 0)
            for (int ri = 1; ri < tp2_world; ++ri)
                if (tp2_peers[ri]) tp2_peers[ri]->chk_n = n;
#endif
        return r;
    }
    // keep the first a tokens of the last check (1 <= a <= n): the next step writes the later positions again, and
    // the convolution states become those after token a - 1
    void accept_local(int a) {
        if (a < 1 || a > chk_n) throw std::runtime_error("accept: 1 to " + std::to_string(chk_n) + " tokens");
        if (prev) prev->accept(a);
        if (a < chk_n) {
            n_past -= chk_n - a;
            const size_t ns = (size_t)m.hp.n_app * conv_n;
            d.q.memcpy(conv + (size_t)cpar * ns, cst + (size_t)(a - 1) * ns, sizeof(float) * ns);
        }
#ifndef INK_WIDE_MULTI
        if (tp2_rank >= 0) tp2_sync();
#endif
        chk_n = 0;
    }
    void accept(int a) {
#ifndef INK_WIDE_MULTI
        if (tp2_rank == 0 && tp2 && tp2_world >= 2) {
            if (a < 1 || a > chk_n) throw std::runtime_error("accept: 1 to " + std::to_string(chk_n) + " tokens");
            for (int ri = 1; ri < tp2_world; ++ri)
                if (!tp2_peers[ri] || tp2_peers[ri]->chk_n != chk_n)
                    throw std::runtime_error("tp: peer chk_n mismatch in accept");
            tp2->worker.run_all(tp2_world, [&](int ri) { tp2_peers[ri]->accept_local(a); });
            if (on_drafter_accept) on_drafter_accept(a);
            return;
        }
#endif
        accept_local(a);
        if (on_drafter_accept) on_drafter_accept(a);
    }
    int argmax_last() const {
        const int V = m.hp.vocab;
        const float *l = logits.data() + logits.size() - V;
        int b = 0;
        for (int i = 1; i < V; ++i) if (l[i] > l[b]) b = i;
        return b;
    }
};

} // namespace ink
